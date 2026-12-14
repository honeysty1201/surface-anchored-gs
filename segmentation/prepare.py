"""Datasets -> data/<scene>: images, sparse/0 (COLMAP), split.json (train / test view names) and config.json (TSDF prior
settings for the training, and 'scale', the factor that normalises the scene).

  python -m segmentation.prepare <scene> ...

lerf_ovs    all views are training views, as in LangSplat / THGS (the annotated views are among them).
lerf_mask   Gaussian Grouping's split: the test_<i> views are held out.
3dovs       all views are training views. The scenes ship cameras, LLFF poses and the COLMAP match database only, so
            the images are undistorted at quarter resolution and the sparse points triangulated from the database's
            inlier tracks with the given poses. undistortion.npz maps back to the original images for the evaluation.
"""
import json
from pathlib import Path
import sqlite3
import struct
import sys

import cv2
import numpy as np

from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, rotmat2qvec
from segmentation import paths

REFERENCE_EXTENT = 9.4  # scene width for scale = 1
# COLMAP registration outlier: its camera is 150 units from the others (<= 6), which inflates the scene extent.
EXCLUDED = {'lerf_ovs/figurines': ['frame_00162']}


def write(scene, xyz, train, test):
    folder = paths.data(scene)
    (folder / 'split.json').write_text(json.dumps(dict(train=train, test=test), indent=1) + '\n')
    low, high = np.percentile(xyz, [5, 95], axis=0)
    pad = .1 * (high - low)
    bounds = np.stack([low - pad, high + pad], 1)
    scale = float((bounds[:, 1] - bounds[:, 0]).max()) / REFERENCE_EXTENT
    config = dict(scale=scale, tsdf_bounds=bounds.tolist(), tsdf_voxel_size=.05 * scale,
                  tsdf_trunc=[.4 * scale, .2 * scale, .1 * scale], tsdf_depth_trunc=50 * scale)
    (folder / 'config.json').write_text(json.dumps(config, indent=1) + '\n')
    print(scene, f'{len(train)} training views, {len(test)} test views, {len(xyz)} points, scale {scale:.3f}', flush=True)


def lerf(scene):
    source, folder = paths.raw(scene), paths.data(scene)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('images', 'sparse'):
        (folder / name).symlink_to(source / name)
    views = sorted(Path(v.name).stem for v in read_extrinsics_binary(str(source / 'sparse/0/images.bin')).values())
    test = [v for v in views if v.startswith('test_')] if scene.startswith('lerf_mask/') else []
    xyz = read_points3D_binary(str(source / 'sparse/0/points3D.bin'))[0]
    write(scene, xyz, [v for v in views if v not in test and v not in EXCLUDED.get(scene, [])], test)


def triangulate(track, rays, projections, focal):
    """Point of a track [(image, keypoint)] by the DLT, or None if it fails the reprojection (mean <= 2, max <= 4 px)
    or parallax (>= 1 degree) test; and its mean error."""
    A = []
    for i, j in track:
        (u, v), P = rays[i][j], projections[i]
        A.extend((u * P[2] - P[0], v * P[2] - P[1]))
    X = np.linalg.svd(np.asarray(A), full_matrices=False)[2][-1]
    X = X[:3] / X[3]
    if not np.isfinite(X).all():
        return None
    residual, directions = [], []
    for i, j in track:
        P = projections[i]
        p = P[:, :3] @ X + P[:, 3]
        if p[2] <= 0:
            return None
        residual.append(np.linalg.norm(p[:2] / p[2] - rays[i][j]) * focal)
        d = X + P[:, :3].T @ P[:, 3]
        directions.append(d / np.linalg.norm(d))
    directions = np.asarray(directions)
    angle = np.degrees(np.arccos(np.clip((directions @ directions.T).min(), -1, 1)))
    error = float(np.mean(residual))
    return None if error > 2 or max(residual) > 4 or angle < 1 else (X, error)


def match_tracks(db, keypoints):
    """Connected components of the database's inlier matches: lists of (image, keypoint)."""
    offset, length = {}, 0
    for i, xy in keypoints.items():
        offset[i] = length
        length += len(xy)
    parent = np.arange(length)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for pair, rows, data in db.execute('select pair_id,rows,data from two_view_geometries where rows>0'):
        b = pair % 2147483647
        a = (pair - b) // 2147483647
        if a in offset and b in offset:
            for u, v in np.frombuffer(data, np.uint32).reshape(rows, 2):
                x, y = find(offset[a] + int(u)), find(offset[b] + int(v))
                if x != y:
                    parent[y] = x
    tracks = {}
    for i, xy in keypoints.items():
        for j in range(len(xy)):
            tracks.setdefault(find(offset[i] + j), []).append((i, j))
    return tracks.values()


def ovs3d(scene):
    source, folder = paths.raw(scene), paths.data(scene)
    (folder / 'images').mkdir(parents=True)
    (folder / 'sparse/0').mkdir(parents=True)
    camera = next(iter(read_intrinsics_binary(str(source / 'sparse/0/cameras.bin')).values()))
    assert camera.model == 'SIMPLE_RADIAL'
    f, cx, cy, k = camera.params
    K, dist = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]]), np.array([k, 0., 0., 0.])
    width, height = camera.width // 4, camera.height // 4
    new_K = K.copy()
    new_K[:2] /= 4
    mapx, mapy = cv2.initUndistortRectifyMap(K, dist, None, new_K, (width, height), cv2.CV_32FC1)
    np.savez_compressed(folder / 'undistortion.npz', K=K, dist=dist, newK=new_K, original_shape=[camera.height, camera.width])
    db = sqlite3.connect(f'file:{source}/database.db?mode=ro', uri=True)
    listed = db.execute('select image_id,name from images order by image_id').fetchall()
    poses = dict(zip(sorted(n for _, n in listed), np.load(source / 'poses_bounds.npy')[:, :15].reshape(-1, 3, 5)))
    images = [(i, n) for i, n in listed if (source / 'images' / n).exists()]  # bench lacks some of the images
    keypoints, rays, projections, rgb, lines = {}, {}, {}, {}, []
    for i, name in images:
        rows, cols, data = db.execute('select rows,cols,data from keypoints where image_id=?', (i,)).fetchone()
        keypoints[i] = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].copy()
        rays[i] = cv2.undistortPoints(keypoints[i][:, None].astype(np.float64), K, dist)[:, 0]
        c2w = np.eye(4)
        c2w[:3, :3] = poses[name][:, [1, 0, 2]] * np.array([1., 1., -1.])  # LLFF -> COLMAP axes
        c2w[:3, 3] = poses[name][:, 3]
        projections[i] = np.linalg.inv(c2w)[:3]
        lines.append(f'{i} ' + ' '.join(map(str, [*rotmat2qvec(projections[i][:, :3]), *projections[i][:, 3]]))
                     + f' 1 {Path(name).stem}.png\n\n')
        rgb[i] = cv2.imread(str(source / 'images' / name))
        cv2.imwrite(str(folder / 'images' / f'{Path(name).stem}.png'), cv2.remap(rgb[i], mapx, mapy, cv2.INTER_LINEAR))
    points = []
    for track in match_tracks(db, keypoints):
        if len(track) < 3 or len({i for i, _ in track}) != len(track):
            continue
        result = triangulate(track, rays, projections, f)
        if result:
            pixels = [np.rint(keypoints[i][j]).astype(int) for i, j in track]
            colour = np.mean([rgb[i][np.clip(y, 0, camera.height - 1), np.clip(x, 0, camera.width - 1), ::-1]
                              for (i, _), (x, y) in zip(track, pixels)], axis=0)
            points.append((*result, np.rint(colour).astype(np.uint8), track))
    with (folder / 'sparse/0/points3D.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(points)))
        for n, (X, error, colour, track) in enumerate(points, 1):
            stream.write(struct.pack('<QdddBBBdQ', n, *X, *colour, error, len(track)))
            stream.write(np.asarray(track, dtype='<i4').tobytes())
    (folder / 'sparse/0/cameras.txt').write_text(f'1 PINHOLE {width} {height} {new_K[0, 0]} {new_K[1, 1]} {new_K[0, 2]} {new_K[1, 2]}\n')
    (folder / 'sparse/0/images.txt').write_text(''.join(lines))
    write(scene, np.stack([p[0] for p in points]), sorted(Path(n).stem for _, n in images), [])


if __name__ == '__main__':
    for name in sys.argv[1:]:
        (ovs3d if name.startswith('3dovs/') else lerf)(name)
