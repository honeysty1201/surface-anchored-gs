"""Open-vocabulary segmentation on LERF-OVS and 3D-OVS, as THGS evaluates it: per prompt and annotated view, the
retrieved Gaussians are rendered with all Gaussians as occluders, mask = accumulated membership > .5; the IoU is
averaged per view, then over the views.

  python -m segmentation.evaluate_ovs <scene> ...
  -> outputs/<scene>/ovs/{image,image_name}.json, with the masks (prediction | ground truth) next to them
image: CLIP image features only; image_name: fused with the names, if the scene has been named (naming.py).
3D-OVS is annotated on the original images: the rendering is mapped onto them through undistortion.npz.
"""
import json
import sys

import cv2
import numpy as np
import torch

from gaussian_renderer import render
from segmentation import paths
from segmentation.base import load
from segmentation.clip import Clip
from segmentation.naming import load_names
from segmentation.retrieval import fused_similarity, image_features, name_features, node_labels, retrieve, similarity


def lerf_annotations(scene):
    """Yields (view, {prompt: ground truth}, rendering -> ground-truth canvas)."""
    dataset, name = scene.split('/')
    for path in sorted((paths.raw(dataset) / 'label' / name).glob('*.json')):
        annotation = json.loads(path.read_text())
        size = annotation['info']['height'], annotation['info']['width']
        truth = {}
        for o in annotation['objects']:
            mask = truth.setdefault(o['category'], np.zeros(size, np.uint8))
            cv2.fillPoly(mask, [np.asarray(o['segmentation'], np.int32)], 1)
        yield path.stem, truth, lambda image: cv2.resize(image, size[::-1], interpolation=cv2.INTER_NEAREST)


def ovs3d_annotations(scene):
    with np.load(paths.data(scene) / 'undistortion.npz') as d:
        K, dist, new_K, (h, w) = d['K'], d['dist'], d['newK'], d['original_shape']
    y, x = np.mgrid[:h, :w]
    pixels = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)[:, None]
    grid = cv2.undistortPoints(pixels, K, dist, P=new_K)[:, 0].reshape(h, w, 2)
    train = paths.split(scene)['train']
    for folder in sorted((paths.raw(scene) / 'segmentations').iterdir()):
        if folder.name in train:  # a view without an image (bench 25) cannot be rendered
            truth = {'wood' if m.stem == 'wood wall' else m.stem: (cv2.imread(str(m), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
                     for m in folder.glob('*.png')}
            yield folder.name, truth, lambda image: cv2.remap(image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)


@torch.no_grad()
def evaluate(scene):
    gaussians, cameras, _, pipe = load(scene)
    clip, labels, names = Clip(), node_labels(scene), load_names(scene)
    image = image_features(scene, gaussians, cameras, pipe, labels)
    methods = {'image': lambda text: {level: similarity(image[level], text) for level in labels}}
    if names:
        name = name_features(scene, gaussians, cameras, pipe, labels, names, clip)
        methods['image_name'] = lambda text: {level: fused_similarity(image[level], name[level], text) for level in labels}
    annotations = list((lerf_annotations if scene.startswith('lerf_ovs/') else ovs3d_annotations)(scene))
    by_name = {c.image_name: c for c in cameras}
    black = torch.zeros(3, device='cuda')
    for method, scores in methods.items():
        folder = paths.out(scene) / 'ovs' / method
        folder.mkdir(parents=True, exist_ok=True)
        rows, means = [], []
        for view, truth, to_canvas in annotations:
            ious = []
            for prompt, gt in sorted(truth.items()):
                member, chosen = retrieve(labels, scores(clip.text(prompt)))
                rendered = render(by_name[view], gaussians, pipe, black, return_plane=False,
                                  override_color=member.float()[:, None].repeat(1, 3))['render'][0]
                mask = to_canvas(rendered.cpu().numpy()) > .5
                ious.append(float((mask & (gt > 0)).sum() / (mask | (gt > 0)).sum()))
                rows.append(dict(view=view, prompt=prompt, iou=ious[-1], nodes=[(level, node) for _, level, node in chosen]))
                cv2.imwrite(str(folder / f'{view}_{prompt.replace(" ", "_")}.png'), np.concatenate([mask, gt > 0], 1) * 255)
            means.append(np.mean(ious))
        result = dict(scene=scene, mIoU=float(np.mean(means)), prompts=rows)
        folder.with_suffix('.json').write_text(json.dumps(result, indent=1) + '\n')
        print(scene, method, f'mIoU {100 * result["mIoU"]:.1f}', flush=True)


if __name__ == '__main__':
    for scene_name in sys.argv[1:]:
        evaluate(scene_name)
