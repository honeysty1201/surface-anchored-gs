"""Mask groups -> voxel labels -> Gaussian labels -> nested IDs."""
import numpy as np
from numba import njit, prange
from scipy import sparse
import torch

from segmentation import paths
from segmentation.base import contributions
from segmentation.grouping import LEVELS, boundaries, row_max
from segmentation.surface import H


@njit(parallel=True)
def edge_support(edges, masks, confidence):
    """Per voxel edge, over the views that see both ends in a mask: summed confidence, and the share of it in which both
    ends are in the same mask."""
    support, agreement = np.zeros(len(edges), np.float32), np.zeros(len(edges), np.float32)
    for e in prange(len(edges)):
        i, j = edges[e]
        total = same = 0.
        for v in range(masks.shape[0]):
            if masks[v, i] >= 0 and masks[v, j] >= 0:
                c = confidence[v, i] * confidence[v, j]
                total += c
                if masks[v, i] == masks[v, j]:
                    same += c
        support[e], agreement[e] = total, same / max(total, 1e-12)
    return support, agreement


def sam_evidence(scene, voxels, views):
    """From projecting the voxels into every view: edge support / agreement of the small (L1) masks, and per level the
    summed confidence of each voxel's observations inside a mask."""
    small = np.full((len(views), len(voxels.xyz)), -1, np.int32)
    confidence = np.zeros(small.shape, np.float32)
    mass = {level: np.zeros(len(voxels.xyz)) for level in LEVELS}
    for v, view in enumerate(views):
        ids, x, y, c = voxels.project(view)
        height, width = view.depth.shape
        for level in (1, *LEVELS):
            sam = paths.sam_map(scene, view.name, level)
            sy = np.floor((y + .5) * sam.shape[0] / height).astype(int).clip(0, sam.shape[0] - 1)
            sx = np.floor((x + .5) * sam.shape[1] / width).astype(int).clip(0, sam.shape[1] - 1)
            label = sam[sy, sx]
            known = label >= 0
            if level == 1:
                small[v, ids[known]], confidence[v, ids[known]] = label[known], c[known]
            else:
                mass[level][ids[known]] += c[known]
    return edge_support(voxels.edges, small, confidence), mass


def voxel_vote(observations, roots):
    """Label = group of most of the voxel's observations if it has enough of them and the group has >= 2 masks, else -1.
    Also returns the observation mass per voxel and group."""
    n = observations.shape[1]
    mass = (observations @ sparse.csr_matrix((np.ones(n, np.float32), (np.arange(n), roots)), shape=(n, n))).tocsr()
    label, top = row_max(mass)
    total = np.asarray(mass.sum(axis=1)).ravel()
    known = (top >= 1.2) & (top / total.clip(min=1e-8) >= .56) & (np.bincount(roots, minlength=n)[label] >= 2)
    return np.where(known, label, -1).astype(np.int32), mass


def complete_from_depth(scene, voxels, views, masks, roots, labels, mass, level):
    """Unlabelled voxels: projected into every view, they take the group of the mask they fall in (interior pixels,
    depth within H) if the views agree."""
    unknown = np.flatnonzero(labels < 0)
    points = np.ascontiguousarray(voxels.xyz[unknown], dtype=np.float32)
    valid_group = np.bincount(roots, minlength=len(roots)) >= 2
    rows, columns, weights = [], [], []
    for v, view in enumerate(views):
        height, width = view.depth.shape
        camera = (points - view.c2w[:3, 3]) @ view.c2w[:3, :3]
        z = camera[:, 2]
        uv = (camera @ view.K)[:, :2] / np.maximum(z[:, None], .01)
        index = np.flatnonzero((z > 0) & (uv[:, 0] >= -.5) & (uv[:, 0] < width - .5) & (uv[:, 1] >= -.5) & (uv[:, 1] < height - .5))
        x, y = np.floor(uv[index] + .5).astype(np.int32).T
        depth = view.depth[y, x]
        dz = np.abs(depth - z[index])
        sam = paths.sam_map(scene, view.name, level, height, width)
        of_view = (masks.view == v) & valid_group[roots]
        table = np.full(int(sam.max()) + 2, -1, np.int32)
        table[masks.sam_id[of_view] + 1] = roots[of_view]
        groups = table[sam[y, x] + 1]
        keep = (depth > 0) & (dz <= H) & (groups >= 0) & ~boundaries(sam)[y, x]
        rows.append(index[keep])
        columns.append(groups[keep])
        weights.append(np.exp(-.5 * (dz[keep] / (.65 * H)) ** 2))
    votes = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
                              shape=(len(unknown), len(roots)))
    group, top = row_max(votes)
    total = np.asarray(votes.sum(axis=1)).ravel()
    own = np.asarray(mass[unknown].sum(axis=1)).ravel()
    matching = np.asarray(mass[unknown, group]).ravel()
    accept = (top >= 1.45) & (top >= .73 * total) & ((own < .8) | (matching >= .55 * own))
    result = labels.copy()
    result[unknown[accept]] = group[accept]
    return result


def fill(labels, mass, voxels, support, agreement):
    """Labels spread to unlabelled neighbours across edges that neither SAM nor the geometry separates."""
    okay = ((support < .5) | (agreement >= .65)) & (voxels.edge_cost <= .65)
    a, b = voxels.edges[okay].T
    weights = np.where(support[okay] < .5, .30, agreement[okay]).astype(np.float32) * np.exp(-voxels.edge_cost[okay])
    own = np.asarray(mass.sum(axis=1)).ravel()
    out = labels.copy()
    for _ in range(6):
        from_a = (out[a] >= 0) & (out[b] < 0)
        from_b = (out[b] >= 0) & (out[a] < 0)
        source, target = np.r_[a[from_a], b[from_b]], np.r_[b[from_a], a[from_b]]
        if not len(target):
            break
        ids, row = np.unique(target, return_inverse=True)
        votes = sparse.csr_matrix((np.r_[weights[from_a], weights[from_b]], (row, out[source])), shape=(len(ids), int(out.max()) + 1))
        winner, top = row_max(votes)
        total = np.asarray(votes.sum(axis=1)).ravel()
        matching = np.asarray(mass[ids, winner]).ravel()
        take = ((own[ids] < .8) | ((matching >= .58) & (matching >= .45 * own[ids]))) & (top >= 2.1) & (top >= .86 * total)
        out[ids[take]] = winner[take]
    return out


def rotations(q):
    w, x, y, z = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def gaussian_samples(gaussians, voxels, scale, seed=11):
    """Voxel (-1 = none) of 32 samples from every Gaussian's covariance, (n, 32)."""
    xyz = gaussians._xyz.detach().cpu().numpy() / np.float32(scale)
    size = np.exp((gaussians._scaling.detach().cpu().numpy() - np.float32(np.log(scale))).astype(np.float64))
    rotation = rotations(gaussians._rotation.detach().cpu().numpy().astype(np.float64))
    rng = np.random.default_rng(seed)
    nodes = np.empty((len(xyz), 32), np.int32)
    for start in range(0, len(xyz), 2048):
        block = slice(start, min(start + 2048, len(xyz)))
        z = rng.normal(size=(block.stop - start, 16, 3))
        z = np.concatenate([z, -z], axis=1)
        points = xyz[block, None].astype(np.float64) + np.einsum('bij,bkj->bki', rotation[block], z * size[block, None])
        nodes[block] = voxels.index(points.reshape(-1, 3)).reshape(-1, 32)
    return nodes


def sample_vote(nodes, voxel_ids, direct, mass):
    """Gaussian label (0 = none) = the label of most of its samples; a sample counts by its voxel's SAM evidence, and
    less if the voxel's label was only filled in (not `direct`)."""
    known = (nodes >= 0) & (voxel_ids[nodes.clip(min=0)] > 0)
    g, k = np.nonzero(known)
    node = nodes[g, k]
    weight = np.maximum(.15, mass[node] / (mass[node] + 2)) * np.where(direct[node], 1., .65)
    return row_max(sparse.csr_matrix((weight, (g, voxel_ids[node])), shape=(len(nodes), int(voxel_ids.max()) + 1)))[0]


@torch.no_grad()
def sam_vote(gaussians, cameras, pipe, targets, initial, count, prior=.5, merge=8):
    """Gaussian label = the one with the largest alpha * T, summed over the pixels of all views (targets(camera) -> label
    1..count per pixel, 0 = none) plus prior * (the Gaussian's total) for its `initial` label. Gaussians that contribute
    to no labelled pixel keep `initial`. The sums are merged every `merge` views to bound the memory."""
    n, base = len(initial), count + 1

    def merged(keys, values):
        key, inverse = torch.unique(torch.cat(keys), return_inverse=True)
        return key, torch.zeros(len(key), device='cuda').index_add_(0, inverse, torch.cat(values))
    keys, values = [torch.zeros(0, dtype=torch.long, device='cuda')], [torch.zeros(0, device='cuda')]
    for i, camera in enumerate(cameras):
        pixel, g, w = contributions(camera, gaussians, pipe)
        label = targets(camera)[pixel]
        k = label > 0
        key, value = merged([g[k] * base + label[k]], [w[k]])
        keys.append(key)
        values.append(value)
        del pixel, g, w, label, k
        if len(keys) > merge or i + 1 == len(cameras):
            key, value = merged(keys, values)
            keys, values = [key], [value]
    total = torch.zeros(n, device='cuda').index_add_(0, key // base, value)
    has_prior = torch.nonzero((initial > 0) & (total > 0)).squeeze(1)
    key, value = merged([key, has_prior * base + initial[has_prior]], [value, prior * total[has_prior]])
    order = torch.argsort(value, descending=True)
    order = order[torch.argsort(key[order] // base, stable=True)]
    g = key[order] // base
    first = torch.ones(len(g), dtype=torch.bool, device='cuda')
    first[1:] = g[1:] != g[:-1]
    result = initial.clone()
    result[g[first]] = key[order][first] % base
    return result


def label_level(scene, level, voxels, views, masks, roots, edges, mass, nodes, gaussians, cameras, pipe):
    """Gaussian labels (0 = none) of one SAM level."""
    direct, observed = voxel_vote(masks.observations, roots)
    labels = complete_from_depth(scene, voxels, views, masks, roots, direct, observed, level)
    labels = fill(labels, observed, voxels, *edges)
    groups, compact = np.unique(labels, return_inverse=True)
    voxel_ids = compact if groups[0] < 0 else compact + 1  # 0 = no label
    groups = groups[groups >= 0]
    initial = sample_vote(nodes, voxel_ids, direct >= 0, mass)
    to_label = np.zeros(len(roots), np.int64)
    to_label[groups] = np.arange(len(groups)) + 1
    of_view = {view.name: v for v, view in enumerate(views)}

    def targets(camera):
        sam = paths.sam_map(scene, camera.image_name, level, camera.image_height, camera.image_width)
        mine = masks.view == of_view[camera.image_name]
        table = np.zeros(sam.max() + 2, np.int64)
        table[masks.sam_id[mine] + 1] = to_label[roots[mine]]
        return torch.tensor(table[sam.ravel() + 1], device='cuda')
    return sam_vote(gaussians, cameras, pipe, targets, torch.tensor(initial, device='cuda'), len(groups)).cpu().numpy()


def nest(fine, coarse):
    """IDs of the (coarse, fine) label pairs, so that every fine node lies inside one coarse node."""
    pair = np.unique(np.stack([coarse, fine], 1), axis=0, return_inverse=True)[1].ravel() + 1
    return np.where((coarse > 0) & (fine > 0), pair, 0)
