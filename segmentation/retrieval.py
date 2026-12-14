"""Open-vocabulary retrieval of the 3D nodes (THGS's protocol): a CLIP feature per node, similarity to the prompt
against the canonical phrases, and the union of the 3 best nodes over L2 and L3."""
import numpy as np
import torch
import torch.nn.functional as F

from segmentation import paths
from segmentation.base import contributions

IMAGE_WEIGHT = .6  # of the image similarity in the fusion with the names
TOP = 3


def node_labels(scene):
    """Per level, the node (1..n, 0 = none) of every Gaussian."""
    labels = {}
    with np.load(paths.out(scene) / 'ids.npz') as d:
        for level in (2, 3):
            ids, index = np.unique(d[f'level{level}'], return_inverse=True)
            labels[level] = torch.tensor(index + (ids[0] > 0), device='cuda').long()
    return labels


@torch.no_grad()
def node_features(scene, gaussians, cameras, pipe, labels, level, mask_features):
    """(nodes + 1, 512), as THGS's feat_assign=2. Per view: every Gaussian takes the SAM mask (of `level`) that holds
    >= 60 % of its alpha * T; a node's feature is the mean of its Gaussians' mask features, masks with < 30 % of them
    ignored. Views are summed, weighted by the visible fraction of the node.
    mask_features(view name) -> (masks, 512); zero rows = no feature."""
    n, K = len(labels), int(labels.max()) + 1
    total = lambda index, value, size: torch.zeros(size, *value.shape[1:], device='cuda').index_add_(0, index, value)
    size = torch.bincount(labels, minlength=K).float()
    feature = torch.zeros(K, 512, device='cuda')
    for camera in cameras:
        clip = torch.as_tensor(mask_features(camera.image_name), device='cuda')
        M = len(clip)
        sam = torch.tensor(paths.sam_map(scene, camera.image_name, level, camera.image_height, camera.image_width),
                           device='cuda').long().reshape(-1)
        pixel, g, w = contributions(camera, gaussians, pipe)
        visible = total(g, w, n) > 1e-4
        mask = sam[pixel]
        known = mask >= 0
        key, inverse = torch.unique(g[known] * M + mask[known], return_inverse=True)
        mass = total(inverse, w[known], len(key))
        dominant = mass >= .6 * total(key // M, mass, n)[key // M]  # at most one mask per Gaussian
        node, mask = labels[key[dominant] // M], key[dominant] % M
        key, count = torch.unique(node[node > 0] * M + mask[node > 0], return_counts=True)
        node, mask, count = key // M, key % M, count.float()
        ratio = count / total(node, count, K)[node]
        use = ratio >= .3
        seen = total(labels[visible], torch.ones(int(visible.sum()), device='cuda'), K) / size.clamp_min(1)
        feature += F.normalize(total(node[use], ratio[use, None] * clip[mask[use]], K), dim=-1) * seen[:, None]
    return F.normalize(feature, dim=-1)


def image_features(scene, gaussians, cameras, pipe, labels):
    return {level: node_features(scene, gaussians, cameras, pipe, labels[level], level,
                                 lambda view: paths.clip_features(scene, view)) for level in labels}


def name_features(scene, gaussians, cameras, pipe, labels, names, clip):
    """The same with the CLIP text feature of each L2 mask's name in place of its image feature (both levels use the L2
    names), over the named views."""
    encoded = {name: clip.text(name)[0].cpu().numpy() for name in {n for masks in names.values() for n in masks.values()}}

    def mask_features(view):
        feature = np.zeros_like(paths.clip_features(scene, view))
        for mask, name in names[view].items():
            feature[mask] = encoded[name]
        return feature
    named = [c for c in cameras if c.image_name in names]
    return {level: node_features(scene, gaussians, named, pipe, labels[level], 2, mask_features) for level in labels}


def similarity(feature, text):
    """LERF relevancy: the lowest softmax score of the prompt (row 0 of text) against each canonical phrase."""
    logit = feature @ text.T
    return torch.softmax(10 * torch.stack((logit[:, :1].expand(-1, logit.shape[1] - 1), logit[:, 1:]), -1), -1)[..., 0].min(1).values


def fused_similarity(image, name, text):
    """Image similarity plus the z-scored name similarity, on the scale of the image similarity. Nodes without a name
    keep their image similarity."""
    s, t = similarity(image, text), similarity(name, text)
    has = name.abs().sum(1) > 0
    has[0] = False
    z = (t - t[has].mean()) / t[has].std().clamp_min(1e-6)
    return torch.where(has, s + (1 - IMAGE_WEIGHT) / IMAGE_WEIGHT * s[1:].std() * z, s)


def retrieve(labels, scores):
    """Member mask of the Gaussians for scores[level] = similarity per node, and the chosen (score, level, node)."""
    candidates = []
    for level, score in scores.items():
        score[0] = -1  # not a node
        candidates += [(float(s), level, int(i)) for s, i in zip(*torch.topk(score, TOP))]
    chosen = sorted(candidates, key=lambda c: -c[0])[:TOP]
    member = torch.zeros(len(labels[2]), dtype=torch.bool, device='cuda')
    for _, level, node in chosen:
        member |= labels[level] == node
    return member, chosen
