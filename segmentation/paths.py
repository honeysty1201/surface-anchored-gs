"""Locations, all relative to the repository. A scene is written <dataset>/<name>, e.g. lerf_ovs/ramen, 3dovs/sofa,
lerf_mask/ramen.

data/raw/{lerf_ovs,3dovs,lerf_mask}   the datasets as distributed (links)
data/checkpoints                      sam_vit_h_4b8939.pth, grounding-dino-base/ (links)
data/<scene>                          images, sparse/0, split.json, config.json (prepare.py), language_features (encode.py)
outputs/<scene>                       base/ (training), ids.npz, names/, results
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / 'data/checkpoints'


def raw(scene):
    return ROOT / 'data/raw' / scene


def data(scene):
    return ROOT / 'data' / scene


def out(scene):
    return ROOT / 'outputs' / scene


def config(scene):
    return json.loads((data(scene) / 'config.json').read_text())


def sam_map(scene, view, level, height=None, width=None):
    """SAM mask index per pixel (-1 = none) of one view at level 1 (small), 2 (medium) or 3 (large), sampled at
    height x width if given. The indices also select the rows of clip_features."""
    sam = np.load(data(scene) / 'language_features' / f'{view}_s.npy', mmap_mode='r')[level]
    if height:
        sy = ((np.arange(height) + .5) * sam.shape[0] / height).astype(int)
        sx = ((np.arange(width) + .5) * sam.shape[1] / width).astype(int)
        sam = sam[sy[:, None], sx[None, :]]
    return sam.astype(np.int32)


def clip_features(scene, view):
    return np.load(data(scene) / 'language_features' / f'{view}_f.npy')


def split(scene):
    return json.loads((data(scene) / 'split.json').read_text())
