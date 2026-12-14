"""The method: trained Gaussians + SAM masks -> two nested levels of object IDs on the Gaussians.

  python -m segmentation.segment <scene> ...
  -> outputs/<scene>/ids.npz (level2, level3: ID per Gaussian, 0 = none) and timing.json (seconds per stage)
"""
import json
import sys
import time

import numpy as np

from segmentation import paths
from segmentation.base import load
from segmentation.grouping import LEVELS, collect, group
from segmentation.labeling import gaussian_samples, label_level, nest, sam_evidence
from segmentation.surface import Voxels, depth_views


def segment(scene):
    timing, start = {}, time.time()

    def done(stage):
        nonlocal start
        timing[stage], start = round(time.time() - start, 1), time.time()
    scale = paths.config(scene)['scale']
    gaussians, cameras, _, pipe = load(scene)
    done('load')
    views = depth_views(gaussians, cameras, pipe, scale)
    done('depth')
    voxels = Voxels(views)
    done('voxels')
    masks = collect(scene, voxels, views, [c.image_path for c in cameras])
    done('masks')
    edges, mass = sam_evidence(scene, voxels, views)
    nodes = gaussian_samples(gaussians, voxels, scale)
    done('evidence')
    labels = {}
    for level in LEVELS:
        roots = group(masks[level], level, len(views))
        done(f'group_L{level}')
        labels[level] = label_level(scene, level, voxels, views, masks[level], roots, edges, mass[level], nodes,
                                    gaussians, cameras, pipe)
        done(f'label_L{level}')
    np.savez(paths.out(scene) / 'ids.npz', level2=nest(labels[2], labels[3]), level3=labels[3])
    timing['total'] = round(sum(timing.values()), 1)
    (paths.out(scene) / 'timing.json').write_text(json.dumps(timing, indent=1) + '\n')
    print(scene, f'{len(voxels.xyz)} voxels, {len(gaussians.get_xyz)} Gaussians', timing, flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        segment(name)
