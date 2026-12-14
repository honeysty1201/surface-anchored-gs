"""The Gaussian base: training with the GSPrior recipe, loading, and the per-pixel contributors used for voting.

  python -m segmentation.base <scene> ...   -> outputs/<scene>/base/{chkpnt40000.pth, ...}
"""
import argparse
import json
import subprocess
import sys
from types import SimpleNamespace

import torch

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from segmentation import paths

ITERATIONS = 40000


def train(scene):
    """GSPrior's 40k schedule (TSDF prior at 20k / 30k / 40k) with the Tanks & Temples densification threshold."""
    c = paths.config(scene)
    model = paths.out(scene) / 'base'
    model.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, 'train.py', '-s', paths.data(scene), '-m', model, '-r', 1, '--check_finite',
               '--tsdf_bounds', json.dumps(c['tsdf_bounds']), '--tsdf_voxel_size', c['tsdf_voxel_size'],
               '--tsdf_depth_trunc', c['tsdf_depth_trunc'], '--tsdf_trunc', *c['tsdf_trunc'],
               '--densify_abs_grad_threshold', 0.00015]
    with (model / 'train.log').open('w') as log:
        subprocess.run(list(map(str, command)), cwd=paths.ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def load(scene):
    """(Gaussians, training cameras sorted by name, test cameras sorted by name, pipeline settings)."""
    parser = argparse.ArgumentParser()
    ModelParams(parser), PipelineParams(parser), OptimizationParams(parser)
    config = parser.parse_args([])
    config.source_path, config.model_path = str(paths.data(scene)), str(paths.out(scene) / 'base')
    config.resolution, config.preload_img = 1, False
    gaussians = GaussianModel(config.sh_degree)
    s = Scene(config, gaussians, shuffle=False)
    state = torch.load(paths.out(scene) / f'base/chkpnt{ITERATIONS}.pth', map_location='cuda', weights_only=False)
    gaussians.restore(state['model'], config)
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False)
    return (gaussians, sorted(s.getTrainCameras(), key=lambda c: c.image_name),
            sorted(s.getTestCameras(), key=lambda c: c.image_name), pipe)


@torch.no_grad()
def contributions(camera, gaussians, pipe):
    """Flattened (pixel, Gaussian, alpha * T) of the top-50 contributors of every pixel."""
    ids, weights = render(camera, gaussians, pipe, torch.zeros(3, device='cuda'), return_depth_normal=False,
                          return_topk=True)['topk']
    H, W, K = ids.shape
    pixel = torch.arange(H * W, device='cuda').repeat_interleave(K)
    ids, weights = ids.reshape(-1).long(), weights.reshape(-1)
    keep = ids >= 0
    return pixel[keep], ids[keep], weights[keep]


if __name__ == '__main__':
    for name in sys.argv[1:]:
        train(name)
