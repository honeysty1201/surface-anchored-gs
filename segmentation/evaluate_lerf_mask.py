"""LERF-Mask, with Gaussian Grouping's protocol: Grounding DINO + SAM segment the prompt in the first rendered test view;
the 3D IDs with more than 70 % of their pixels inside that mask form the object, whose mask in every test view is scored
by IoU and boundary IoU. Averaged per prompt, then over the prompts.

  python -m segmentation.evaluate_lerf_mask <scene> ...   -> outputs/<scene>/lerf_mask/{result.json, masks}
"""
import json
import sys

import cv2
import numpy as np
from segment_anything import SamPredictor, sam_model_registry
import torch
from transformers import AutoProcessor, GroundingDinoForObjectDetection

from gaussian_renderer import render
from segmentation import paths
from segmentation.base import contributions, load

PROMPTS = {  # Gaussian Grouping's
    'figurines': ['green apple', 'green toy chair', 'old camera', 'porcelain hand', 'red apple', 'red toy chair',
                  'rubber duck with red hat'],
    'ramen': ['chopsticks', 'egg', 'glass of water', 'pork belly', 'wavy noodles in bowl', 'yellow bowl'],
    'teatime': ['apple', 'bag of cookies', 'coffee mug', 'cookies on a plate', 'paper napkin', 'plate', 'sheep',
                'spoon handle', 'stuffed bear', 'tea in a glass']}


@torch.no_grad()
def render_view(camera, gaussians, pipe, labels):
    """RGB image, and per pixel the ID with the largest alpha * T."""
    rgb = render(camera, gaussians, pipe, torch.zeros(3, device='cuda'))['render'].clamp(0, 1).permute(1, 2, 0)
    pixel, g, w = contributions(camera, gaussians, pipe)
    base = int(labels.max()) + 1
    key, inverse = torch.unique(pixel * base + labels[g], return_inverse=True)
    mass = torch.zeros(len(key), device='cuda').index_add_(0, inverse, w)
    best = torch.zeros(camera.image_height * camera.image_width, device='cuda').scatter_reduce_(0, key // base, mass, 'amax')
    win = mass >= best[key // base]
    ids = torch.zeros_like(best, dtype=torch.long)
    ids[key[win] // base] = key[win] % base
    return (rgb * 255).round().byte().cpu().numpy(), ids.view(camera.image_height, camera.image_width).cpu().numpy()


class Grounding:
    """Text prompt -> mask in one image (Grounding DINO boxes, SAM masks, their union)."""

    def __init__(self, image):
        folder = paths.CHECKPOINTS / 'grounding-dino-base'
        self.image = image
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.detector = GroundingDinoForObjectDetection.from_pretrained(folder, local_files_only=True,
                                                                        disable_custom_kernels=True).cuda().eval()
        self.predictor = SamPredictor(sam_model_registry['vit_h'](checkpoint=str(paths.CHECKPOINTS / 'sam_vit_h_4b8939.pth')).cuda())
        self.predictor.set_image(image)

    @torch.no_grad()
    def __call__(self, prompt):
        size = self.image.shape[:2]
        inputs = self.processor(images=self.image, text=prompt + '.', return_tensors='pt').to('cuda')
        boxes = self.processor.post_process_grounded_object_detection(
            self.detector(**inputs), inputs.input_ids, threshold=.3, text_threshold=.45, target_sizes=[size])[0]['boxes']
        if not len(boxes):
            return np.zeros(size, bool)
        masks, _, _ = self.predictor.predict_torch(None, None, boxes=self.predictor.transform.apply_boxes_torch(boxes, size),
                                                   multimask_output=False)
        return masks.any(dim=0)[0].cpu().numpy()


def iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def boundary(mask):
    width = max(1, round(.02 * float(np.hypot(*mask.shape))))
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return mask & (cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=width)[1:-1, 1:-1] == 0)


def evaluate(scene):
    gaussians, _, cameras, pipe = load(scene)
    with np.load(paths.out(scene) / 'ids.npz') as d:
        labels = torch.tensor(d['level2'], device='cuda')
    views = {c.image_name: render_view(c, gaussians, pipe, labels) for c in cameras}
    rgb, first = views[min(views)]
    grounding = Grounding(rgb)
    folder = paths.out(scene) / 'lerf_mask'
    rows = []
    for prompt in PROMPTS[scene.split('/')[1]]:
        mask = grounding(prompt)
        chosen = [i for i in np.unique(first) if mask[first == i].mean() > .7]
        for path in sorted((paths.raw(scene) / 'test_mask').glob(f'*/{prompt}.png')):
            view = f'test_{path.parent.name}'
            truth = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 128
            found = np.isin(views[view][1], chosen)
            (folder / view).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / view / f'{prompt}.png'), found * np.uint8(255))
            found = cv2.resize(found.astype(np.uint8), truth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            rows.append(dict(view=view, prompt=prompt, IoU=iou(found, truth), boundary_IoU=iou(boundary(found), boundary(truth))))
    result = dict(scene=scene, prompts=rows)
    for metric in ('IoU', 'boundary_IoU'):
        per_prompt = [np.mean([r[metric] for r in rows if r['prompt'] == p]) for p in {r['prompt'] for r in rows}]
        result['m' + metric] = float(np.mean(per_prompt))
    (folder / 'result.json').write_text(json.dumps(result, indent=1) + '\n')
    print(scene, f'mIoU {100 * result["mIoU"]:.1f}  mBIoU {100 * result["mboundary_IoU"]:.1f}', flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        evaluate(name)
