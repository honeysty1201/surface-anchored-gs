"""SAM masks at three levels and the CLIP feature of every mask, per training view (LangSplat's preprocessing).

  python -m segmentation.encode <scene> ...   -> data/<scene>/language_features/<view>_{s,f}.npy
  _s: (4, height, width) mask index per pixel, -1 = none; levels 0 default, 1 small, 2 medium, 3 large
  _f: (masks of all levels, 512)
"""
import random
import sys

import cv2
import numpy as np
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import torch
from tqdm import tqdm

from segmentation import paths
from segmentation.clip import Clip


def mask_nms(masks, iou_threshold=.8, score_threshold=.7, inner_threshold=.5):
    """LangSplat's mask_nms: drops masks that nearly repeat a better one or are mostly explained by one that contains
    them, and masks of low quality."""
    scores = torch.tensor([m['stability_score'] * m['predicted_iou'] for m in masks], device='cuda', dtype=torch.float64)
    scores, order = scores.sort(descending=True)
    flat = torch.from_numpy(np.stack([m['segmentation'] for m in masks])).cuda()[order].flatten(1).float()
    inter = flat @ flat.T
    area = flat.sum(1)
    iou = (inter / (area[:, None] + area[None] - inter)).triu(1)
    of_row, of_column = inter / area[:, None], inter / area[None]
    inside = torch.where((of_row < .5) & (of_column >= .85), 1 - of_row * of_column, 0.)  # column's mask inside row's
    keep = (iou.amax(0) <= iou_threshold) & (scores > score_threshold)
    keep &= (inside.triu(1).amax(0) <= 1 - inner_threshold) & (inside.tril(1).amax(0) <= 1 - inner_threshold)
    kept = set(order[keep].tolist())
    return [m for i, m in enumerate(masks) if i in kept]


def tile(mask, image):
    """The mask's bounding box with the rest blacked out, padded to a square, 224 x 224."""
    x, y, w, h = np.int32(mask['bbox'])
    crop = np.where(mask['segmentation'][..., None], image, 0).astype(np.uint8)[y:y + h, x:x + w]
    side = max(w, h)
    square = np.zeros((side, side, 3), np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = crop
    return cv2.resize(square, (224, 224))


def encode(scene, generator, clip):
    folder = paths.data(scene) / 'language_features'
    folder.mkdir(exist_ok=True)
    for path in tqdm(sorted((paths.data(scene) / 'images').iterdir()), desc=scene):
        if path.stem not in paths.split(scene)['train'] or (folder / f'{path.stem}_s.npy').exists():
            continue
        image = cv2.imread(str(path))
        if image.shape[0] > 1080:
            down = image.shape[0] / 1080
            image = cv2.resize(image, (int(image.shape[1] / down), int(image.shape[0] / down)))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        maps, features, count = [], [], 0
        for masks in generator.generate(image):
            masks = mask_nms(masks)
            index = np.full(image.shape[:2], -1, np.float32)
            for i, mask in enumerate(masks):
                index[mask['segmentation']] = count + i
            count += len(masks)
            tiles = np.stack([tile(m, image) for m in masks]).astype(np.float32)
            features.append(clip.image(torch.from_numpy(tiles).permute(0, 3, 1, 2).cuda() / 255).float().cpu().numpy())
            maps.append(index)
        np.save(folder / f'{path.stem}_f.npy', np.concatenate(features))
        np.save(folder / f'{path.stem}_s.npy', np.stack(maps))


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    sam = sam_model_registry['vit_h'](checkpoint=str(paths.CHECKPOINTS / 'sam_vit_h_4b8939.pth')).cuda()
    mask_generator = SamAutomaticMaskGenerator(model=sam, points_per_side=32, pred_iou_thresh=.7, box_nms_thresh=.7,
                                               stability_score_thresh=.85, crop_n_layers=1,
                                               crop_n_points_downscale_factor=1, min_mask_region_area=100)
    encoder = Clip()
    for name in sys.argv[1:]:
        encode(name, mask_generator, encoder)
