# surface-anchored-gs

Tracking-free open-vocabulary 3D segmentation on Gaussian Splatting. SAM masks of all training views are compared on the
surface voxels of the trained Gaussians, so masks of any two views can be matched without a tracker, and grouped into
two nested levels of 3D objects.

```
base       python -m segmentation.prepare | encode | base   dataset, SAM masks + CLIP features, 40k GSPrior training
method     python -m segmentation.segment                   Gaussians + SAM masks -> nested IDs on the Gaussians
              surface.py, tsdf.py    rendered depth -> TSDF -> surface voxels
              grouping.py            masks on the voxels -> signed graph -> Mutex Watershed -> mask groups
              labeling.py            groups -> voxel labels -> Gaussian labels (samples, then SAM vote) -> nested IDs
names      python -m segmentation.naming                    VLM names for SAM masks (optional)
evaluate   python -m segmentation.evaluate_ovs              LERF-OVS, 3D-OVS   (retrieval.py)
           python -m segmentation.evaluate_lerf_mask        LERF-Mask
```

`train.py`, `arguments/`, `scene/`, `gaussian_renderer/`, `utils/` are the Gaussian training, derived from GSPrior
(see [NOTICE.md](NOTICE.md)).

## Setup

```bash
pixi install && pixi run install-extensions     # linux-aarch64, CUDA 12.6; see docs/environment.md
mkdir -p data/raw data/checkpoints
ln -s <LERF-OVS>  data/raw/lerf_ovs             # <scene>/{images,sparse}, label/<scene>/*.json
ln -s <3D-OVS>    data/raw/3dovs                # <scene>/{images,sparse,database.db,poses_bounds.npy,segmentations}
ln -s <LERF-Mask> data/raw/lerf_mask            # <scene>/{images,sparse,test_mask}
ln -s <sam_vit_h_4b8939.pth> data/checkpoints/
ln -s <IDEA-Research/grounding-dino-base> data/checkpoints/grounding-dino-base      # LERF-Mask only
```

## Run

A scene is `<dataset>/<name>`: `lerf_ovs/{figurines,ramen,teatime,waldo_kitchen}`, `3dovs/{bed,bench,lawn,room,sofa}`,
`lerf_mask/{figurines,ramen,teatime}`. Every command takes any number of scenes.

```bash
pixi shell
S=lerf_ovs/ramen
python -m segmentation.prepare $S        # -> data/$S
python -m segmentation.encode $S         # -> data/$S/language_features
python -m segmentation.base $S           # -> outputs/$S/base
python -m segmentation.segment $S        # -> outputs/$S/ids.npz, timing.json
export AZURE_OPENAI_ENDPOINT=... AZURE_OPENAI_API_KEY=...
python -m segmentation.naming $S         # -> outputs/$S/names (optional)
python -m segmentation.evaluate_ovs $S   # -> outputs/$S/ovs/{image,image_name}.json
```

For `lerf_mask` scenes the last two steps are replaced by `python -m segmentation.evaluate_lerf_mask $S`.

## Results

mIoU (%), names by gpt-5.5; the bases are GSPrior 40k.

| lerf_ovs | figurines | ramen | teatime | waldo_kitchen | mean |
|---|---|---|---|---|---|
| without names | 65.6 | 33.9 | 81.6 | 55.0 | 59.0 |
| with names | 66.8 | 50.9 | 81.6 | 62.5 | 65.4 |

| 3dovs | bed | bench | lawn | room | sofa | mean |
|---|---|---|---|---|---|---|
| without names | 81.0 | 92.9 | 97.6 | 91.3 | 80.9 | 88.7 |
| with names | 81.0 | 92.8 | 97.6 | 91.4 | 84.7 | 89.5 |

| lerf_mask | figurines | ramen | teatime | mean |
|---|---|---|---|---|
| mIoU | 67.9 | 77.4 | 73.7 | 73.0 |
| mBIoU | 65.6 | 69.1 | 70.0 | 68.2 |
