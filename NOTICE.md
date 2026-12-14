# Notice

- `train.py`, `arguments/`, `scene/`, `gaussian_renderer/`, `utils/` and `submodules/` derive from GSPrior (commit
  dcb7c89fb6b60f068b440de45d064ecc7fbcba55), which builds on PGSR and 3D Gaussian Splatting (Inria, GRAPHDECO). They keep
  their original headers and the Gaussian Splatting license (`submodules/diff-plane-rasterization/LICENSE.md`:
  non-commercial research and evaluation use).
  Changes: TSDF bounds and voxel size per scene, [X, Y, Z] axis order of the TSDF lookup, resumable checkpoints, no NaN
  gradients from pixels outside the neighbouring view, COLMAP points read without writing to the dataset.
- `submodules/diff-plane-rasterization-topk` is the same rasterizer, also returning the first 50 contributors per pixel.
- `segmentation/encode.py` reimplements LangSplat's SAM / CLIP preprocessing, with its fork of Segment Anything.
- `segmentation/grouping.py` uses the Mutex Watershed (Wolf et al., TPAMI 2020).
- `segmentation/retrieval.py` and `evaluate_ovs.py` follow THGS's node features and evaluation; `evaluate_lerf_mask.py`
  follows Gaussian Grouping's.
