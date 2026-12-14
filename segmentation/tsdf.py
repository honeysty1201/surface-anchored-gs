"""Sparse TSDF of the rendered depth maps, integrated one x-slab at a time on the GPU. Only the voxels near the surface
(observed, |tsdf| <= .5) and their 6-neighbours are kept, so memory scales with the surface and not with the box.
"""
import numpy as np
import pycuda.driver as cuda
import pycuda.gpuarray as gpuarray
from pycuda.compiler import SourceModule
import torch

INTEGRATE = r"""
__global__ void integrate(float *tsdf, float *weight, long long offset, long long count, int dim_y, int dim_z,
                          float ox, float oy, float oz, const float *intr, const float *pose, float voxel_size,
                          int im_h, int im_w, float trunc_margin, float obs_weight, const float *depth_im) {
    long long local = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count)
        return;
    long long voxel_idx = offset + local;
    // index -> grid coordinates as in utils/fusion.py (float division included)
    float voxel_x = floorf(((float)voxel_idx)/((float)(dim_y*dim_z)));
    float voxel_y = floorf(((float)(voxel_idx-((long long)voxel_x)*dim_y*dim_z))/((float)dim_z));
    float voxel_z = (float)(voxel_idx-((long long)voxel_x)*dim_y*dim_z-((long long)voxel_y)*dim_z);
    float pt_x = ox+voxel_x*voxel_size;
    float pt_y = oy+voxel_y*voxel_size;
    float pt_z = oz+voxel_z*voxel_size;
    float tmp_pt_x = pt_x-pose[0*4+3];
    float tmp_pt_y = pt_y-pose[1*4+3];
    float tmp_pt_z = pt_z-pose[2*4+3];
    float cam_pt_x = pose[0*4+0]*tmp_pt_x+pose[1*4+0]*tmp_pt_y+pose[2*4+0]*tmp_pt_z;
    float cam_pt_y = pose[0*4+1]*tmp_pt_x+pose[1*4+1]*tmp_pt_y+pose[2*4+1]*tmp_pt_z;
    float cam_pt_z = pose[0*4+2]*tmp_pt_x+pose[1*4+2]*tmp_pt_y+pose[2*4+2]*tmp_pt_z;
    int pixel_x = (int) roundf(intr[0*3+0]*(cam_pt_x/cam_pt_z)+intr[0*3+2]);
    int pixel_y = (int) roundf(intr[1*3+1]*(cam_pt_y/cam_pt_z)+intr[1*3+2]);
    if (pixel_x < 0 || pixel_x >= im_w || pixel_y < 0 || pixel_y >= im_h || cam_pt_z<0)
        return;
    float depth_value = depth_im[pixel_y*im_w+pixel_x];
    if (depth_value == 0)
        return;
    float depth_diff = depth_value-cam_pt_z;
    if (depth_diff < -trunc_margin)
        return;
    float dist = fmin(1.0f,depth_diff/trunc_margin);
    float w_old = weight[local];
    float w_new = w_old + obs_weight;
    weight[local] = w_new;
    tsdf[local] = (tsdf[local]*w_old+obs_weight*dist)/w_new;
}
"""

SELECT = r"""
__device__ __forceinline__ bool band(const float *tsdf, const float *weight, long long i) {
    float t = tsdf[i];
    return weight[i] >= 1.0f && isfinite(t) && fabsf(t) <= 0.5f;
}

// One extended slab [e0, e1) of x planes; core planes [c0, c1) relative to e0. Keep = band voxel or a 6-neighbour of
// one (neighbours inside the extended slab and the volume).
__global__ void select_keep(const float *tsdf, const float *weight, int planes, int dim_y, int dim_z, int c0, int c1,
                            unsigned long long *kept, long long *out_index, float *out_tsdf, float *out_weight) {
    long long plane = (long long)dim_y * dim_z;
    long long local = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long count = (long long)(c1 - c0) * plane;
    if (local >= count)
        return;
    long long i = (long long)c0 * plane + local;
    int x = (int)(i / plane);
    int y = (int)((i - (long long)x * plane) / dim_z);
    int z = (int)(i - (long long)x * plane - (long long)y * dim_z);
    float w = weight[i];
    float t = tsdf[i];
    bool keep = band(tsdf, weight, i)
        || (x > 0 && band(tsdf, weight, i - plane)) || (x + 1 < planes && band(tsdf, weight, i + plane))
        || (y > 0 && band(tsdf, weight, i - dim_z)) || (y + 1 < dim_y && band(tsdf, weight, i + dim_z))
        || (z > 0 && band(tsdf, weight, i - 1)) || (z + 1 < dim_z && band(tsdf, weight, i + 1));
    if (!keep)
        return;
    unsigned long long k = atomicAdd(kept, 1ULL);
    out_index[k] = local;
    out_tsdf[k] = t;
    out_weight[k] = w;
}
"""


def integrate(views, voxel_size, low, high, slab_voxels=1 << 28):
    """(ijk, tsdf, weight) of the kept voxels in C order and the volume shape, for the box [low, high]. Truncation: 4
    voxels."""
    context = cuda.Device(torch.cuda.current_device()).retain_primary_context()  # the one PyTorch uses
    context.push()
    try:
        return _integrate(views, voxel_size, low, high, slab_voxels)
    finally:
        context.pop()


def _integrate(views, voxel_size, low, high, slab_voxels):
    fuse = SourceModule(INTEGRATE).get_function("integrate")
    select = SourceModule(SELECT).get_function("select_keep")
    shape = np.ceil((high - low) / voxel_size).astype(int)
    dim_x, dim_y, dim_z = (int(v) for v in shape)
    frames = [(gpuarray.to_gpu(v.depth.ravel()), v.depth.shape, gpuarray.to_gpu(v.K.ravel()), gpuarray.to_gpu(v.c2w.ravel()))
              for v in views]
    plane = dim_y * dim_z
    step = max(1, slab_voxels // plane)
    out_index = gpuarray.empty(step * plane, np.int64)
    out_tsdf, out_weight = (gpuarray.empty(step * plane, np.float32) for _ in range(2))
    tsdf, weight = (gpuarray.empty((step + 2) * plane, np.float32) for _ in range(2))
    ijk, values, weights = [], [], []
    for x0 in range(0, dim_x, step):
        x1 = min(x0 + step, dim_x)
        e0, e1 = max(x0 - 1, 0), min(x1 + 1, dim_x)  # one halo plane on each side for the neighbour test
        count = (e1 - e0) * plane
        tsdf.fill(np.float32(1))
        weight.fill(np.float32(0))
        for depth, (h, w), K, c2w in frames:
            fuse(tsdf, weight, np.int64(e0 * plane), np.int64(count), np.int32(dim_y), np.int32(dim_z),
                 low[0], low[1], low[2], K, c2w, np.float32(voxel_size), np.int32(h), np.int32(w),
                 np.float32(4 * voxel_size), np.float32(1.), depth, block=(1024, 1, 1), grid=((count + 1023) // 1024, 1))
        kept = gpuarray.zeros(1, np.uint64)
        select(tsdf, weight, np.int32(e1 - e0), np.int32(dim_y), np.int32(dim_z), np.int32(x0 - e0), np.int32(x1 - e0),
               kept, out_index, out_tsdf, out_weight, block=(1024, 1, 1), grid=(((x1 - x0) * plane + 1023) // 1024, 1))
        n = int(kept.get()[0])
        index = out_index[:n].get()
        order = np.argsort(index)
        i, rest = np.divmod(index[order], plane)
        ijk.append(np.column_stack((i + x0, *np.divmod(rest, dim_z))).astype(np.int32))
        values.append(out_tsdf[:n].get()[order])
        weights.append(out_weight[:n].get()[order])
    return np.concatenate(ijk), np.concatenate(values), np.concatenate(weights), shape
