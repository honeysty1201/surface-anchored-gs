"""Surface voxels from the Gaussians: rendered depth -> TSDF -> voxels with |tsdf| <= .5, their normals and neighbours.

Lengths are in the normalised scene scale (world / config 'scale'), in which the voxel size H is fixed.
"""
from dataclasses import dataclass
import itertools

import numpy as np
from numba import njit, prange
import torch
import torch.nn.functional as F

from gaussian_renderer import render
from segmentation.tsdf import integrate

H = .03
MAX_DEPTH = 50


@dataclass
class View:
    name: str
    depth: np.ndarray  # (height, width), 0 = no reliable depth
    K: np.ndarray
    c2w: np.ndarray


@torch.no_grad()
def depth_views(gaussians, cameras, pipe, scale):
    """Rendered plane depth per camera. Dropped: pixels with coverage < .5, beyond MAX_DEPTH or seen at > 80 degrees."""
    views = []
    black = torch.zeros(3, device='cuda')
    white = torch.ones((len(gaussians.get_xyz), 3), device='cuda')
    for camera in cameras:
        coverage = render(camera, gaussians, pipe, black, override_color=white, return_plane=False)['render'][0]
        result = render(camera, gaussians, pipe, black)
        depth = result['plane_depth'].squeeze().clone()
        normals = F.normalize(result['depth_normal'].permute(1, 2, 0), dim=-1)
        cosine = (F.normalize(camera.get_rays(), dim=-1) * normals).sum(-1).abs()
        good = (torch.isfinite(depth) & (depth > 0) & (depth <= MAX_DEPTH * scale) & (coverage >= .5)
                & torch.isfinite(cosine) & (cosine >= np.cos(np.deg2rad(80))))
        depth[~good] = 0
        K = np.array([[camera.Fx, 0, camera.Cx], [0, camera.Fy, camera.Cy], [0, 0, 1]], np.float32)
        c2w = np.linalg.inv(camera.world_view_transform.T.cpu().numpy())
        c2w[:3, 3] /= scale
        views.append(View(camera.image_name, depth.cpu().numpy() / scale, K, c2w))
    return views


def unproject(view):
    """World position of every pixel (row-major)."""
    y, x = np.indices(view.depth.shape)
    camera = np.column_stack((x.ravel(), y.ravel(), np.ones(view.depth.size))) @ np.linalg.inv(view.K.astype(float)).T
    camera *= view.depth.ravel()[:, None]
    return camera @ view.c2w[:3, :3].T + view.c2w[:3, 3]


def find(keys, shape, ijk):
    """Index into the sorted linear voxel keys per ijk, -1 for voxels that are not in the set."""
    inside = ((ijk >= 0) & (ijk < shape)).all(axis=-1)
    index = np.full(len(ijk), -1, np.int64)
    k = np.ravel_multi_index(tuple(ijk[inside].T), shape)
    position = np.searchsorted(keys, k).clip(max=len(keys) - 1)
    index[inside] = np.where(keys[position] == k, position, -1)
    return index


class Voxels:
    """The surface voxels (C order) and their 26-neighbour graph."""

    def __init__(self, views):
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for view in views:
            points = unproject(view)[view.depth.ravel() > 0]
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
        low, high = (low - 6 * H).astype(np.float32), (high + 6 * H).astype(np.float32)
        stored, tsdf, weight, shape = integrate(views, H, low, high)
        self.shape, self.origin = tuple(int(s) for s in shape), low.astype(np.float64)
        observed = weight >= 1
        selected = observed & (np.abs(tsdf) <= .5)
        self.ijk = stored[selected]
        self.keys = np.ravel_multi_index(tuple(self.ijk.T), self.shape)
        self.xyz = self.origin + self.ijk.astype(np.float64) * H
        self.tsdf = tsdf[selected]
        stored_keys = np.ravel_multi_index(tuple(stored.T), self.shape)
        # Normal: TSDF gradient by central differences; valid where both sides or one side of every axis is observed.
        gradient = np.zeros((len(self.ijk), 3))
        valid = np.ones(len(self.ijk), bool)
        for axis in range(3):
            side = []
            for step in (-1, 1):
                q = self.ijk.copy()
                q[:, axis] += step
                index = find(stored_keys, self.shape, q)
                known = (index >= 0) & observed[index]
                side.append((np.where(known, tsdf[index], self.tsdf), known))
            (minus, has_minus), (plus, has_plus) = side
            gradient[:, axis] = (plus - minus) / (H * np.maximum(has_minus.astype(int) + has_plus, 1))
            valid &= has_minus | has_plus
        length = np.linalg.norm(gradient, axis=1)
        self.normal_valid = valid & (length >= 1e-5)
        self.normals = (gradient / np.maximum(length, 1e-12)[:, None]).astype(np.float32)
        edges = []
        for offset in itertools.product((-1, 0, 1), repeat=3):
            if offset > (0, 0, 0):  # each neighbour pair once
                index = find(self.keys, self.shape, self.ijk + np.array(offset, np.int32))
                source = np.flatnonzero(index >= 0)
                edges.append(np.column_stack((source, index[source])).astype(np.int32))
        self.edges = np.concatenate(edges)
        self.edge_cost = edge_cost(self.edges, self.ijk, self.normals, self.normal_valid, self.tsdf)

    def index(self, points):
        """Voxel whose cell contains each point, -1 if none."""
        return find(self.keys, self.shape, np.floor((points - self.origin) / H + .5).astype(np.int64))

    def project(self, view):
        """(voxels visible in the view, their pixel x, y (float), confidence exp(-(dz / 1.5 H)^2 / 2)); visible =
        within 3 H of the rendered depth."""
        camera = (self.xyz - view.c2w[:3, 3].astype(float)) @ view.c2w[:3, :3].astype(float)
        z = camera[:, 2]
        uv = (camera @ view.K.astype(float).T)[:, :2] / np.maximum(z[:, None], 1e-12)
        height, width = view.depth.shape
        ids = np.flatnonzero((z > 0) & (uv[:, 0] >= -.5) & (uv[:, 0] < width - .5) & (uv[:, 1] >= -.5) & (uv[:, 1] < height - .5))
        x, y = np.floor(uv[ids] + .5).astype(int).T
        depth = view.depth[y, x]
        dz = z[ids] - depth
        keep = (depth > 0) & (np.abs(dz) <= 3 * H)
        return ids[keep], uv[ids[keep], 0], uv[ids[keep], 1], np.exp(-.5 * (dz[keep] / (1.5 * H)) ** 2)


@njit(parallel=True)
def edge_cost(edges, ijk, normals, normal_valid, tsdf):
    """Geometric discontinuity between neighbouring voxels: distance, normal change / step along the normal, TSDF."""
    cost = np.empty(len(edges), np.float32)
    for k in prange(len(edges)):
        u, v = edges[k]
        dx, dy, dz = ijk[v] - ijk[u]
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        normal_cost = 0.
        if normal_valid[u] and normal_valid[v]:
            Nu, Nv = normals[u], normals[v]
            step = (abs(Nu[0] * dx + Nu[1] * dy + Nu[2] * dz) + abs(Nv[0] * dx + Nv[1] * dy + Nv[2] * dz)) / (2 * length)
            dot = abs(Nu[0] * Nv[0] + Nu[1] * Nv[1] + Nu[2] * Nv[2])
            normal_cost = .5 * step + .3 * (1 - min(dot, 1.))
        cost[k] = .25 * (length - 1) + normal_cost + .20 * abs(tsdf[u] - tsdf[v])
    return cost
