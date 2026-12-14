"""SAM masks of all views -> groups of masks that show the same object (no tracking).

Every mask is the set of surface voxels it covers, so masks of any two views can be compared on the same anchors. The
masks of one SAM level are the nodes of a signed graph, partitioned by the Mutex Watershed (Wolf et al.):
- attraction between masks of different views that share surface voxels;
- repulsion between masks of the same view. At L3 it is weakened by the fraction of other views in which a single mask
  covers both (SAM sometimes splits a whole object in one view). L2 keeps the full repulsion: there the parts matter.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from segmentation import paths
from segmentation.surface import H, unproject

LEVELS = (2, 3)
REPULSION = .8
COLOUR_SCALE = 15.  # CIELAB distance
CONSENSUS_LEVELS = (3,)


@dataclass
class Masks:
    """The SAM masks of one level over all views (columns), and their voxels (rows)."""
    observations: sparse.csr_matrix  # weight = share of the voxel's pixels in the mask, >= .6
    core: sparse.csr_matrix  # 1 where that share is >= .8 and a pixel lies inside the mask, away from its border
    view: np.ndarray
    sam_id: np.ndarray
    colour: np.ndarray  # mean CIELAB


def boundaries(sam):
    """Pixels next to another mask."""
    edge = np.zeros(sam.shape, bool)
    d = (sam[1:] != sam[:-1]) & (sam[1:] >= 0) & (sam[:-1] >= 0)
    edge[1:] |= d
    edge[:-1] |= d
    d = (sam[:, 1:] != sam[:, :-1]) & (sam[:, 1:] >= 0) & (sam[:, :-1] >= 0)
    edge[:, 1:] |= d
    edge[:, :-1] |= d
    return edge


def row_max(m):
    """Per row of a sparse matrix: column of the largest entry (lowest column on ties, 0 for empty rows) and value."""
    m = m.tocsr()
    m.sum_duplicates()
    count = np.diff(m.indptr)
    rows = np.repeat(np.arange(m.shape[0]), count)
    order = np.lexsort((m.indices, -m.data, rows))
    full = count > 0
    first = order[m.indptr[:-1][full]]
    index, value = np.zeros(m.shape[0], np.int64), np.zeros(m.shape[0], m.dtype)
    index[full], value[full] = m.indices[first], m.data[first]
    return index, value


def mean_colours(image, sam, ids):
    image = cv2.resize(cv2.imread(str(image)), sam.shape[::-1], interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    known = sam.ravel() >= 0
    flat = sam.ravel()[known]
    count = np.bincount(flat).clip(min=1)
    return np.column_stack([np.bincount(flat, lab[known, c]) / count for c in range(3)])[ids]


def collect(scene, voxels, views, images):
    """Masks per level. A pixel votes for the closest voxel of its rendered depth point (within H), weighted by the
    distance; a voxel belongs to at most one mask per view."""
    tree = cKDTree(voxels.xyz)
    parts = {level: [] for level in LEVELS}
    for v, (view, image) in enumerate(zip(views, images)):
        valid = np.flatnonzero(view.depth.ravel() > 0)
        distance, node = tree.query(unproject(view)[valid], distance_upper_bound=2 * H, workers=16)
        near = distance <= H
        valid, distance, node = valid[near], distance[near], node[near]
        for level in LEVELS:
            sam = paths.sam_map(scene, view.name, level, *view.depth.shape)
            in_mask = sam.ravel()[valid] >= 0
            pixel = valid[in_mask]
            if not len(pixel):
                continue
            nodes, row = np.unique(node[in_mask], return_inverse=True)
            ids, column = np.unique(sam.ravel()[pixel], return_inverse=True)
            counts = sparse.csr_matrix((np.exp(-.5 * (distance[in_mask] / H) ** 2), (row, column)), shape=(len(nodes), len(ids)))
            mask, top = row_max(counts)
            purity = top / np.asarray(counts.sum(axis=1)).ravel()
            interior = distance_transform_edt(~boundaries(sam)).ravel()[pixel] >= 2
            clean = np.bincount(row[interior & (column == mask[row])], minlength=len(nodes)) > 0
            keep = purity >= .6
            parts[level].append((nodes[keep], mask[keep], purity[keep].astype(np.float32),
                                 (clean & (purity >= .8))[keep], np.full(len(ids), v), ids,
                                 mean_colours(image, paths.sam_map(scene, view.name, level), ids)))
    result = {}
    for level, views_parts in parts.items():
        offset = np.cumsum([0] + [len(p[5]) for p in views_parts])
        row = np.concatenate([p[0] for p in views_parts])
        column = np.concatenate([p[1] + o for p, o in zip(views_parts, offset)])
        purity, core, view, sam_id, colour = (np.concatenate([p[i] for p in views_parts]) for i in range(2, 7))
        shape = (len(voxels.xyz), offset[-1])
        result[level] = Masks(sparse.csr_matrix((purity, (row, column)), shape=shape),
                              sparse.csr_matrix((np.ones(core.sum(), np.float32), (row[core], column[core])), shape=shape),
                              view, sam_id, colour.astype(np.float32))
    return result


def attraction(masks, seen, area):
    """Edges (u, v, weight) between masks of different views. With S = shared voxels: agreement = S / the larger of the
    two parts visible in the other's view, overlap = S / the smaller mask; weight = agreement * sqrt(overlap), lowered
    for few shared voxels and for different mean colours."""
    pairs = sparse.triu(masks.core.T @ masks.core, k=1).tocoo()
    u, v, shared = pairs.row, pairs.col, pairs.data
    keep = (masks.view[u] != masks.view[v]) & (shared >= 5)
    u, v, shared = u[keep], v[keep], shared[keep]
    agreement = shared / np.maximum(seen[u, masks.view[v]], seen[v, masks.view[u]]).clip(min=1)
    overlap = shared / np.minimum(area[u], area[v]).clip(min=1)
    colour = np.exp(-(np.linalg.norm(masks.colour[u] - masks.colour[v], axis=1) / COLOUR_SCALE) ** 2)
    weight = agreement * np.sqrt(overlap) * shared / (shared + 8) * colour
    return u, v, weight, agreement, overlap


def same_view_pairs(view):
    rows, columns = [], []
    for v in np.unique(view):
        m = np.flatnonzero(view == v)
        i, j = np.triu_indices(len(m), 1)
        rows.append(m[i])
        columns.append(m[j])
    return np.concatenate(rows), np.concatenate(columns)


def view_consensus(u, v, overlap, su, sv, seen, area, cover=.5):
    """For the same-view pairs (su, sv): among the other views that see >= cover of both masks, the fraction with a
    single mask containing >= cover of both (0 if no view sees both)."""
    n = len(area)
    large, small = np.where(area[u] >= area[v], (u, v), (v, u))
    inside = overlap >= cover
    contain = sparse.csr_matrix((np.ones(inside.sum(), np.float32), (small[inside], large[inside])), shape=(n, n))
    one = np.asarray(contain[su].multiply(contain[sv]).sum(axis=1)).ravel()
    covered = seen / np.maximum(area, 1)[:, None] >= cover
    both = (covered[su] & covered[sv]).sum(axis=1)
    return np.minimum(one, both) / np.maximum(both, 1)


def mutex_watershed(n, u, v, weight, attractive):
    """Edges in order of decreasing weight: a repulsive edge forbids merging its two clusters, an attractive one merges
    them unless that is forbidden. Returns one root per node."""
    parent = np.arange(n)
    mutex = [set() for _ in range(n)]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e in np.argsort(-weight, kind='stable'):
        x, y = find(int(u[e])), find(int(v[e]))
        if x == y:
            continue
        if not attractive[e]:
            mutex[x].add(y)
            mutex[y].add(x)
            continue
        if y in mutex[x]:
            continue
        if len(mutex[x]) < len(mutex[y]):
            x, y = y, x
        parent[y] = x
        for z in mutex[y]:
            mutex[z].discard(y)
            mutex[z].add(x)
        mutex[x] |= mutex[y]
        mutex[y] = set()
    return np.array([find(i) for i in range(n)])


def group(masks, level, view_count):
    """Group (its root mask) per mask."""
    n = len(masks.view)
    area = np.asarray(masks.core.sum(axis=0)).ravel()
    to_view = sparse.csr_matrix((np.ones(n, np.float32), (np.arange(n), masks.view)), shape=(n, view_count))
    seen = (masks.core.T @ (masks.core @ to_view)).toarray()  # voxels of a mask that are in some mask of a view
    u, v, weight, agreement, overlap = attraction(masks, seen, area)
    su, sv = same_view_pairs(masks.view)
    repulsion = np.full(len(su), REPULSION)
    if level in CONSENSUS_LEVELS:
        repulsion = REPULSION * (1 - view_consensus(u, v, overlap, su, sv, seen, area))
    keep = (agreement >= .3) & (overlap >= .1)
    return mutex_watershed(n, np.r_[u[keep], su], np.r_[v[keep], sv], np.r_[weight[keep], repulsion],
                           np.r_[np.ones(keep.sum(), bool), np.zeros(len(su), bool)])
