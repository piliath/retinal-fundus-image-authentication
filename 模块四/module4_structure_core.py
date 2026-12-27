"""Vessel-probability, skeleton and branch-graph utilities for Module 4.

All image processing is done at a fixed square resolution so that FIRE and
VISTEL are directly comparable.  Coordinates returned by the graph functions
are (y, x) pixel coordinates in that square.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.filters import frangi, sato, threshold_otsu
from skimage.measure import label
from skimage.morphology import (
    closing,
    dilation,
    disk,
    remove_small_objects,
    skeletonize,
)
from skimage.transform import resize

# Radius of the strict circular field of view used by the cleaned dataset.
FIRE_FOV_RADIUS = 0.462
VISTEL_FOV_RADIUS = 0.470


@dataclass
class SkeletonGraph:
    node_id: np.ndarray
    nodes: dict[int, tuple[float, float]]          # node id -> (y, x)
    node_pixels: dict[int, list[tuple[int, int]]]
    edges: list[tuple[int, int, list[tuple[int, int]], float]]
    adjacency: dict[int, set[int]]


def fov_mask(size: int, radius_ratio: float, margin: float = 6.0) -> np.ndarray:
    """Strict circular field of view, slightly eroded to avoid rim artefacts."""
    yy, xx = np.mgrid[0:size, 0:size]
    radius = radius_ratio * size - margin
    return ((xx - (size - 1) / 2.0) ** 2 + (yy - (size - 1) / 2.0) ** 2) <= radius**2


def _robust_normalise(values: np.ndarray, mask: np.ndarray,
                      low: float = 0.5, high: float = 99.5) -> np.ndarray:
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(values[mask], [low, high])
    return np.clip((values - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)


def fire_probability(
    path: Path,
    size: int = 512,
    mode: str = "combo",
    fov_radius: float = FIRE_FOV_RADIUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Green-channel vessel probability for FIRE.

    The cleaned FIRE images are already circular.  The exterior is filled with
    the retinal median before CLAHE / ridge filtering because otherwise the
    sharp field-of-view edge itself is detected as a bright ridge.

    ``fov_radius`` is exposed so the same extractor can be applied to VISTEL
    RGB as a control experiment (the VISTEL circle is slightly wider).
    """
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    green = rgb[..., 1]
    green = resize(green, (size, size), order=1, preserve_range=True, anti_aliasing=True)
    fov = fov_mask(size, fov_radius, margin=8.0)

    filled = green.copy()
    filled[~fov] = float(np.median(green[fov]))
    enhanced = equalize_adapthist(filled, clip_limit=0.01)

    frangi_response = frangi(
        enhanced, sigmas=range(1, 7), black_ridges=True
    )
    frangi_response = _robust_normalise(frangi_response, fov)

    if mode == "frangi":
        probability = frangi_response
    elif mode == "sato":
        sato_response = sato(enhanced, sigmas=range(1, 7), black_ridges=True)
        probability = _robust_normalise(sato_response, fov)
    else:
        sato_response = sato(enhanced, sigmas=range(1, 7), black_ridges=True)
        sato_response = _robust_normalise(sato_response, fov)
        # Sato/Meijering capture thin vessels that Frangi suppresses; the blend
        # keeps strong Frangi tubes dominant while recovering fine branches.
        probability = _robust_normalise(frangi_response + 0.5 * sato_response, fov)
    probability[~fov] = 0.0
    return probability.astype(np.float32), fov


def vistel_probability(path: Path, size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Load the provided VISTEL vessel probability map and resize it."""
    with Image.open(path) as source:
        probability = np.asarray(source.convert("L"), dtype=np.float32) / 255.0
    probability = resize(
        probability, (size, size), order=1, preserve_range=True, anti_aliasing=True
    )
    fov = fov_mask(size, VISTEL_FOV_RADIUS, margin=4.0)
    probability[~fov] = 0.0
    return probability.astype(np.float32), fov


def skeleton_from_probability(
    probability: np.ndarray,
    fov: np.ndarray,
    threshold_factor: float = 0.8,
    min_object_size: int = 60,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Threshold a vessel map, remove tiny islands and skeletonise it.

    Otsu is computed on pixels inside the field of view only.  The threshold is
    then multiplied by ``threshold_factor``.  For the clean VISTEL maps the
    factor is ~1.0; for FIRE the factor is below 1.0 to recover thin branches.
    """
    otsu = float(threshold_otsu(probability[fov]))
    threshold = max(float(threshold_factor) * otsu, 1e-4)
    binary = (probability >= threshold) & fov
    binary = closing(binary, disk(1))
    binary = remove_small_objects(binary, max_size=max(min_object_size - 1, 0))
    skeleton = skeletonize(binary)
    return skeleton, binary, threshold


def neighbour_degree(skeleton: np.ndarray) -> np.ndarray:
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    return ndi.convolve(skeleton.astype(np.uint8), kernel, mode="constant") * skeleton


def build_graph(skeleton: np.ndarray) -> SkeletonGraph:
    """Build a junction/endpoint graph from a one-pixel-wide skeleton.

    Adjacent branch pixels are merged into one junction node using a one-pixel
    dilation.  This turns a noisy ``3x3`` junction blob into a single point and
    avoids counting several keypoints on the same anatomical bifurcation.
    """
    skeleton = skeleton.astype(bool)
    degrees = neighbour_degree(skeleton)
    junction_mask = (degrees >= 3) & skeleton

    clusters = label(dilation(junction_mask, disk(1)), connectivity=2)
    node_id = np.zeros(skeleton.shape, dtype=np.int32)
    node_pixels: dict[int, list[tuple[int, int]]] = {}

    for cluster_id in np.unique(clusters[junction_mask]):
        if cluster_id == 0:
            continue
        ys, xs = np.nonzero(junction_mask & (clusters == cluster_id))
        new_id = len(node_pixels) + 1
        node_id[ys, xs] = new_id
        node_pixels[new_id] = list(zip(ys.tolist(), xs.tolist()))

    endpoints = (degrees == 1) & skeleton
    for y, x in np.argwhere(endpoints):
        new_id = len(node_pixels) + 1
        node_id[y, x] = new_id
        node_pixels[new_id] = [(int(y), int(x))]

    nodes = {
        node: (
            float(np.mean([p[0] for p in pixels])),
            float(np.mean([p[1] for p in pixels])),
        )
        for node, pixels in node_pixels.items()
    }
    edges: list[tuple[int, int, list[tuple[int, int]], float]] = []
    direct_seen: set[tuple[int, int, int, int]] = set()
    interior_seen = np.zeros(skeleton.shape, dtype=bool)
    height, width = skeleton.shape
    neighbours = [
        (dy, dx)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dy, dx) != (0, 0)
    ]

    for u, pixels in node_pixels.items():
        for y, x in pixels:
            for dy, dx in neighbours:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < height and 0 <= nx < width):
                    continue
                if not skeleton[ny, nx]:
                    continue
                v = int(node_id[ny, nx])
                if v == u:
                    continue
                if v > 0:
                    key = (min(u, v), max(u, v), ny, nx)
                    if key not in direct_seen:
                        direct_seen.add(key)
                        edges.append((u, v, [(y, x), (ny, nx)], 1.0))
                    continue
                if interior_seen[ny, nx]:
                    continue

                path = [(y, x), (ny, nx)]
                previous = (y, x)
                current = (ny, nx)
                reached = 0
                ok = False
                for _ in range(20000):
                    candidates: list[tuple[int, int]] = []
                    hit = 0
                    for ddy, ddx in neighbours:
                        cy, cx = current[0] + ddy, current[1] + ddx
                        if not (0 <= cy < height and 0 <= cx < width):
                            continue
                        if not skeleton[cy, cx]:
                            continue
                        if (cy, cx) == previous:
                            continue
                        if node_id[cy, cx] > 0:
                            hit = int(node_id[cy, cx])
                            candidates = [(cy, cx)]
                            break
                        candidates.append((cy, cx))
                    if hit:
                        path.append(candidates[0])
                        reached = hit
                        ok = True
                        break
                    if len(candidates) != 1:
                        break
                    previous, current = current, candidates[0]
                    path.append(current)
                if not ok or reached == u:
                    continue
                interior_seen[ny, nx] = True
                for point in path[1:-1]:
                    interior_seen[point] = True
                length = float(sum(
                    np.hypot(b[0] - a[0], b[1] - a[1])
                    for a, b in zip(path[:-1], path[1:])
                ))
                edges.append((u, reached, path, length))

    adjacency: dict[int, set[int]] = defaultdict(set)
    for u, v, _path, _length in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return SkeletonGraph(node_id, nodes, node_pixels, edges, adjacency)


def prune_spurs(skeleton: np.ndarray, minimum_length: float = 12.0,
                max_iterations: int = 12) -> np.ndarray:
    """Iteratively delete leaf branches shorter than ``minimum_length``.

    A branch is only pruned when one end is a terminal endpoint (degree one)
    and the other end is a junction (degree >= 3).  Real segments joining two
    junctions are kept even if they are short.  The graph is rebuilt after
    every pass because pruning a spur can lower a junction's degree.
    """
    current = skeleton.astype(bool).copy()
    for _ in range(max_iterations):
        graph = build_graph(current)
        degrees = {node: len(neighbours) for node, neighbours in graph.adjacency.items()}
        remove: set[tuple[int, int]] = set()
        for u, v, path, length in graph.edges:
            if length >= minimum_length:
                continue
            if degrees.get(u, 0) == 1 and degrees.get(v, 0) >= 3:
                remove.update(path[:-1])
            elif degrees.get(v, 0) == 1 and degrees.get(u, 0) >= 3:
                remove.update(list(reversed(path))[:-1])
        if not remove:
            break
        for y, x in remove:
            current[y, x] = False
    return current
