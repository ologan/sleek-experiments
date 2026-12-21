# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""2D site geometry: convex hull, half-perimeter / mean width, MST, and Fermat-Torricelli Steiner tree."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _as_pts(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 1:
        raise ValueError(f"Expected shape (k, 2) with k >= 1, got {pts.shape}")
    return pts


def convex_hull_2d(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return vertices of the 2D convex hull in counter-clockwise order (Andrew's monotone chain)."""
    pts = _as_pts(points)
    # Deduplicate while sorting lexicographically by (x, y)
    uniq = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(uniq) <= 2:
        return np.array(uniq, dtype=np.float64)

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return np.array(hull, dtype=np.float64)


def perimeter(hull: np.ndarray) -> float:
    """Perimeter of a closed 2D polygon (for 2 points, returns 2 * distance — boundary of degenerate segment)."""
    n = len(hull)
    if n <= 1:
        return 0.0
    if n == 2:
        return 2.0 * float(np.linalg.norm(hull[1] - hull[0]))
    total = 0.0
    for i in range(n):
        total += float(np.linalg.norm(hull[(i + 1) % n] - hull[i]))
    return total


def half_perimeter(points: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Half the perimeter of conv(points) in R^2 — equals (pi / 2) * mean_width by Cauchy's formula.

    Examples:
      - 2 sites at distance L: half_perimeter = L
      - 3 sites on unit equilateral triangle: half_perimeter = 3 / 2 = 1.5
      - 4 sites on unit square: half_perimeter = 2.0
    """
    return 0.5 * perimeter(convex_hull_2d(points))


def mean_width_mc(points: Sequence[Sequence[float]] | np.ndarray, *, n_dirs: int = 4096) -> float:
    """Numerical check of Cauchy's formula: (1/2) * integral_0^pi width(theta) dtheta == half_perimeter."""
    pts = _as_pts(points)
    thetas = np.linspace(0.0, math.pi, n_dirs, endpoint=False)
    dirs = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)  # (n_dirs, 2)
    projs = dirs @ pts.T  # (n_dirs, k)
    widths = projs.max(axis=1) - projs.min(axis=1)
    # Cauchy's identity: Perim(K) = integral_0^pi width(theta) dtheta
    perim_est = float(np.mean(widths) * math.pi)
    return 0.5 * perim_est


def wire_cost_lower_bound(points: Sequence[Sequence[float]] | np.ndarray, rank: int) -> float:
    """Asymptotic geometric wire lower bound: half_perimeter(conv(P)) * log2(rank)."""
    if rank <= 1:
        return 0.0
    return half_perimeter(points) * math.log2(float(rank))


def mst_length(points: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Exact Minimum Spanning Tree total Euclidean length (Prim's algorithm)."""
    pts = _as_pts(points)
    n = len(pts)
    if n <= 1:
        return 0.0
    in_tree = [False] * n
    min_dist = [float("inf")] * n
    min_dist[0] = 0.0
    total = 0.0
    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: min_dist[i])
        in_tree[u] = True
        total += min_dist[u]
        for v in range(n):
            if not in_tree[v]:
                d = float(np.linalg.norm(pts[u] - pts[v]))
                min_dist[v] = min(min_dist[v], d)
    return total


def steiner_tree_3sites(
    p0: Sequence[float] | np.ndarray,
    p1: Sequence[float] | np.ndarray,
    p2: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact Fermat-Torricelli Steiner point and minimum Steiner tree length for 3 points in R^2.

    If any interior angle is >= 120 degrees, the Steiner point coincides with that vertex;
    otherwise the three edges meet at the unique interior Fermat point at 120-degree angles.
    """
    pts = [np.asarray(p, dtype=np.float64) for p in (p0, p1, p2)]
    # Check degenerate / obtuse >= 120 deg vertices
    for i in range(3):
        a = pts[(i + 1) % 3] - pts[i]
        b = pts[(i + 2) % 3] - pts[i]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            # Degenerate: two points coincide
            return pts[i].copy(), float(na + nb)
        cos_ang = float(np.dot(a, b) / (na * nb))
        if cos_ang <= -0.5 + 1e-12:  # angle >= 120 deg
            return pts[i].copy(), float(na + nb)

    # Ensure counter-clockwise orientation for outer equilateral construction
    cross = float((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]))
    a_pt, b_pt, c_pt = (pts[0], pts[1], pts[2]) if cross > 0 else (pts[0], pts[2], pts[1])

    def _outer_equilateral(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # Rotate (v - u) by -60 degrees (clockwise, outward for CCW triangle)
        d = v - u
        c60, s60 = 0.5, math.sqrt(3.0) * 0.5
        return u + np.array([c60 * d[0] + s60 * d[1], -s60 * d[0] + c60 * d[1]], dtype=np.float64)

    q_c = _outer_equilateral(a_pt, b_pt)  # opposite c_pt
    q_a = _outer_equilateral(b_pt, c_pt)  # opposite a_pt

    # Intersect line (c_pt -> q_c) with line (a_pt -> q_a)
    d1 = q_c - c_pt
    d2 = q_a - a_pt
    mat = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    t = float(np.linalg.solve(mat, a_pt - c_pt)[0])
    fermat = c_pt + t * d1
    length = float(sum(np.linalg.norm(fermat - p) for p in pts))
    return fermat, length
