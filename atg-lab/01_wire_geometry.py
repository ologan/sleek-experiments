#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lesson 1: Spatial wire-cost geometry, convex-hull half-perimeter, and local linear restrictions.

Run (CPU only, NumPy):
    python3 01_wire_geometry.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atg_lab.geometry import (
    half_perimeter,
    mean_width_mc,
    mst_length,
    steiner_tree_3sites,
    wire_cost_lower_bound,
)
from atg_lab.tensors import (
    flattening_ranks,
    koszul_flattening_bound,
    local_restriction,
    matmul_tensor,
    unit_tensor,
    w_tensor,
)


def main() -> None:
    print("=" * 72)
    print("Lesson 1: Wire Geometry, Half-Perimeter, and 3-Way Tensor Obstructions")
    print("=" * 72)

    # 1. Compare routing models on canonical 2D site placements (1 shared bit, rank = 2)
    configs = {
        "2 sites (unit segment)": np.array([[0.0, 0.0], [1.0, 0.0]]),
        "3 sites (unit equilateral triangle)": np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) * 0.5]]),
        "3 sites (collinear 0, 0.5, 1)": np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]),
        "3 sites (right isosceles legs=1)": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "4 sites (unit square)": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    }

    print("\n1. Geometric price of sharing 1 bit (rank r=2) across 2D sites:")
    print(f"   {'Configuration':<38} {'MST':>8} {'Steiner':>9} {'HalfPerim':>10} {'CauchyMC':>10}")
    print("   " + "-" * 78)
    for name, pts in configs.items():
        mst = mst_length(pts)
        hp = half_perimeter(pts)
        mc = mean_width_mc(pts, n_dirs=4096)
        if len(pts) == 3:
            _, st = steiner_tree_3sites(pts[0], pts[1], pts[2])
            st_s = f"{st:9.5f}"
        else:
            st_s = "      n/a"
        print(f"   {name:<38} {mst:8.5f} {st_s} {hp:10.5f} {mc:10.5f}")

    print("\n   Notice on the unit equilateral triangle:")
    print("     - Spanning tree (pairwise wires): 2.00000")
    print("     - Fermat-Torricelli Steiner tree: 1.73205 (sqrt(3))")
    print("     - ATG half-perimeter lower bound: 1.50000 (3/2)  <-- algebraic cancellation floor")

    # 2. Local linear restrictions cannot inflate flattening ranks or wire lower bounds
    print("\n2. Monotonicity under local linear restrictions T -> (A otimes B otimes C) T:")
    t_u = unit_tensor(4)
    rng = np.random.default_rng(42)
    tri = configs["3 sites (unit equilateral triangle)"]
    orig_ranks = flattening_ranks(t_u)
    print(f"   Unit tensor <4>: flattening ranks = {orig_ranks}, wire floor = {wire_cost_lower_bound(tri, 4):.3f} bits")
    for label, bottleneck in [("full-rank random local maps (4->4)", 4), ("compressed leg 0 (4->2)", 2), ("rank-1 leg (4->1)", 1)]:
        a = rng.standard_normal((bottleneck, 4))
        b = rng.standard_normal((4, 4))
        c = rng.standard_normal((4, 4))
        t_res = local_restriction(t_u, a, b, c)
        r_res = flattening_ranks(t_res)
        assert all(x <= y for x, y in zip(r_res, orig_ranks)), "Restriction violated monotonicity!"
        print(f"   {label:<38} -> flattening ranks = {r_res}")

    # 3. Why 2-way matrix flattenings miss 3-way obstructions
    print("\n3. Classic tensors: 2-way flattening rank vs. Strassen/Koszul 3-way lower bound:")
    examples = [
        ("Unit tensor <4>", unit_tensor(4), 4),
        ("W-tensor (2x2x2, border rank 2)", w_tensor(), 3),
        ("2x2 MatMul <2,2,2> (Strassen)", matmul_tensor(2, 2, 2), 7),
    ]
    for name, ten, exact_r in examples:
        kb = koszul_flattening_bound(ten)
        print(
            f"   {name:<34} flat={kb['flattening_ranks']}  "
            f"3-way bound >= {kb['lower_bound']} ({kb['method']})  [known exact rank = {exact_r}]"
        )
    print("\n   Takeaway: <2,2,2> has 2-way flattening ranks (4,4,4), yet Strassen/Koszul")
    print("   immediately detects a 3-way obstruction strictly above 4 (true rank is 7).")


if __name__ == "__main__":
    main()
