# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Blackwell 6-Way Spectral & Riemannian Optimizer Shootout (zero PyTorch)."""
from __future__ import annotations

from optimizers import (
    ALL_OPTIMIZER_CLASSES,
    GramNSMuon,
    IMuon,
    Mano,
    MuonNS,
    PolarExpressMuon,
    Skewon,
    make_optimizer,
)
from oracle import (
    POLAR_EXPRESS_PAPER_COEFFS,
    VANILLA_MUON_COEFFS,
    exact_polar_svd_f64,
    gram_newton_schulz_polar,
    newton_schulz_polar,
    polar_express_schedule,
    run_spectral_shootout,
)
from ptx_spectral import (
    BLACKWELL_TARGETS,
    compile_all_spectral_kernels,
    upper_tri_tile_count,
)

__all__ = [
    "ALL_OPTIMIZER_CLASSES",
    "BLACKWELL_TARGETS",
    "POLAR_EXPRESS_PAPER_COEFFS",
    "VANILLA_MUON_COEFFS",
    "GramNSMuon",
    "IMuon",
    "Mano",
    "MuonNS",
    "PolarExpressMuon",
    "Skewon",
    "compile_all_spectral_kernels",
    "exact_polar_svd_f64",
    "gram_newton_schulz_polar",
    "make_optimizer",
    "newton_schulz_polar",
    "polar_express_schedule",
    "run_spectral_shootout",
    "upper_tri_tile_count",
]
