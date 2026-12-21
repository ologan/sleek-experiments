# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Arithmetic Tensor Geometry (ATG) Holiday Learning Lab — CPU-first (NumPy) with optional Sleek GPU backend."""
from .arithmetic import (
    quantize_bf16_rtne,
    quantize_bf16_sr,
    quantize_mxfp4_e2m1_block,
    quantize_nf4_block,
    rank_mod_prime,
    smith_normal_form_diag,
    two_error_experiment,
)
from .geometry import (
    convex_hull_2d,
    half_perimeter,
    mean_width_mc,
    mst_length,
    perimeter,
    steiner_tree_3sites,
    wire_cost_lower_bound,
)
from .nn_probes import (
    attention_wire_budget,
    bilinear_glu_tensor,
    khatri_rao_mode_spectra,
    load_safetensors_swiglu_triples,
    swiglu_compression_sweep,
)
from .tensors import (
    cp_als,
    flattening_ranks,
    flattening_spectra,
    koszul_flattening_bound,
    local_restriction,
    matmul_tensor,
    mode_unfold,
    unit_tensor,
    w_tensor,
)

__all__ = [
    "attention_wire_budget",
    "bilinear_glu_tensor",
    "convex_hull_2d",
    "cp_als",
    "flattening_ranks",
    "flattening_spectra",
    "half_perimeter",
    "khatri_rao_mode_spectra",
    "koszul_flattening_bound",
    "load_safetensors_swiglu_triples",
    "local_restriction",
    "matmul_tensor",
    "mean_width_mc",
    "mode_unfold",
    "mst_length",
    "perimeter",
    "quantize_bf16_rtne",
    "quantize_bf16_sr",
    "quantize_mxfp4_e2m1_block",
    "quantize_nf4_block",
    "rank_mod_prime",
    "smith_normal_form_diag",
    "steiner_tree_3sites",
    "swiglu_compression_sweep",
    "two_error_experiment",
    "unit_tensor",
    "w_tensor",
    "wire_cost_lower_bound",
]
