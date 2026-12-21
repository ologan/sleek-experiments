# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek_equivariance``: Clean-room Blackwell ``cuEquivariance`` operations built on public ``sleek`` APIs (zero PyTorch).

Provides:
  - ``triangle_multiplicative_update`` (outgoing & incoming, fwd + analytic bwd)
  - ``attention_pair_bias`` (AlphaFold3 / Boltz-1 zero-copy 5-D ``M``-replica broadcast, fwd + analytic bwd)
  - ``spherical_harmonics`` (fused register-only real $Y_\\ell^m$, ``l_max in 0..4``, fwd + analytic bwd)
  - ``SegmentedTensorProduct`` / ``ChannelWiseTensorProduct`` + ``o3_clebsch_gordan`` (sparse CG compiler)
"""
from ._apb import attention_pair_bias, attention_pair_bias_backward
from ._sh import spherical_harmonics, spherical_harmonics_backward
from ._stp import ChannelWiseTensorProduct, SegmentedTensorProduct, o3_clebsch_gordan
from ._trimul import triangle_multiplicative_update, triangle_multiplicative_update_backward

__all__ = [
    "ChannelWiseTensorProduct",
    "SegmentedTensorProduct",
    "attention_pair_bias",
    "attention_pair_bias_backward",
    "o3_clebsch_gordan",
    "spherical_harmonics",
    "spherical_harmonics_backward",
    "triangle_multiplicative_update",
    "triangle_multiplicative_update_backward",
]
