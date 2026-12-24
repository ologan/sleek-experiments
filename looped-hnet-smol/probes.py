# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reusable Mechanistic Diagnostic Probes for H-Net & Looped H-Net Smol (Round 110).

100% PyTorch-free, zero private ``sleek._*`` imports (Python stdlib + ``numpy`` + public
``sleek.quant`` / ``sleek.algorithms`` only).

Provides three fast, deterministic probes:
  1. ``run_core_ablation_probe`` — Stage-0 representation-scale & counterfactual ablation probe
     measuring ``rms_h_enc``, ``rms_z_mod``, ``std_t_z_mod``, ``rms_res``, ``std_t_res``,
     ``res_to_core_std_ratio``, and exact ``full`` / ``mean_core`` / ``zero_core`` / ``zero_skip``
     BPB deltas (diagnosing coarse-core bypass vs genuine hierarchical utilization).
  2. ``compute_router_semantic_probe`` — Byte-boundary alignment & calibration probe measuring
     ``mean_p_eff``, ``boundary_rate_F``, ``p_minus_f_gap``, ``p_eff_std``, whitespace boundary
     alignment (``frac_boundaries_on_whitespace``, ``frac_boundaries_after_whitespace``), and
     a human-readable segmented ASCII snippet.
  3. ``compute_component_grad_norms`` — Exact float64 L2 gradient norms and squared-energy %
     shares across ``core``, ``s0_enc``, ``s0_dec``, ``s0_router``, ``s0_dechunk``, ``embed_lm``,
     and ``total`` (works seamlessly on both GPU ``sleek.Tensor`` grad dicts and NumPy dicts).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sleek.algorithms import gated_ema_scan_reference_f64, segment_broadcast_numpy
from sleek.quant import bf16_u16_to_f32

__all__ = [
    "PROBE_COMPONENT_KEYS",
    "compute_component_grad_norms",
    "compute_router_semantic_probe",
    "run_core_ablation_probe",
]

PROBE_COMPONENT_KEYS: tuple[str, ...] = (
    "core",
    "s0_enc",
    "s0_dec",
    "s0_router",
    "s0_dechunk",
    "embed_lm",
    "total",
)

_WHITESPACE_BYTES: frozenset[int] = frozenset({9, 10, 11, 12, 13, 32})


def _to_f64_numpy(val: Any) -> np.ndarray:
    """Convert a NumPy array or GPU ``sleek.Tensor`` (FP32/BF16) to contiguous host FP64 NumPy."""
    if isinstance(val, np.ndarray):
        if val.dtype == np.uint16:
            return np.asarray(bf16_u16_to_f32(val), dtype=np.float64)
        return np.asarray(val, dtype=np.float64)
    arr = np.ascontiguousarray(val.cpu().numpy())
    dt_obj = getattr(val, "dtype", None)
    dt_name = str(getattr(dt_obj, "name", dt_obj))
    if dt_name == "bfloat16":
        return np.asarray(bf16_u16_to_f32(arr), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def _ce_nll_sum_and_count(
    logits_2d: np.ndarray,
    target_ids: np.ndarray,
    *,
    ignore_index: int = -100,
) -> tuple[float, int]:
    tgt = np.asarray(target_ids, dtype=np.int64).reshape(-1)
    valid = tgt != int(ignore_index)
    n_tok = int(np.sum(valid))
    if n_tok == 0:
        return 0.0, 0
    lg_v = np.asarray(logits_2d, dtype=np.float64)[valid]
    tg_v = tgt[valid]
    mx = np.max(lg_v, axis=-1, keepdims=True)
    lse = mx[:, 0] + np.log(np.sum(np.exp(lg_v - mx), axis=-1))
    nll = lse - lg_v[np.arange(n_tok), tg_v]
    return float(np.sum(nll)), n_tok


def _extract_batch_arrays(model: Any, item: Any, *, max_rows: int | None = None) -> dict[str, np.ndarray]:
    """Normalize a ``PackedBatch``, raw ``int[B, L+1]`` array, or prepared batch dict."""
    c = model.cfg
    l_dim = int(c.seq_len)
    if isinstance(item, Mapping):
        inp = np.asarray(item["input_ids"], dtype=np.int32)
        tgt = np.asarray(item["target_ids"], dtype=np.int32)
        if inp.ndim == 1:
            b_dim = inp.size // l_dim
            inp_2d = inp.reshape(b_dim, l_dim)
            tgt_2d = tgt.reshape(b_dim, l_dim)
        else:
            b_dim = int(inp.shape[0])
            inp_2d = inp
            tgt_2d = tgt.reshape(b_dim, l_dim)
        doc_2d = (
            np.asarray(item["doc_id"], dtype=np.int32).reshape(b_dim, l_dim)
            if "doc_id" in item and item["doc_id"] is not None
            else np.zeros((b_dim, l_dim), dtype=np.int32)
        )
        pos_2d = (
            np.asarray(item["pos_ids"], dtype=np.int32).reshape(b_dim, l_dim)
            if "pos_ids" in item and item["pos_ids"] is not None
            else None
        )
        rope_cos = item.get("rope_cos")
        rope_sin = item.get("rope_sin")
    else:
        prep = model.prepare_batch_numpy(item, training=False)
        return _extract_batch_arrays(model, prep, max_rows=max_rows)

    if max_rows is not None and b_dim > int(max_rows):
        b_take = max(1, int(max_rows))
        inp_2d = inp_2d[:b_take]
        tgt_2d = tgt_2d[:b_take]
        doc_2d = doc_2d[:b_take]
        if pos_2d is not None:
            pos_2d = pos_2d[:b_take]
        b_dim = b_take

    out: dict[str, np.ndarray] = {
        "input_ids": np.ascontiguousarray(inp_2d, dtype=np.int32),
        "target_ids": np.ascontiguousarray(tgt_2d, dtype=np.int32),
        "doc_id": np.ascontiguousarray(doc_2d, dtype=np.int32),
    }
    if pos_2d is not None:
        out["pos_ids"] = np.ascontiguousarray(pos_2d, dtype=np.int32)
    if rope_cos is not None:
        out["rope_cos"] = np.asarray(rope_cos, dtype=np.float64)
    if rope_sin is not None:
        out["rope_sin"] = np.asarray(rope_sin, dtype=np.float64)
    return out


def _temporal_centered_sq_sum(x: np.ndarray, valid_2d: np.ndarray) -> tuple[float, int]:
    """Compute sum of squared deviations from per-row valid temporal mean and element count."""
    b_dim, _l_dim, d_dim = x.shape
    sq_sum = 0.0
    elem_cnt = 0
    for bi in range(b_dim):
        vm = valid_2d[bi]
        nv = int(np.sum(vm))
        if nv <= 0:
            continue
        xv = x[bi, vm, :]  # [nv, D]
        mean_t = np.mean(xv, axis=0, keepdims=True)
        diff = xv - mean_t
        sq_sum += float(np.sum(diff * diff))
        elem_cnt += nv * d_dim
    return sq_sum, elem_cnt


def _per_row_temporal_mean(x: np.ndarray, valid_2d: np.ndarray) -> np.ndarray:
    """Replace each sequence's vectors with its mean across valid positions ``t``."""
    out = np.zeros_like(x)
    b_dim = x.shape[0]
    for bi in range(b_dim):
        vm = valid_2d[bi]
        if np.any(vm):
            mean_t = np.mean(x[bi, vm, :], axis=0, keepdims=True)
            out[bi, vm, :] = mean_t
    return out


# ---------------------------------------------------------------------------
# 1. Stage-0 Core Ablation & Representation Scale Probe
# ---------------------------------------------------------------------------


def run_core_ablation_probe(
    model: Any,
    params_f32: Mapping[str, Any],
    eval_batches_np: Sequence[Any],
    *,
    max_batches: int = 4,
    max_tokens: int = 16384,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Measure Stage-0 core vs residual-skip representation scales and counterfactual BPB deltas.

    Captures at Stage 0:
      - ``rms_h_enc``, ``rms_z_mod``, ``std_t_z_mod``, ``rms_res``, ``std_t_res``,
        ``res_to_core_std_ratio``,
      - ``full_bpb``, ``mean_core_bpb``, ``delta_mean_core_bpb``,
      - ``zero_core_bpb``, ``delta_zero_core_bpb``,
      - ``zero_skip_bpb``, ``delta_zero_skip_bpb``.

    Runs Stage-0 encoder + inner stages + coarse core only ONCE per batch and branches only
    at Stage-0 ``DeChunkLayer`` merge -> decoder -> LM head, keeping CPU execution fast and
    exact to ``float64`` oracle precision.
    """
    c = model.cfg
    params_np: dict[str, np.ndarray] = {k: _to_f64_numpy(v) for k, v in params_f32.items()}
    ln2 = math.log(2.0)

    if not c.is_hierarchical:
        nll_tot = 0.0
        tok_tot = 0
        n_batches = 0
        l_dim = int(c.seq_len)
        batch_layer_rms: list[list[float]] = []
        for batch_item in eval_batches_np:
            if n_batches >= int(max_batches) or tok_tot >= int(max_tokens):
                break
            rem = max(1, int(max_tokens) - tok_tot)
            max_rows = max(1, rem // max(1, l_dim))
            b_arr = _extract_batch_arrays(model, batch_item, max_rows=max_rows)
            b_rms: list[float] = []
            ref = model.forward_ref_f64(
                params_np,
                b_arr["input_ids"],
                doc_id=b_arr["doc_id"],
                pos_ids=b_arr.get("pos_ids"),
                rope_cos=b_arr.get("rope_cos"),
                rope_sin=b_arr.get("rope_sin"),
                target_ids=b_arr["target_ids"],
                ignore_index=ignore_index,
                layer_rms_out=b_rms,
            )
            if b_rms:
                batch_layer_rms.append(b_rms)
            b_dim = int(b_arr["input_ids"].shape[0])
            lg_2d = ref["logits"].reshape(b_dim * l_dim, int(c.vocab_size))
            nll_b, tok_b = _ce_nll_sum_and_count(lg_2d, b_arr["target_ids"], ignore_index=ignore_index)
            nll_tot += nll_b
            tok_tot += tok_b
            n_batches += 1
        bpt = float(getattr(c, "bpe_bytes_per_token", 1.0))
        full_bpb = (nll_tot / (max(1, tok_tot) * bpt * ln2)) if tok_tot > 0 else 0.0
        mean_layer_rms = (
            [float(v) for v in np.mean(np.asarray(batch_layer_rms, dtype=np.float64), axis=0)]
            if batch_layer_rms
            else []
        )
        return {
            "is_hierarchical": False,
            "n_batches": n_batches,
            "n_tokens": tok_tot,
            "n_valid_positions": tok_tot,
            "rms_h_enc": 0.0,
            "rms_z_mod": 0.0,
            "std_t_z_mod": 0.0,
            "rms_res": 0.0,
            "std_t_res": 0.0,
            "res_to_core_std_ratio": 0.0,
            "core_l0_rms": (mean_layer_rms[0] if mean_layer_rms else 0.0),
            "core_l_last_rms": (mean_layer_rms[-1] if mean_layer_rms else 0.0),
            "core_layer_rms": mean_layer_rms,
            "w_res_sv0": 0.0,
            "full_bpb": full_bpb,
            "mean_core_bpb": full_bpb,
            "delta_mean_core_bpb": 0.0,
            "zero_core_bpb": full_bpb,
            "delta_zero_core_bpb": 0.0,
            "zero_skip_bpb": full_bpb,
            "delta_zero_skip_bpb": 0.0,
        }

    # Resolve sibling helpers hermetically from model's module
    import sys

    mdl_mod = sys.modules[type(model).__module__]
    hr_mods = mdl_mod.load_hnet_repro_modules()
    routing_cls = hr_mods["dc"].RoutingModule
    chunk_cls = hr_mods["dc"].ChunkLayer
    m2_prefill_np = hr_mods["mamba2_block"].mamba2_block_prefill_numpy

    st0 = model._stage_cfgs[0]
    d0 = int(st0.d_model)
    l_dim = int(c.seq_len)
    emb_w = params_np["byte_embed"]
    fn_w = params_np["final_norm"]
    lm_w = emb_w if c.tie_word_embeddings else params_np["lm_head"]
    res_w = params_np["s0_dechunk_residual_proj"]
    dechunk_norm_w = params_np["s0_dechunk_dechunk_norm_w"] if st0.use_dechunk_norm else None
    res_scale = float(c.effective_residual_bypass_scale)

    def _decode_from_merged(h_merged: np.ndarray, doc_2d: np.ndarray, tgt_2d: np.ndarray) -> tuple[float, int]:
        hd = h_merged
        for li in range(st0.num_decoder_layers):
            hd = m2_prefill_np(
                hd,
                params_np,
                st0.mamba2,
                prefix=f"s0_dec{li}_",
                doc_id=doc_2d,
                split_dt_proj=bool(c.split_dt_proj),
                reset_ssd_on_doc=bool(c.reset_ssd_on_doc),
                use_mxfp8_byte_proj=(
                    bool(c.use_mxfp8_byte_proj)
                    or (c.dtype == "bfloat16" and c.stage_decoder_layer_uses_mxfp8(0, li))
                ),
            )
            assert isinstance(hd, np.ndarray)
        b_dim_local = hd.shape[0]
        h_fin = _rms_norm_f64(hd.reshape(b_dim_local * l_dim, d0), fn_w, float(c.rms_norm_eps))
        logits_2d = h_fin @ lm_w.T
        return _ce_nll_sum_and_count(logits_2d, tgt_2d, ignore_index=ignore_index)

    def _merge(z_part: np.ndarray, r_part: np.ndarray) -> np.ndarray:
        h = z_part + r_part
        if st0.use_dechunk_norm:
            assert dechunk_norm_w is not None
            ms = np.mean(h * h, axis=-1, keepdims=True)
            return (h / np.sqrt(ms + float(st0.rms_norm_eps))) * dechunk_norm_w[None, None, :]
        return h

    # Default RoPE table if batch doesn't carry one
    default_cos: np.ndarray | None = None
    default_sin: np.ndarray | None = None
    if c.any_uses_rope() and model._rope_cache is not None:
        t_rope = model._rope_table_len()
        default_cos = np.asarray(model._rope_cache[0][:t_rope], dtype=np.float64)
        default_sin = np.asarray(model._rope_cache[1][:t_rope], dtype=np.float64)

    sum_sq_h_enc = 0.0
    sum_sq_z_mod = 0.0
    sum_sq_res = 0.0
    n_elem_valid = 0
    sum_var_t_z_mod = 0.0
    sum_var_t_res = 0.0
    n_elem_var_t = 0
    n_valid_pos = 0

    nll_full = 0.0
    nll_mean_core = 0.0
    nll_zero_core = 0.0
    nll_zero_skip = 0.0
    n_tok = 0
    n_batches = 0
    batch_layer_rms: list[list[float]] = []

    for batch_item in eval_batches_np:
        if n_batches >= int(max_batches) or n_tok >= int(max_tokens):
            break
        rem = max(1, int(max_tokens) - n_tok)
        max_rows = max(1, rem // max(1, l_dim))
        b_arr = _extract_batch_arrays(model, batch_item, max_rows=max_rows)
        inp_2d = b_arr["input_ids"]
        tgt_2d = b_arr["target_ids"]
        doc_2d = b_arr["doc_id"]
        b_dim = int(inp_2d.shape[0])
        cos64 = b_arr.get("rope_cos", default_cos)
        sin64 = b_arr.get("rope_sin", default_sin)

        # 1. Stage-0 embedding + encoder (+ optional s0_enc_final_norm)
        h_enc = emb_w[inp_2d.reshape(b_dim * l_dim)].reshape(b_dim, l_dim, d0)
        for li in range(st0.num_encoder_layers):
            h_enc = m2_prefill_np(
                h_enc,
                params_np,
                st0.mamba2,
                prefix=f"s0_enc{li}_",
                doc_id=doc_2d,
                split_dt_proj=bool(c.split_dt_proj),
                reset_ssd_on_doc=bool(c.reset_ssd_on_doc),
                use_mxfp8_byte_proj=(
                    bool(c.use_mxfp8_byte_proj)
                    or (c.dtype == "bfloat16" and c.stage_encoder_layer_uses_mxfp8(0, li))
                ),
            )
            assert isinstance(h_enc, np.ndarray)
        if st0.add_encoder_final_norm:
            h_enc = _rms_norm_f64(
                h_enc.reshape(b_dim * l_dim, d0),
                params_np["s0_enc_final_norm"],
                float(st0.rms_norm_eps),
            ).reshape(b_dim, l_dim, d0)

        # 2. Stage-0 routing + ChunkLayer
        r_np = routing_cls.route_forward_numpy(h_enc, doc_2d, params_np, st0, prefix="s0_router_")
        x_next, p_chunk, chunk_doc_id = chunk_cls.forward_numpy(
            h_enc, r_np, st0, params=params_np, prefix="s0_chunk_"
        )

        # 3. Inner stages / coarse main core (single pass!)
        stage_diags: list[dict[str, Any]] = []
        core_info: dict[str, Any] = {"mor_loss": 0.0, "exit_probs": None, "step_deltas": None}
        b_rms: list[float] = []
        if len(model._stage_cfgs) > 1:
            z_main = model._forward_stage_f64(
                1,
                x_next,
                chunk_doc_id,
                params_np,
                cos64,
                sin64,
                stage_diags,
                core_info,
                prev_byte_starts=r_np["chunk_starts"],
                return_ouro_branches=False,
                layer_rms_out=b_rms,
            )
        else:
            if c.any_uses_rope():
                assert cos64 is not None and sin64 is not None
                if c.pos_mode == "byte_offset_3_1":
                    idx = np.clip(r_np["chunk_starts"].reshape(-1), 0, cos64.shape[0] - 1)
                    cos_c, sin_c = cos64[idx], sin64[idx]
                else:
                    cos_c, sin_c = cos64, sin64
            else:
                cos_c, sin_c = None, None
            z_main, _mor_l, _ep, _dl = model._run_main_core_f64(
                x_next,
                params=params_np,
                doc_id=chunk_doc_id,
                rope_cos=cos_c,
                rope_sin=sin_c,
                chunk_starts=r_np["chunk_starts"],
                chunk_ends=r_np["chunk_ends"],
                p_chunk=p_chunk,
                target_ratio=float(st0.target_ratio),
                return_ouro_branches=False,
                layer_rms_out=b_rms,
            )
        if b_rms:
            batch_layer_rms.append(b_rms)

        # 4. DeChunk pre-merge components: z_mod & res
        z_chunk = np.asarray(z_main, dtype=np.float64)[:, :, :d0]
        z_bar = gated_ema_scan_reference_f64(
            z_chunk,
            np.asarray(p_chunk, dtype=np.float64),
            doc_id=r_np["chunk_doc_id"],
            count=r_np["chunk_counts"],
        )
        assert isinstance(z_bar, np.ndarray)
        z_up = segment_broadcast_numpy(z_bar, r_np["chunk_idx"])
        z_mod = (z_up * r_np["c_t"][:, :, None]) if (c.ste_mode == "exact_c") else z_up
        res = (h_enc.reshape(b_dim * l_dim, d0) @ res_w.T).reshape(b_dim, l_dim, d0) * res_scale

        valid_2d = doc_2d >= 0
        nv_pos = int(np.sum(valid_2d))
        if nv_pos > 0:
            n_valid_pos += nv_pos
            sum_sq_h_enc += float(np.sum(h_enc[valid_2d] ** 2))
            sum_sq_z_mod += float(np.sum(z_mod[valid_2d] ** 2))
            sum_sq_res += float(np.sum(res[valid_2d] ** 2))
            n_elem_valid += nv_pos * d0
            vt_z, cnt_z = _temporal_centered_sq_sum(z_mod, valid_2d)
            vt_r, _ = _temporal_centered_sq_sum(res, valid_2d)
            sum_var_t_z_mod += vt_z
            sum_var_t_res += vt_r
            n_elem_var_t += cnt_z

        # 5. Counterfactual Stage-0 decoder runs
        nll_f, tok_b = _decode_from_merged(_merge(z_mod, res), doc_2d, tgt_2d)
        z_mod_mean = _per_row_temporal_mean(z_mod, valid_2d)
        nll_mc, _ = _decode_from_merged(_merge(z_mod_mean, res), doc_2d, tgt_2d)
        zeros_s0 = np.zeros_like(z_mod)
        nll_zc, _ = _decode_from_merged(_merge(zeros_s0, res), doc_2d, tgt_2d)
        nll_zs, _ = _decode_from_merged(_merge(z_mod, zeros_s0), doc_2d, tgt_2d)

        nll_full += nll_f
        nll_mean_core += nll_mc
        nll_zero_core += nll_zc
        nll_zero_skip += nll_zs
        n_tok += tok_b
        n_batches += 1

    rms_h_enc = math.sqrt(sum_sq_h_enc / max(1, n_elem_valid)) if n_elem_valid > 0 else 0.0
    rms_z_mod = math.sqrt(sum_sq_z_mod / max(1, n_elem_valid)) if n_elem_valid > 0 else 0.0
    rms_res = math.sqrt(sum_sq_res / max(1, n_elem_valid)) if n_elem_valid > 0 else 0.0
    std_t_z_mod = math.sqrt(sum_var_t_z_mod / max(1, n_elem_var_t)) if n_elem_var_t > 0 else 0.0
    std_t_res = math.sqrt(sum_var_t_res / max(1, n_elem_var_t)) if n_elem_var_t > 0 else 0.0
    res_to_core_std_ratio = std_t_res / max(std_t_z_mod, 1e-12)

    denom = max(1, n_tok) * ln2
    full_bpb = (nll_full / denom) if n_tok > 0 else 0.0
    mean_core_bpb = (nll_mean_core / denom) if n_tok > 0 else 0.0
    zero_core_bpb = (nll_zero_core / denom) if n_tok > 0 else 0.0
    zero_skip_bpb = (nll_zero_skip / denom) if n_tok > 0 else 0.0

    mean_layer_rms = (
        [float(v) for v in np.mean(np.asarray(batch_layer_rms, dtype=np.float64), axis=0)]
        if batch_layer_rms
        else []
    )
    w_res_sv0 = float(np.linalg.svd(res_w, compute_uv=False)[0]) if res_w.size > 0 else 0.0

    return {
        "is_hierarchical": True,
        "n_batches": n_batches,
        "n_tokens": n_tok,
        "n_valid_positions": n_valid_pos,
        "rms_h_enc": rms_h_enc,
        "rms_z_mod": rms_z_mod,
        "std_t_z_mod": std_t_z_mod,
        "rms_res": rms_res,
        "std_t_res": std_t_res,
        "res_to_core_std_ratio": res_to_core_std_ratio,
        "core_l0_rms": (mean_layer_rms[0] if mean_layer_rms else 0.0),
        "core_l_last_rms": (mean_layer_rms[-1] if mean_layer_rms else 0.0),
        "core_layer_rms": mean_layer_rms,
        "w_res_sv0": w_res_sv0,
        "full_bpb": full_bpb,
        "mean_core_bpb": mean_core_bpb,
        "delta_mean_core_bpb": mean_core_bpb - full_bpb,
        "zero_core_bpb": zero_core_bpb,
        "delta_zero_core_bpb": zero_core_bpb - full_bpb,
        "zero_skip_bpb": zero_skip_bpb,
        "delta_zero_skip_bpb": zero_skip_bpb - full_bpb,
    }


# ---------------------------------------------------------------------------
# 2. Router Semantic Alignment & Calibration Probe
# ---------------------------------------------------------------------------


def _normalize_raw_bytes_rows(raw_bytes_list: Any, b_dim: int, l_dim: int) -> list[np.ndarray]:
    if isinstance(raw_bytes_list, (bytes, bytearray)):
        arr = np.frombuffer(bytes(raw_bytes_list), dtype=np.uint8)
        return [arr[:l_dim]]
    if isinstance(raw_bytes_list, np.ndarray):
        arr = np.asarray(raw_bytes_list, dtype=np.int64)
        if arr.ndim == 1:
            return [arr[:l_dim]]
        if arr.ndim == 2:
            return [arr[i, :l_dim] for i in range(min(b_dim, arr.shape[0]))]
        raise ValueError(f"raw_bytes_list ndarray must be 1-D or 2-D, got {arr.shape}")
    rows: list[np.ndarray] = []
    for item in raw_bytes_list:
        if isinstance(item, (bytes, bytearray)):
            rows.append(np.frombuffer(bytes(item), dtype=np.uint8)[:l_dim].astype(np.int64, copy=False))
        else:
            rows.append(np.asarray(item, dtype=np.int64).reshape(-1)[:l_dim])
        if len(rows) >= b_dim:
            break
    return rows


def _format_printable_byte(b_val: int) -> str:
    if b_val == 10:
        return "\\n"
    if b_val == 9:
        return "\\t"
    if b_val == 13:
        return "\\r"
    if 32 <= b_val <= 126:
        return chr(b_val)
    return "."


def compute_router_semantic_probe(
    raw_bytes_list: Any,
    p_eff_arr: np.ndarray,
    b_mask_arr: np.ndarray,
    *,
    doc_id: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    max_snippet_chars: int = 160,
) -> dict[str, Any]:
    """Compute router boundary calibration, whitespace alignment, and segmented snippet.

    Returns:
      - ``mean_p_eff``, ``boundary_rate_F``, ``p_minus_f_gap``, ``p_eff_std``
      - ``frac_boundaries_on_whitespace``: fraction of valid boundaries landing on whitespace
      - ``frac_boundaries_after_whitespace``: fraction of valid boundaries at word starts
        (previous byte whitespace and current byte non-whitespace)
      - ``sample_segmented_text``: printable ASCII snippet (~160 chars) of sample 0 with ``|``
        inserted before predicted boundaries.
    """
    p_arr = np.asarray(p_eff_arr, dtype=np.float64)
    b_arr = np.asarray(b_mask_arr, dtype=np.float64)
    if p_arr.ndim == 1:
        p_arr = p_arr[None, :]
    if b_arr.ndim == 1:
        b_arr = b_arr[None, :]
    if p_arr.shape != b_arr.shape:
        p_arr = p_arr.reshape(b_arr.shape)
    b_dim, l_dim = int(b_arr.shape[0]), int(b_arr.shape[1])

    mask = np.ones((b_dim, l_dim), dtype=np.bool_)
    if doc_id is not None:
        mask &= np.asarray(doc_id).reshape(b_dim, l_dim) >= 0
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=np.bool_).reshape(b_dim, l_dim)

    valid_p = p_arr[mask]
    valid_b = (b_arr[mask] >= 0.5).astype(np.float64)
    n_valid = int(valid_p.size)
    mean_p_eff = float(np.mean(valid_p)) if n_valid > 0 else 0.0
    boundary_rate_f = float(np.mean(valid_b)) if n_valid > 0 else 0.0
    p_minus_f_gap = abs(mean_p_eff - boundary_rate_f)
    p_eff_std = float(np.std(valid_p, ddof=1)) if n_valid >= 2 else 0.0

    byte_rows = _normalize_raw_bytes_rows(raw_bytes_list, b_dim, l_dim)
    n_bnd_total = 0
    n_bnd_on_ws = 0
    n_bnd_after_ws = 0
    for bi, row in enumerate(byte_rows):
        n_pos = min(l_dim, int(row.size))
        for t in range(n_pos):
            if not bool(mask[bi, t]):
                continue
            if b_arr[bi, t] >= 0.5:
                n_bnd_total += 1
                cur_b = int(row[t]) & 0xFF
                cur_ws = cur_b in _WHITESPACE_BYTES
                if cur_ws:
                    n_bnd_on_ws += 1
                elif t > 0 and bool(mask[bi, t - 1]):
                    prev_b = int(row[t - 1]) & 0xFF
                    if prev_b in _WHITESPACE_BYTES:
                        n_bnd_after_ws += 1

    frac_on_ws = float(n_bnd_on_ws) / float(n_bnd_total) if n_bnd_total > 0 else 0.0
    frac_after_ws = float(n_bnd_after_ws) / float(n_bnd_total) if n_bnd_total > 0 else 0.0

    # Clean printable snippet with '|' at predicted boundaries for sample 0
    pieces: list[str] = []
    char_len = 0
    cap_chars = max(1, int(max_snippet_chars))
    if byte_rows:
        row0 = byte_rows[0]
        n0 = min(l_dim, int(row0.size))
        for t in range(n0):
            if not bool(mask[0, t]):
                break
            if t > 0 and b_arr[0, t] >= 0.5:
                if char_len + 1 > cap_chars:
                    break
                pieces.append("|")
                char_len += 1
            ch = _format_printable_byte(int(row0[t]) & 0xFF)
            if char_len + len(ch) > cap_chars:
                break
            pieces.append(ch)
            char_len += len(ch)
    sample_segmented_text = "".join(pieces)

    return {
        "mean_p_eff": mean_p_eff,
        "boundary_rate_F": boundary_rate_f,
        "p_minus_f_gap": p_minus_f_gap,
        "p_eff_std": p_eff_std,
        "frac_boundaries_on_whitespace": frac_on_ws,
        "frac_boundaries_after_whitespace": frac_after_ws,
        "sample_segmented_text": sample_segmented_text,
        "n_valid_positions": n_valid,
        "n_boundaries": n_bnd_total,
    }


# ---------------------------------------------------------------------------
# 3. Per-Component L2 Gradient Norms & Energy Shares (GPU Tensor or NumPy)
# ---------------------------------------------------------------------------


def _classify_probe_component(name: str) -> str:
    if name in ("byte_embed", "embed_weight", "lm_head", "lm_head_weight", "final_norm"):
        return "embed_lm"
    if name.startswith("s0_enc"):
        return "s0_enc"
    if name.startswith(("s0_dechunk_", "s0_chunk_")):
        return "s0_dechunk"
    if name.startswith("s0_dec"):
        return "s0_dec"
    if name.startswith("s0_router_"):
        return "s0_router"
    if name.startswith("s1_"):
        return "s1"
    return "core"


def compute_component_grad_norms(grad_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact float64 L2 gradient norms & % shares for H-Net / Looped components.

    Works directly on GPU ``sleek.Tensor`` gradient dicts (e.g. ``trainer.runner.grads()``)
    or CPU NumPy gradient dicts without importing PyTorch.

    Keys covered: ``core``, ``s0_enc``, ``s0_dec``, ``s0_router``, ``s0_dechunk``,
    ``embed_lm``, ``total`` (plus ``s1`` when Stage-1 parameters are present).
    """
    sq: dict[str, float] = {k: 0.0 for k in PROBE_COMPONENT_KEYS}
    has_s1 = False
    for name, val in grad_dict.items():
        if val is None:
            continue
        g = _to_f64_numpy(val)
        s2 = float(np.sum(g * g))
        comp = _classify_probe_component(str(name))
        if comp == "s1":
            has_s1 = True
            sq["s1"] = sq.get("s1", 0.0) + s2
        else:
            sq[comp] += s2
        sq["total"] += s2

    keys = (*PROBE_COMPONENT_KEYS[:-1], "s1", "total") if has_s1 else PROBE_COMPONENT_KEYS
    norms = {k: math.sqrt(max(0.0, sq[k])) for k in keys}
    tot_sq = sq["total"]
    tot_l2 = norms["total"]

    shares_pct: dict[str, float] = {}
    l2_ratio_pct: dict[str, float] = {}
    for k in keys:
        if k == "total":
            shares_pct[k] = 100.0 if tot_sq > 0.0 else 0.0
            l2_ratio_pct[k] = 100.0 if tot_l2 > 0.0 else 0.0
        else:
            shares_pct[k] = (100.0 * sq[k] / tot_sq) if tot_sq > 0.0 else 0.0
            l2_ratio_pct[k] = (100.0 * norms[k] / tot_l2) if tot_l2 > 0.0 else 0.0

    result: dict[str, Any] = {
        "norms": norms,
        "shares_pct": shares_pct,
        "l2_ratio_pct": l2_ratio_pct,
    }
    for k in keys:
        result[k] = norms[k]
        if k != "total":
            result[f"{k}_pct"] = shares_pct[k]
    return result
