# SPDX-License-Identifier: Apache-2.0
"""Unpadded DSA indexer prefill logits for SM120 (Mistral 5 Nano: 4 indexer heads x 128).

vLLM pads the indexer's 4 Q heads to 32 so DeepGEMM's sm120_fp8_mqa_logits runs: 8x the
MMA work, 43% of GPU time in an 8K-token prefill chunk at 256K depth. This Triton kernel
computes the same thing at the real head count, with DeepGEMM's compressed layout:

    out[t, c] = k_scale[s] * sum_h w[t, h] * relu(q[t, h] . k[s]),  s = ks[t] + c,  ks[t] <= s < ke[t]

fp32 [T, max_seqlen_k], row stride padded to a multiple of 256, tail not cleaned. Ported from
Elena (patches/dsa_mqa_logits_sm120.py in Joshua8-AI/elena).
"""
import os

import torch

from vllm.triton_utils import tl, triton

REAL_HEADS = 0  # set by the ML5 indexer (unpadded index_n_heads)


def enabled() -> bool:
    return os.environ.get("VLLM_M5_SM120_TRITON_LOGITS", "1") == "1" and REAL_HEADS > 0


@triton.jit
def _mqa_logits_kernel(q_ptr, k_ptr, ks_scale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
                       T, S, W, stride_qt, stride_qh, stride_kt, stride_wt, stride_ot,
                       H: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_q = tl.program_id(1)
    rq = pid_q * BQ + tl.arange(0, BQ)
    rs = pid_s * BS + tl.arange(0, BS)
    qmask = rq < T
    ks = tl.load(ks_ptr + rq, mask=qmask, other=2147483647)
    ke = tl.load(ke_ptr + rq, mask=qmask, other=0)
    lo = tl.min(ks, axis=0)
    hi = tl.max(ke, axis=0)
    s0 = pid_s * BS
    if s0 >= hi or s0 + BS <= lo:
        return
    rd = tl.arange(0, D)
    smask = rs < S
    k = tl.load(k_ptr + rs.to(tl.int64)[:, None] * stride_kt + rd[None, :], mask=smask[:, None], other=0.0)
    kt = tl.trans(k)
    acc = tl.zeros((BQ, BS), dtype=tl.float32)
    for h in tl.static_range(H):
        q = tl.load(q_ptr + rq[:, None] * stride_qt + h * stride_qh + rd[None, :], mask=qmask[:, None], other=0.0)
        w = tl.load(w_ptr + rq * stride_wt + h, mask=qmask, other=0.0)
        s = tl.dot(q, kt)
        acc += tl.maximum(s, 0.0) * w[:, None]
    sc = tl.load(ks_scale_ptr + rs, mask=smask, other=0.0)
    acc = acc * sc[None, :]
    col = rs[None, :] - ks[:, None]
    m = qmask[:, None] & (rs[None, :] >= ks[:, None]) & (rs[None, :] < ke[:, None]) & (col < W)
    tl.store(out_ptr + rq.to(tl.int64)[:, None] * stride_ot + col, acc, mask=m)


def fp8_mqa_logits_sm120(q_fp8, kv, weights, ks, ke, max_seqlen_k, H=None, BQ=32, BS=256,
                         num_warps=4, num_stages=2):
    k_fp8, k_scale = kv
    T, Hp, D = q_fp8.shape
    H = H or REAL_HEADS or Hp
    S = k_fp8.shape[0]
    k2 = k_fp8.reshape(S, D)
    if k2.dtype != q_fp8.dtype:
        k2 = k2.view(q_fp8.dtype)
    scale = k_scale.reshape(S).float().contiguous()
    w = weights.float()
    if w.stride(-1) != 1:
        w = w.contiguous()
    W = int(max_seqlen_k)
    Wp = (W + 255) // 256 * 256  # DeepGEMM-like aligned row stride
    out = torch.empty(T, max(Wp, 256), dtype=torch.float32, device=q_fp8.device)
    if T == 0 or S == 0 or W == 0:
        return out[:, :W]
    grid = (triton.cdiv(S, BS), triton.cdiv(T, BQ))
    _mqa_logits_kernel[grid](q_fp8, k2, scale, w, ks.to(torch.int32), ke.to(torch.int32), out,
                             T, S, W, q_fp8.stride(0), q_fp8.stride(1), k2.stride(0), w.stride(0), out.stride(0),
                             H=H, D=D, BQ=BQ, BS=BS, num_warps=num_warps, num_stages=num_stages)
    return out[:, :W]
