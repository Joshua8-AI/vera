# SPDX-License-Identifier: Apache-2.0
"""Exact fused DSA indexer logits + top-k for SM120 without materializing the logits.

logits[t, s] = k_scale[s] * sum_h w[t, h] * relu(q[t, h] . k[s]),  ks[t] <= s < ke[t]

1. blockmax pass: per row, the max logit of every G-key block (absolute block index).
2. tau[t] = the K-th largest block max. The K largest block maxima are K distinct logits,
   so the row's K-th largest logit is >= tau: every top-K logit is >= tau, and at most
   K * G logits are >= tau (only blocks whose max >= tau hold any), so CAP = K * G
   candidates always suffice (barring exact ties at tau, which are clamped).
3. collect pass: recompute logits, append those >= tau to a per-row candidate list
   (atomic row counters); tiles whose block maxima are all < tau are skipped.
4. top-K over the candidates (vLLM's top_k_per_row_prefill), mapped back to key positions.
Output: int32 [T, K] key indices relative to ks[t], -1 for missing (vLLM's prefill convention).
"""
import torch

from vllm.triton_utils import tl, triton

G = 32


@triton.jit
def _scores(q_ptr, k_ptr, ksc_ptr, w_ptr, rq, rs, qmask, smask, stride_qt, stride_qh, stride_kt, stride_wt,
            H: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr):
    rd = tl.arange(0, D)
    k = tl.load(k_ptr + rs.to(tl.int64)[:, None] * stride_kt + rd[None, :], mask=smask[:, None], other=0.0)
    kt = tl.trans(k)
    acc = tl.zeros((BQ, BS), dtype=tl.float32)
    for h in tl.static_range(H):
        q = tl.load(q_ptr + rq[:, None] * stride_qt + h * stride_qh + rd[None, :], mask=qmask[:, None], other=0.0)
        w = tl.load(w_ptr + rq * stride_wt + h, mask=qmask, other=0.0)
        acc += tl.maximum(tl.dot(q, kt), 0.0) * w[:, None]
    sc = tl.load(ksc_ptr + rs, mask=smask, other=0.0)
    return acc * sc[None, :]


@triton.jit
def _blockmax_kernel(q_ptr, k_ptr, ksc_ptr, w_ptr, ks_ptr, ke_ptr, bm_ptr, T, S, NB,
                     stride_qt, stride_qh, stride_kt, stride_wt, stride_bt,
                     H: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, GG: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_q = tl.program_id(1)
    rq = pid_q * BQ + tl.arange(0, BQ)
    rs = pid_s * BS + tl.arange(0, BS)
    qmask = rq < T
    ks = tl.load(ks_ptr + rq, mask=qmask, other=2147483647)
    ke = tl.load(ke_ptr + rq, mask=qmask, other=0)
    s0 = pid_s * BS
    if s0 >= tl.max(ke, axis=0) or s0 + BS <= tl.min(ks, axis=0):
        return
    smask = rs < S
    acc = _scores(q_ptr, k_ptr, ksc_ptr, w_ptr, rq, rs, qmask, smask, stride_qt, stride_qh, stride_kt, stride_wt,
                  H, D, BQ, BS)
    valid = (rs[None, :] >= ks[:, None]) & (rs[None, :] < ke[:, None])
    acc = tl.where(valid, acc, float("-inf"))
    bmx = tl.max(tl.reshape(acc, (BQ, BS // GG, GG)), axis=2)
    rb = pid_s * (BS // GG) + tl.arange(0, BS // GG)
    tl.store(bm_ptr + rq.to(tl.int64)[:, None] * stride_bt + rb[None, :], bmx,
             mask=qmask[:, None] & (rb[None, :] < NB))


@triton.jit
def _collect_kernel(q_ptr, k_ptr, ksc_ptr, w_ptr, ks_ptr, ke_ptr, bm_ptr, tau_ptr, cnt_ptr, cv_ptr, ci_ptr,
                    T, S, NB, CAP, stride_qt, stride_qh, stride_kt, stride_wt, stride_bt, stride_ct,
                    H: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, GG: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_q = tl.program_id(1)
    rq = pid_q * BQ + tl.arange(0, BQ)
    rs = pid_s * BS + tl.arange(0, BS)
    qmask = rq < T
    ks = tl.load(ks_ptr + rq, mask=qmask, other=2147483647)
    ke = tl.load(ke_ptr + rq, mask=qmask, other=0)
    s0 = pid_s * BS
    if s0 >= tl.max(ke, axis=0) or s0 + BS <= tl.min(ks, axis=0):
        return
    tau = tl.load(tau_ptr + rq, mask=qmask, other=float("inf"))
    rb = pid_s * (BS // GG) + tl.arange(0, BS // GG)
    bmx = tl.load(bm_ptr + rq.to(tl.int64)[:, None] * stride_bt + rb[None, :],
                  mask=qmask[:, None] & (rb[None, :] < NB), other=float("-inf"))
    if tl.sum((bmx >= tau[:, None]).to(tl.int32)) == 0:
        return
    smask = rs < S
    acc = _scores(q_ptr, k_ptr, ksc_ptr, w_ptr, rq, rs, qmask, smask, stride_qt, stride_qh, stride_kt, stride_wt,
                  H, D, BQ, BS)
    m = (rs[None, :] >= ks[:, None]) & (rs[None, :] < ke[:, None]) & qmask[:, None] & (acc >= tau[:, None])
    rows2 = tl.reshape(rq[:, None] + tl.zeros((BQ, BS), dtype=tl.int32), (BQ * BS,))
    m1 = tl.reshape(m, (BQ * BS,))
    pos = tl.reshape(tl.atomic_add(cnt_ptr + rows2, m1.to(tl.int32), mask=m1), (BQ, BS))
    ok = m & (pos < CAP)
    off = rq.to(tl.int64)[:, None] * stride_ct + pos
    tl.store(cv_ptr + off, acc, mask=ok)
    tl.store(ci_ptr + off, rs[None, :] - ks[:, None], mask=ok)


def fused_logits_topk_sm120(q_fp8, k_fp8, k_scale, weights, ks, ke, topk, out, H, max_seqlen_k=None,
                            BQ=32, BS=256, num_warps=4, num_stages=2):
    """q_fp8 [T, Hp, D] (first H heads real), k_fp8 [S, D], k_scale [S] fp32, weights [T, Hp] fp32,
    ks/ke int32 [T]; writes out[T, topk] int32 (relative to ks, -1 fill)."""
    from vllm import _custom_ops as ops

    T, _, D = q_fp8.shape
    S = k_fp8.shape[0]
    dev = q_fp8.device
    if T == 0:
        return out
    k2 = k_fp8.reshape(S, D)
    if k2.dtype != q_fp8.dtype:
        k2 = k2.view(q_fp8.dtype)
    scale = k_scale.reshape(S).float().contiguous()
    w = weights.float()
    if w.stride(-1) != 1:
        w = w.contiguous()
    ks = ks.to(torch.int32).contiguous()
    ke = ke.to(torch.int32).contiguous()
    NB = triton.cdiv(S, G)
    CAP = topk * G
    grid = (triton.cdiv(S, BS), triton.cdiv(T, BQ))
    bm = torch.full((T, NB), float("-inf"), dtype=torch.float32, device=dev)
    _blockmax_kernel[grid](q_fp8, k2, scale, w, ks, ke, bm, T, S, NB,
                           q_fp8.stride(0), q_fp8.stride(1), k2.stride(0), w.stride(0), bm.stride(0),
                           H=H, D=D, BQ=BQ, BS=BS, GG=G, num_warps=num_warps, num_stages=num_stages)
    if NB > topk:
        tau = torch.topk(bm, topk, dim=1, sorted=False).values.amin(dim=1)
    else:
        tau = torch.full((T,), float("-inf"), dtype=torch.float32, device=dev)
    cnt = torch.zeros(T, dtype=torch.int32, device=dev)
    cv = torch.empty((T, CAP), dtype=torch.float32, device=dev)
    ci = torch.empty((T, CAP), dtype=torch.int32, device=dev)
    _collect_kernel[grid](q_fp8, k2, scale, w, ks, ke, bm, tau, cnt, cv, ci, T, S, NB, CAP,
                          q_fp8.stride(0), q_fp8.stride(1), k2.stride(0), w.stride(0), bm.stride(0), cv.stride(0),
                          H=H, D=D, BQ=BQ, BS=BS, GG=G, num_warps=num_warps, num_stages=num_stages)
    n = cnt.clamp_(max=CAP)
    idx = torch.empty((T, topk), dtype=torch.int32, device=dev)
    ops.top_k_per_row_prefill(cv, torch.zeros_like(n), n, idx, T, cv.stride(0), cv.stride(1), topk)
    sel = ci.gather(1, idx.clamp(min=0).long())
    out.copy_(torch.where(idx >= 0, sel, torch.full_like(sel, -1)))
    return out
