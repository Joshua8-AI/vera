"""Check the SM120 Triton logits against DeepGEMM (padded to 32 heads), compressed layout."""
import torch, time
from vllm.utils import deep_gemm as dg, mqa_logits_sm120 as m
torch.manual_seed(0)
T, S, H, Hp, D = 8192, 262144 + 8192, 4, 32, 128
q = torch.zeros(T, Hp, D, device="cuda", dtype=torch.float8_e4m3fn)
q[:, :H] = (torch.randn(T, H, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
k = (torch.randn(S, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
ksc = torch.rand(S, device="cuda") + 0.5
w = torch.zeros(T, Hp, device="cuda"); w[:, :H] = torch.randn(T, H, device="cuda")
ks = torch.zeros(T, dtype=torch.int32, device="cuda") + 100
ke = (torch.arange(T, device="cuda", dtype=torch.int32) + S - T + 1)
W = int((ke - ks).max())
def ref():
    m.REAL_HEADS = 0
    return dg.fp8_fp4_mqa_logits((q, None), (k, ksc), w, ks, ke, W)
def tri():
    m.REAL_HEADS = H
    return dg.fp8_fp4_mqa_logits((q, None), (k, ksc), w, ks, ke, W)
a, b = ref(), tri()
mask = torch.arange(W, device="cuda")[None, :] < (ke - ks)[:, None]
err = ((a - b).abs() * mask).max().item(); mag = (a.abs() * mask).max().item()
print(f"max abs err {err:.4g} (max |logit| {mag:.4g}), shapes {tuple(a.shape)} {tuple(b.shape)} strides {a.stride()} {b.stride()}")
for f, n in ((ref, "deep_gemm x32"), (tri, "triton x4")):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(5): f()
    torch.cuda.synchronize(); print(f"{n}: {(time.time() - t) / 5 * 1e3:.1f} ms")
