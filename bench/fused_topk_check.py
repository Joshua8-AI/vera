"""Check fused_logits_topk_sm120 against Triton logits + vLLM top_k_per_row_prefill; time both."""
import sys, time, torch
sys.path.insert(0, "/p")
from fused_topk_sm120 import fused_logits_topk_sm120
from vllm import _custom_ops as ops
from vllm.utils import mqa_logits_sm120 as m

def bench(f, n=5):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3

torch.manual_seed(0)
H, Hp, D, K = 4, 32, 128, 2048
for S, T, nreq in ((262144, 512, 1), (393216, 341, 1), (524288, 256, 1), (786432, 170, 1), (1048576, 128, 1)):
    k = (torch.randn(S, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    ksc = torch.rand(S, device="cuda") + 0.5
    q = torch.zeros(T, Hp, D, device="cuda", dtype=torch.float8_e4m3fn)
    q[:, :H] = (torch.randn(T, H, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    w = torch.zeros(T, Hp, device="cuda"); w[:, :H] = torch.randn(T, H, device="cuda")
    # nreq requests packed in K: request r owns [r*S/nreq, (r+1)*S/nreq), rows split evenly, causal ends
    seg, rows = S // nreq, T // nreq
    ks = torch.tensor([r * seg for r in range(nreq) for _ in range(rows)], dtype=torch.int32, device="cuda")
    ke = torch.tensor([r * seg + seg - rows + i + 1 for r in range(nreq) for i in range(rows)], dtype=torch.int32, device="cuda")
    W = int((ke - ks).max())
    def ref():
        lg = m.fp8_mqa_logits_sm120(q, (k, ksc), w, ks, ke, W, H=H)
        idx = torch.empty(T, K, dtype=torch.int32, device="cuda")
        ops.top_k_per_row_prefill(lg, torch.zeros_like(ks), ke - ks, idx, T, lg.stride(0), lg.stride(1), K)
        return lg, idx
    out = torch.empty(T, K, dtype=torch.int32, device="cuda")
    fus = lambda: fused_logits_topk_sm120(q, k, ksc, w, ks, ke, K, out, H)
    lg, ridx = ref(); torch.cuda.synchronize(); print("ref ok", flush=True); fus(); torch.cuda.synchronize(); print("fused ok", flush=True)
    def vals(idx):
        v = lg.gather(1, idx.clamp(min=0).long()); v[idx < 0] = float("-inf")
        return v.sort(dim=1, descending=True).values
    a, b = vals(ridx), vals(out)
    fin = torch.isfinite(a) | torch.isfinite(b)
    bad_rows = ((a != b) & fin).any(dim=1).sum().item()
    nvalid = (out >= 0).sum(dim=1)
    print(f"S={S//1024}K T={T} reqs={nreq}: rows with differing selected values {bad_rows}/{T}, "
          f"valid/row min {nvalid.min().item()} | ref {bench(ref):.2f} ms  fused {bench(fus):.2f} ms", flush=True)
    del lg
