# Vera

Mistral 5 Nano,
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
on a single RTX PRO 6000 Blackwell (96 GB, SM120) with [vLLM](https://github.com/vllm-project/vllm)
and docker compose.

Vera is the twin sister of [Elena](https://github.com/Joshua8-AI/elena): same model, same weights,
same card, vLLM instead of SGLang. We built her as a reference to measure Elena against, and tuned
her as hard as the time allowed so the comparison is fair. This repository is version **0.3**.

## Credit

Vera is **willyb23**'s vLLM recipe,
[NemoChonk-Nano-95B-RTX-PRO-6000-vLLM](https://huggingface.co/willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM),
built unchanged, plus two small patches and different defaults. The recipe carries vLLM's
Mistral 5 pull request, the b12x kernels from
[local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer) and a set of
SM120 fixes; it is what made vLLM run this model well on this card, and everything below sits on
top of it.

## What it does

Measured 2026-12-18 and 19 on one RTX PRO 6000 **Max-Q** (300 W), 1,048,576-token context.
`results/` holds the logs.

|                                     | recipe, 1M context | **Vera 0.3** | Elena 0.8 (SGLang) |
|-------------------------------------|-------------------:|-------------:|-------------------:|
| KV cache on the GPU, tokens         | 3.37M              | **2.79M**    | 2.21M              |
| prefill, cold 32K prompt (tok/s)    | 16.2K              | **17.0K**    | 16.4–16.8K         |
| prefill, cold 128K prompt           | 13.8K              | **16.0K**    | 15.9–16.2K         |
| prefill, 8K added to a 256K context | 6.7K               | **9.8K**     | 11.6–11.7K         |
| needle at 256K, time to first token | 23–25 s            | **17–18 s**  | 17.6–18.3 s        |
| cold ~1M-token prompt               | 169–189 s          | **104 s**    | 105.5 s            |
| decode, 1 request (tok/s)           | 210                | **218**      | 251–255            |
| decode, 4 requests, aggregate       | 486                | **513**      | 560–578            |
| decode, 32 requests, aggregate      | 1,455              | **1,495**    | 1,480              |
| GSM8K, first 400, greedy            | –                  | **95.25%**   | 95.00%             |

The 32-request figure is from Vera 0.1; 0.2 and 0.3 only changed prefill code, and 1- and 4-request
decode measured the same. Needles hit at every depth up to 1M tokens. Both engines accept the same number of draft tokens
per step (about 1.9–2.0); Elena's single-request lead is time per step (about 7.6 ms against 9.0).

## What was added

| patch | variable | effect (measured) |
|---|---|---|
| `0101` + `mqa_logits_sm120.py` | `VLLM_M5_SM120_TRITON_LOGITS` (1/0) | sparse-attention indexer scores at the real 4 heads with a Triton kernel, instead of 32 padded heads: 1,273 → 835 ms of GPU time per 8K chunk at 256K depth |
| `0102`, draft rows | `VLLM_M5_DRAFT_INDEXER_LAYER` (empty = off) | the draft layer's indexer ranks keys only for each request's last row, the only row whose output is read: cold 1M prompt ~117 → ~112 s |
| `0102` + `fused_topk_sm120.py` | `VLLM_M5_FUSED_TOPK_MIN_KEYS` | from 384K keys on, indexer scores and top-k are fused and exact (a block-max pass sets a threshold; only scores above it are kept): 16K chunk at 1M depth 3.44 → 2.82 s of GPU time, cold 1M prompt 108 → 104 s |

Defaults that differ from the recipe: 1M context; 16K prefill chunks with prefill CUDA graphs only
up to 8K tokens (16K graphs cost 0.4M KV tokens); probabilistic draft sampling (+2.5% decode).

Tried and dropped: other top-k backends (no change), 3 MTP steps (slower), an unquantized draft
head (same acceptance, slower), larger indexer logits budgets (no gain, −0.9M KV tokens), a BF16
draft KV cache (no gain, −220K KV tokens).

## Run it

```bash
# 1. model weights (same as Elena)
uvx --from 'huggingface_hub[hf_xet]' hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir model

# 2. the recipe image, unchanged
uvx --from 'huggingface_hub[hf_xet]' hf download willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM --local-dir recipe
docker build -t nemochonk-recipe recipe

# 3. Vera on top of it
cp .env.example .env        # then edit
docker compose build
docker compose up -d        # OpenAI-compatible on 127.0.0.1:8040, model name mistral5-nano
```

Vera and Elena cannot share one GPU. `bench/ab.sh <label> [VAR=value ...]` restarts the server with
overrides and runs the smoke, decode and prefill benchmarks.

## License

Apache-2.0, like the recipe and vLLM that the patches are derived from. The model has its own
license on its Hugging Face page.
