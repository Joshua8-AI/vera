# Local optimizations on top of the unchanged vLLM recipe image. Build the recipe first:
#   hf download willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM --local-dir recipe
#   docker build -t nemochonk-recipe recipe
ARG BASE=nemochonk-recipe
FROM ${BASE}
ARG S=/usr/local/lib/python3.14/dist-packages
COPY patches /tmp/m5patches
RUN set -eu; cp /tmp/m5patches/*.py $S/vllm/utils/; \
    cd $S; for p in /tmp/m5patches/*.patch; do patch -p1 --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    rm -rf /tmp/m5patches; python3 -m compileall -q $S/vllm/utils/mqa_logits_sm120.py $S/vllm/utils/fused_topk_sm120.py $S/vllm/model_executor/layers/sparse_attn_indexer.py $S/vllm/utils/deep_gemm.py $S/vllm/models/mistral/mistral_large5 $S/vllm/config/reasoning.py
