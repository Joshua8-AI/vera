#!/usr/bin/env bash
# vLLM recipe launch with A/B knobs (defaults = recipe flags, except CTX 1M).
set -euo pipefail
CHUNK=${CHUNK:-8192}
# DRAFT_HEAD_Q: unset -> nvfp4 (recipe); empty -> no draft head quantization
DRAFT_HEAD_Q=${DRAFT_HEAD_Q-nvfp4}
[ -z "$DRAFT_HEAD_Q" ] && unset DRAFT_HEAD_Q
args=(/model --served-model-name=mistral5-nano --tokenizer-mode=mistral --config-format=mistral --load-format=mistral
  --reasoning-parser=mistral --tool-call-parser=mistral --enable-auto-tool-choice
  --max-model-len="${CTX:-1048576}" --max-num-seqs="${MAX_RUNNING:-32}" --gpu-memory-utilization="${GPU_UTIL:-0.90}"
  --max-num-batched-tokens="$CHUNK" --moe-backend="${MOE_BACKEND:-b12x}"
  "--compilation-config={\"max_prefill_cudagraph_capture_tokens\":${PREFILL_GRAPH:-$CHUNK}}"
  "--speculative-config={\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_STEPS:-2}${DRAFT_HEAD_Q+,\"draft_lm_head_quantization\":\"$DRAFT_HEAD_Q\"}${SPEC_EXTRA:+,$SPEC_EXTRA}}")
[ -n "${TOPK_BACKEND:-}" ] && args+=(--sparse-indexer-topk-backend="$TOPK_BACKEND")
[ -n "${PROFILE_DIR:-}" ] && args+=("--profiler-config={\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILE_DIR\",\"torch_profiler_with_stack\":false}")
# Thinking budget: a request caps its reasoning with "thinking_token_budget"; at the cap vLLM forces
# this text and the model writes its answer. Needs patch 0103. Empty = off.
REASONING_END=${REASONING_END-'\nThinking time is over. Write the final answer now.[/THINK]'}
[ -n "$REASONING_END" ] && args+=("--reasoning-config={\"reasoning_start_str\":\"[THINK]\",\"reasoning_end_str\":\"$REASONING_END\"}")
# shellcheck disable=SC2206
args+=(${EXTRA_ARGS:-})
echo "vllm serve ${args[*]}"
exec vllm serve "${args[@]}"
