#!/usr/bin/env bash
# Run the direct Mia recipe in the same single-stream, greedy fixture as the MTP comparison.
set -eu
: "${MIA_RECIPE:?Set MIA_RECIPE to the checked-out recipe}"
: "${MODEL_VIEW:?Set MODEL_VIEW to the Qwen4 tokenizer-compatible model view}"
: "${DFLASH_DIR:?Set DFLASH_DIR to the RadixArk DFlash2 snapshot}"
: "${1:?Pass the absolute path to the TensorFold server binary}"
cd "$MIA_RECIPE"
source scripts/config.sh
# Values passed to docker by start.sh in Mia's 0add00a release. DFlash sets DECODE_GRAPH to 0.
export TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB" TENSORFOLD_PREFILL_SHARE="$PREFILL_SHARE"
export TF_FLASHNEXT_KV_PAGES="$KV_PAGES" TF_FLASHNEXT_KV_PAGES_ALL="$KV_PAGES_ALL"
export TF_FLASHNEXT_CONFIDENCE="$MTP_CONFIDENCE" TF_FLASHNEXT_DRAFTS="$MTP_DRAFTS" TF_FLASHNEXT_DRAFTS_GREEDY="$MTP_DRAFTS_GREEDY"
export TF_FLASHNEXT_GRAPH_TAIL="$GRAPH_TAIL" TF_FLASHNEXT_DECODE_GRAPH=0 TF_FLASHNEXT_WINDOW_GRAPH_PARITY="$WINDOW_GRAPH_PARITY"
export TF_FLASHNEXT_GATHER_EARLY="$GATHER_EARLY" TF_FLASHNEXT_PREFILL_MTP_LEAN="$PREFILL_MTP_LEAN"
export TF_FLASHNEXT_GDN_CHAIN_TPR="$GDN_CHAIN_TPR" TF_FLASHNEXT_WARM_AHEAD="$WARM_AHEAD"
export TF_FLASHNEXT_FUSED_SPLIT="$FUSED_SPLIT" TF_FLASHNEXT_ATTN_LANES="$ATTN_LANES"
export TF_FLASHNEXT_DENSE_FP8="$DENSE_FP8" TF_FLASHNEXT_HC_FP8="$HC_FP8" TF_FLASHNEXT_HEAD_FP8="$HEAD_FP8"
export TF_FLASHNEXT_POOLED_FP8="$POOLED_FP8" TF_FLASHNEXT_MOE_DECODE_FP8="$MOE_DECODE_FP8"
export TF_QMMF_HALF_BN="$QMMF_HALF_BN" TF_FLASHNEXT_CHUNK="$CHUNK" TF_FLASHNEXT_TAP="$DFLASH_TAP"
exec "$1" serve "$MODEL_VIEW" --name q4-ablation --host 127.0.0.1 --port "${BENCH_PORT:-19347}" \
  --context 4096 --kv-cache fp8 --parallel 1 --max-tokens 2048 --temperature 0 --top-p 1 \
  --top-k 1 --no-thinking --backend cuda --prompt-cache-gib 0 --drafter "$DFLASH_DIR"
