#!/usr/bin/env bash
# Chorus-64: one TP4 server, 64 streams, on four RTX PRO 6000 cards.
#
#   MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214 CACHE_DIR=/srv/cache/chorus ./serve.sh
#
#   GPUS=0,1,2,3   the four cards, best all on one NUMA node (their UUIDs work too)
#   NUMA=          that NUMA node's number; empty: no binding
#   PORT=8001      published on 127.0.0.1 only: put an authenticating proxy in front
#   CONTEXT=1048576
#   GMU=0.94       use 0.92 for the first start on an empty CACHE_DIR
#   IMAGES=4       pictures allowed in one prompt; 0: text only
#   KV_RAM=0       GiB of host memory for conversations pushed off the cards, 64 is what we run; 0: off
#   DRYRUN=1       print the command, start nothing
set -euo pipefail
: "${MODEL_DIR:?set MODEL_DIR to the checkpoint directory}" "${CACHE_DIR:?set CACHE_DIR to an empty or earlier cache directory}"
IMAGE=${IMAGE:-chorus-64:r43} NAME=${NAME:-chorus-64} GPUS=${GPUS:-0,1,2,3} NUMA=${NUMA:-} PORT=${PORT:-8001}
CONTEXT=${CONTEXT:-1048576} GMU=${GMU:-0.94} IMAGES=${IMAGES:-4} KV_RAM=${KV_RAM:-0}
[ -f "$MODEL_DIR/config.json" ] || { echo "$MODEL_DIR has no config.json" >&2; exit 1; }
IFS=',' read -r -a _gpus <<< "$GPUS"
[ "${#_gpus[@]}" -eq 4 ] && [[ "$GPUS" != *, && ! "$GPUS" =~ [[:space:]] ]] && printf '%s\n' "${_gpus[@]}" | awk 'length && !seen[$0]++ {c++} END {exit (c != 4)}' || {
  echo "GPUS must name four distinct cards" >&2; exit 1
}
[[ "$KV_RAM" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "KV_RAM must be a whole number of GiB, got '$KV_RAM'" >&2; exit 1; }

# vLLM-Moet's served switches. The ones that differ from its launcher are in the first group.
SWITCHES=(
  VLLM_MOET_P2P_AR_M_MAX=384 VLLM_MOET_P2P_AR_MAX_ROWS=384            # 48 streams x (7 drafts + 1) = 64 x (5 + 1) = 384 rows
  CUDA_DEVICE_MAX_CONNECTIONS=32 VLLM_MOET_ZPLANE_ROUTER_SITES= VLLM_MOET_ZPLANE_LMHEAD=0

  VLLM_MOET_B12X_MOE_FUSED=1 VLLM_MOET_B12X_MOE_DRAFTER_SPLITK=1
  VLLM_MOET_SPARSE_MLA_LDG=1 VLLM_MOET_SPARSE_MLA_LDG_SWA=1 VLLM_MOET_TARGET_LM_HEAD_MXFP8=1
  VLLM_MOET_BF16_GEMM_SITES=indexer,wk,router VLLM_MOET_BF16_GEMM_WEIGHT_CS=1
  VLLM_MOET_GEMV_EVICT_FIRST=2 VLLM_MOET_GEMV_V3_SERVER_TABLE=1
  VLLM_MOET_P2P_AR=1 VLLM_MOET_P2P_AR_FUSED_MAX_ROWS=8 VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS=8
  VLLM_MOET_P2P_AR_TWOSHOT_W2=1 VLLM_MOET_P2P_XOR=1 VLLM_MOET_P2P_AR_PDL=1 VLLM_MOET_P2P_TOPKSUM_PUSH=1
  VLLM_MOET_P2P_AR_CTAS=20 VLLM_MOET_P2P_PUSH_CTAS=16
  VLLM_MOET_P2P_AG=0 VLLM_MOET_P2P_AG_CTAS=16 VLLM_MOET_P2P_AG_MULTI_CTA=1
  VLLM_MOET_EMBED_P2P_AR=1 VLLM_MOET_ENGRAM_P2P_AG=1
  VLLM_MOET_SHARDED_MARKOV=1 VLLM_MOET_SHARDED_MARKOV_LARGE_M=1 VLLM_MOET_SHARDED_VERIFY=1
  VLLM_MOET_FUSED_PREP=1 VLLM_MOET_FUSED_REJECT=1
  VLLM_MOET_SWA_DECODE_BATCHED=1 VLLM_MOET_SWA_DRAFT_BATCHED=1 VLLM_MOET_EAGER_PREP_BATCHED=1
  VLLM_MOET_CANDIDATE_MASK_BOUNDED=1 VLLM_MOET_DRAFTER_WKV_FUSED=1 VLLM_MOET_DFLASH_PREP_PAR_PAD=1
  VLLM_MOET_DFLASH_PREP_GROUPS=1 VLLM_MOET_CANDIDATE_DET_TOPK=1 VLLM_MOET_SWA_DECODE_BUILD=1
  VLLM_MOET_MOE_TOPKSUM_ADD=1 VLLM_MOET_SWA_DRAFT_BUILD=1 B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
  VLLM_MOET_MHC_MXFP8=1 VLLM_MOET_MHC_MXFP8_RM=1 VLLM_MOET_MHC_PROJ_EF=1 VLLM_MOET_MHC_SIDE_DEFER=1
  VLLM_MOET_SPARSE_MLA_PREFILL_BF16=1 VLLM_MOET_PREFILL_SP=1 VLLM_MOET_PREFILL_SP_AUX=full
  VLLM_MOET_B12X_MOE_PREFILL_FAST=1
  VLLM_MOET_B12X_MOE_PREFILL_FAST_WS2=3 VLLM_MOET_B12X_MOE_PREFILL_FAST_WS1=9 VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_ITEMS=1
  VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_DISCARD=1 VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_ROUTE_HINT=1
  VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_TOKENS=128 VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_MIN_ROWS=512
  VLLM_MOET_B12X_MOE_PREFILL_FAST_MT_LOOPS=1 VLLM_MOET_B12X_MOE_PREFILL_FAST_GRID2=256
  VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT=1 VLLM_MOET_WOA_DEQUANT_FUSED=1
  VLLM_MOET_WOA_FUSED_QUANT=1 VLLM_MOET_WOA_FUSED_QUANT_MIN_T=1 VLLM_MOET_WOA_FUSED_V3C=1
  VLLM_MOET_PREFILL_PIPE_DEVICE_COMM=ce_v2 VLLM_MOET_PREFILL_PIPE_CE_COMM_V2=1 VLLM_MOET_CE_COMM_V2_ARENA_MB=48
  VLLM_MOET_VMM_COMPRESS=1 VLLM_MOET_HOST_2M_PTE=uvm
  VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_SKIP_NEG=auto
  VLLM_MOET_B12X_MOE_PREFILL_FAST_FC1_M16=1 VLLM_MOET_B12X_MOE_PREFILL_FAST_W1_EVICT_FIRST=1
  VLLM_MOET_PREFILL_SP_GATHER=mxfp8 VLLM_MOET_DET_TOPK=1 VLLM_MOET_DET_TOPK_V2=1 VLLM_MOET_SPARSE_MLA_PREFILL_SASS=1
  VLLM_MOET_SPARSE_MLA_PREFILL_SASS_CUBIN=/opt/vllm-moet/kernels/cubins-sm120/sparse_mla_prefill_v46.cubin
  VLLM_MOET_ENGRAM_BG_CTAS=32 VLLM_MOET_PREFILL_PIPE_ENGRAM_PER_LAYER_WAIT=1
  VLLM_MOET_PREFILL_PIPE=2 VLLM_MOET_PREFILL_PIPE_REPLAY_GRAPHS=1
  VLLM_MOET_GC_IDLE_FREEZE=1 PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:256

  NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS CUDA_DEVICE_ORDER=PCI_BUS_ID
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
  VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 VLLM_PLUGINS=
  VLLM_SKIP_MODEL_NAME_VALIDATION=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_MAX_IMAGE_PIXELS=16777216
)
ENVS=(); for kv in "${SWITCHES[@]}"; do ENVS+=(-e "$kv"); done

# The table must stay exactly like SCHEDULE in docker/feedback.py: another table, more than 64 streams or a maximum
# other than 7 turns the feedback off (no error; the log line "DSpark acceptance feedback active" is missing).
SPEC='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false,"moe_backend":"b12x","num_speculative_tokens_per_batch_size":[[1,1,7],[2,2,3],[3,4,5],[5,48,7],[49,64,5]]}'
GRAPHS='{"decoder_replay_cudagraph_capture_sizes":[128,256],"cudagraph_capture_sizes":[1,2,4,6,8,12,16,24,32,48,64,96,128,144,192,256,288,384]}'

NUMA_ARGS=(); CAPS=()
if [ -n "$NUMA" ]; then NUMA_ARGS=(--numa-bind --numa-bind-nodes "$NUMA" "$NUMA" "$NUMA" "$NUMA"); CAPS=(--cap-add SYS_NICE); fi
if [ "$IMAGES" = 0 ]; then MM=(--language-model-only); else MM=(--mm-encoder-tp-mode data --limit-mm-per-prompt "{\"image\":$IMAGES}"); fi

# A copy of the KV cache in one region of the container's /dev/shm. A conversation that was pushed off the cards is copied back
# from there. Answers are kept too, not only prompts. A restart empties it. VLLM_MOET_KV_SWAP_ASYNC=1 serializes host registration
# across the four TP workers in 2 GiB chunks so all four ranks pin cleanly (10x faster RAM load, 6x faster store).
SHM=32 KV=()
if [ "$KV_RAM" != 0 ]; then
  SHM=$((36 + KV_RAM))
  ENVS+=(-e VLLM_MOET_KV_SWAP_ASYNC=1)
  KV=(--kv-offloading-size "$KV_RAM"
    --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"offload_prompt_only":false}}')
fi

CMD=(docker run -d --name "$NAME" --restart no
  --gpus "\"device=$GPUS\"" -p "127.0.0.1:$PORT:8000"
  --shm-size "${SHM}g" --ulimit memlock=-1:-1 --ulimit stack=67108864
  --cap-drop ALL ${CAPS[@]+"${CAPS[@]}"} --security-opt no-new-privileges
  -v "$MODEL_DIR:/model:ro" -v "$CACHE_DIR/dot-cache:/root/.cache" -v "$CACHE_DIR/deep_gemm:/root/.deep_gemm"
  "${ENVS[@]}" "$IMAGE"
  --model /model --served-model-name deepseek --tensor-parallel-size 4
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice
  --kv-cache-dtype nvfp4_ds_mla --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_tp_shard_min_rows":2048}'
  --gpu-memory-utilization "$GMU" --max-model-len "$CONTEXT"
  --max-num-seqs 64 --max-num-batched-tokens 8192 --max-cudagraph-capture-size 384
  --moe-backend b12x --speculative-config "$SPEC" --compilation-config "$GRAPHS" ${KV[@]+"${KV[@]}"}
  --engram-config '{"cpu_offload":true,"use_thp":true}' ${NUMA_ARGS[@]+"${NUMA_ARGS[@]}"} "${MM[@]}"
  --allowed-media-domains media.invalid                 # pictures only as base64: the server never fetches a URL
  --enable-prompt-tokens-details --enable-force-include-usage
  --host 0.0.0.0 --port 8000)

if [ "${DRYRUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"
"${CMD[@]}"
echo "loading: docker logs -f $NAME   (ready at 'Application startup complete')"
