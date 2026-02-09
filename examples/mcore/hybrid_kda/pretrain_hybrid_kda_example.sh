#!/bin/bash

# ============================================================================
# Hybrid MLA/KDA Training Example Script (Based on DeepSeek3 baseline config)
# ============================================================================
#
# Available Training Scripts:
# ---------------------------
# 1. pretrain_hybrid_kda_naive_chunk.sh  - Pure PyTorch (stable, for NPU)
#    - Uses naive_chunk_kda implementation
#    - Supports autograd backward
#    - Recommended for initial testing and correctness verification
#
# 2. pretrain_hybrid_kda_triton.sh       - Triton-Ascend (future, optimized)
#    - Will use triton-ascend optimized kernels
#    - Currently falls back to naive_chunk_kda
#    - TODO: Port chunk_kda triton kernels to triton-ascend
#
# Key parameter: --attn-layer-type-freq
#   - 0: All layers use MLA (default)
#   - N: Every Nth layer uses KDA, others use MLA
#   - "pattern": Custom pattern e.g., "([1]*2+[0]*6)" where 1=KDA, 0=MLA
#
# Requirements:
#   - einops: pip install einops
# ============================================================================

export HCCL_CONNECT_TIMEOUT=1200
export PYTHONPATH="/sharedata/sy/code/MindSpeed-LLM:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1
# 如果使用wandb的话需要提前导入api key eg:export WANDB_API_KEY=

NPUS_PER_NODE=16
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6020}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

# Paths
PROJECT_DIR="npu_mindspeed"
EXP_NAME="hybrid_kda_pretrain_npu_triton_0108_test"
CKPT_LOAD_DIR="/sharedata/sy/ckpts/${EXP_NAME}"
CKPT_SAVE_DIR="/sharedata/sy/ckpts/${EXP_NAME}"
DATA_PATH="/sharedata/zimoliu/data/alpaca_zh_text_document"
TOKENIZER_PATH="/sharedata/zimoliu/models/Qwen2.5-7B-Instruct"

DATACACHE_DIR="./data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
WANDB_DIR="./wandb/${EXP_NAME}"
LOG_DIR="./logs/${EXP_NAME}"

mkdir -p ${LOG_DIR}
mkdir -p ${CKPT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${WANDB_DIR}

# Parallelism configuration (same as baseline)
TP=2
PP=2
EP=4
CP=1
CP_TYPE='ulysses_cp_algo'

# Model configuration
NUM_LAYERS=16
SEQ_LEN=4096
MBS=1
GBS=32

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# Multi-Latent Attention configuration (same as baseline)
MLA_ARGS="
    --multi-latent-attention \
    --qk-pos-emb-head-dim 64 \
    --qk-head-dim 128 \
    --q-lora-rank 1536 \
    --kv-lora-rank 512 \
    --v-head-dim 128 \
    --qk-layernorm \
    --mla-mm-split \
    --mla-fa-without-pad \
"

# MoE configuration (same as baseline)
MOE_ARGS="
    --moe-grouped-gemm \
    --moe-permutation-async-comm \
    --moe-token-dispatcher-type alltoall \
    --first-k-dense-replace 3 \
    --moe-layer-freq 1 \
    --moe-shared-expert-intermediate-size 2048 \
    --num-experts 32 \
    --moe-router-topk 4 \
    --moe-ffn-hidden-size 512 \
    --moe-router-load-balancing-type none \
    --moe-router-num-groups 8 \
    --moe-router-group-topk 4 \
    --moe-router-topk-scaling-factor 2.5 \
    --moe-aux-loss-coeff 0.0001 \
    --seq-aux \
    --moe-router-score-function sigmoid \
    --moe-router-enable-expert-bias \
    --moe-router-dtype fp32 \
"

# MTP configuration
MTP_ARGS="
    --mtp-num-layers 1 \
    --mtp-loss-scaling-factor 0.3 \
"

# Note: --schedules-method dualpipev is disabled due to incompatibility with MLA/KDA hybrid configuration
# DUALPIPE_ARGS="
#     --schedules-method dualpipev \
# "

# Memory optimization args (same as baseline)
MEM_ARGS="
    --mtp-mem-efficient-logits \
    --swap-optimizer \
    --recompute-granularity full \
    --recompute-method block \
    --recompute-num-layers 8 \
"

ROPE_ARGS="
    --beta-fast 32 \
    --beta-slow 1 \
    --rope-scaling-factor 40 \
    --rope-scaling-mscale 1.0 \
    --rope-scaling-mscale-all-dim 1.0 \
    --rope-scaling-original-max-position-embeddings 4096 \
    --rope-scaling-type yarn
"

# ============================================================================
# HYBRID KDA CONFIGURATION
# ============================================================================
# Option 1: Every Nth layer uses KDA
# ATTN_PATTERN=4  # Every 4th layer is KDA, others are MLA

# Option 2: All KDA
# ATTN_PATTERN=1  # All layers use KDA

# Option 3: Custom pattern (e.g., first 3 layers KDA, next 1 layer MLA, repeat)
# For 16 layers: 3 KDA + 1 MLA, repeated 4 times
# ATTN_PATTERN="([1]*3+[0])*4"

# Option 3: 3 KDA + 1 MLA pattern (original request)
# For 16 layers: 3 KDA + 1 MLA, repeated 4 times (12 KDA layers total)
ATTN_PATTERN="([1]*3+[0])*4"

HYBRID_KDA_ARGS="
    --attn-layer-type-freq \"${ATTN_PATTERN}\" \
"
# ============================================================================

GPT_ARGS="
    --transformer-impl local \
    --gemm-gradient-accumulation-fusion \
    --manual-gc \
    --manual-gc-interval 50 \
    --no-shared-storage \
    --use-flash-attn \
    --use-mcore-models \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --expert-model-parallel-size ${EP} \
    --expert-tensor-parallel-size 1 \
    --sequence-parallel \
    --context-parallel-size ${CP} \
    --context-parallel-algo ${CP_TYPE} \
    --num-layers ${NUM_LAYERS} \
    --hidden-size 7168 \
    --ffn-hidden-size 18432 \
    --num-attention-heads 128 \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-name-or-path ${TOKENIZER_PATH} \
    --seq-length ${SEQ_LEN} \
    --max-position-embeddings 163840 \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --make-vocab-size-divisible-by 1 \
    --lr 1.0e-5 \
    --train-iters 2000 \
    --lr-decay-style cosine \
    --untie-embeddings-and-output-weights \
    --disable-bias-linear \
    --attention-dropout 0.0 \
    --init-method-std 0.02 \
    --hidden-dropout 0.0 \
    --position-embedding-type rope \
    --normalization RMSNorm \
    --use-fused-rotary-pos-emb \
    --use-rotary-position-embeddings \
    --use-fused-swiglu \
    --use-fused-rmsnorm \
    --swiglu \
    --no-masked-softmax-fusion \
    --attention-softmax-in-fp32 \
    --min-lr 1.0e-7 \
    --weight-decay 1e-2 \
    --lr-warmup-iters 500 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.999 \
    --initial-loss-scale 65536 \
    --vocab-size 152064 \
    --padded-vocab-size 152064 \
    --rotary-base 10000 \
    --norm-epsilon 1e-6 \
    --no-load-optim \
    --no-load-rng \
    --bf16 \
    --use-distributed-optimizer \
    --distributed-timeout-minutes 120 \
"

DATA_ARGS="
    --data-path $DATA_PATH \
    --split 100,0,0
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 2000 \
    --eval-interval 2000 \
    --eval-iters 0 \
    --no-save-optim \
    --no-save-rng \
    --save $CKPT_SAVE_DIR \
"

LOGGING_ARGS=(
    --log-interval 1 \
    --log-timers-to-tensorboard \
    --log-memory-to-tensorboard \
    --log-validation-ppl-to-tensorboard \
    --log-throughput \
    --logging-level 40 \
    --tensorboard-log-interval 1 \
    --tensorboard-dir "${TENSORBOARD_DIR}" \
    --use-wandb \
    --wandb-project ${PROJECT_DIR} \
    --wandb-exp-name $EXP_NAME \
)

python -m torch.distributed.launch $DISTRIBUTED_ARGS --log_dir ${LOG_DIR} ../../../pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $MLA_ARGS \
    $MEM_ARGS \
    $ROPE_ARGS \
    $MOE_ARGS \
    $MTP_ARGS \
    $HYBRID_KDA_ARGS \
    --distributed-backend nccl \
    ${LOGGING_ARGS[@]} 2>&1 | tee ${LOG_DIR}/train.log
