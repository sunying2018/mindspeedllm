#!/bin/bash

# ============================================================================
# Hybrid MLA/KDA Training Script - Version 3: TileLang-Ascend Implementation
# ============================================================================
# This script uses TileLang-Ascend optimized kernels for KDA training.
# 
# Implementation: TileLang-Ascend chunk_kda (TileLang kernels with T.gemm_v0)
#   - Location: megatron/ext/fla_kda/ops/tilelang_chunk/chunk_kda.py
#   - Features: Uses TileLang kernels for NPU-optimized operations
#   - Kernels: cumsum, wu computation, state update, output computation
#   - Performance: Comparable to PyTorch, with optimization potential
#   - Note: Requires tilelang-ascend to be installed and configured
#
# Other versions:
#   - Version 1 (PyTorch): pretrain_hybrid_kda_naive_chunk.sh
#   - Version 2 (Triton-Ascend): pretrain_hybrid_kda_triton.sh
#
# Key parameter: --attn-layer-type-freq
#   - 0: All layers use MLA (default)
#   - N: Every Nth layer uses KDA, others use MLA
#   - "pattern": Custom pattern e.g., "([1]*2+[0]*6)" where 1=KDA, 0=MLA
# ============================================================================

export HCCL_CONNECT_TIMEOUT=1200
export PYTHONPATH="/sharedata/sy/code/MindSpeed-LLM:$PYTHONPATH"
export PYTHONPATH="/sharedata/sy/code/tilelang-ascend:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1
# 如果使用wandb的话需要提前导入api key eg:export WANDB_API_KEY=

# TileLang-Ascend requires CANN environment to be initialized
# Uncomment the following line if CANN is installed in the default location:
# source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Or set the path according to your CANN installation:
# source ${CANN_HOME}/set_env.sh

# ============================================================================
# KDA MODE SWITCH
# ============================================================================
# Options:
#   - "chunk"       : PyTorch naive_chunk_kda (stable, supports backward)
#   - "recurrent"   : PyTorch naive_recurrent_kda (memory efficient, slower)
#   - "triton"      : Triton-ascend fused_recurrent_kda (fast inference)
#   - "triton_chunk": Triton-ascend chunk_kda (optimized training, einsum-based)
#   - "tilelang"    : TileLang-Ascend chunk_kda (NPU optimized, TileLang kernels)
#   - "auto"        : Auto-select (chunk for training, triton for inference)
# ============================================================================
# Use tilelang for NPU-optimized training (with TileLang kernels)
export FLA_KDA_MODE="tilelang"

NPUS_PER_NODE=16
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6023}  # Different port to avoid conflicts
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

# Paths
PROJECT_DIR="npu_mindspeed"
EXP_NAME="hybrid_kda_tilelang"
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

# Parallelism configuration
TP=1
PP=2
EP=8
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

# Multi-Latent Attention configuration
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

# MoE configuration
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

# Memory optimization args
MEM_ARGS="
    --mtp-mem-efficient-logits \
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
# HYBRID KDA CONFIGURATION - TileLang-Ascend Mode
# ============================================================================
# Pattern: 3 KDA + 1 MLA, repeated 4 times for 16 layers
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
    --log-interval 1
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
    --log-validation-ppl-to-tensorboard
    --log-throughput
    --logging-level 40
    --tensorboard-log-interval 1
    --tensorboard-dir "${TENSORBOARD_DIR}"
    --use-wandb
    --wandb-project ${PROJECT_DIR}
    --wandb-exp-name $EXP_NAME
)

echo "============================================================================"
echo "Hybrid KDA Training - Version 3: TileLang-Ascend Implementation"
echo "============================================================================"
echo "KDA Implementation: TileLang-Ascend (NPU optimized, TileLang kernels)"
echo "Pattern: ${ATTN_PATTERN}"
echo "Layers: ${NUM_LAYERS}, Seq Length: ${SEQ_LEN}"
echo "NPUs: ${WORLD_SIZE}, TP=${TP}, PP=${PP}, EP=${EP}"
echo ""
echo "Features:"
echo "  - TileLang-Ascend kernels with T.gemm_v0"
echo "  - NPU-optimized operations (cumsum, wu, state, output)"
echo "  - Full forward and backward pass support"
echo "  - Falls back to naive_chunk_kda if TileLang is not available"
echo "============================================================================"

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


