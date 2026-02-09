#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_ALGO="alltoall=level0:NA;level1:pipeline"
export HCCL_BUFFSIZE=400
export PYTHONPATH="/sharedata/zimoliu/code/zimo_mindspeed:$PYTHONPATH"
# export ASCEND_SLOG_PRINT_TO_STDOUT=1
# export ASCEND_GLOBAL_LOG_LEVEL=1
# NPUS_PER_NODE=16
# MASTER_ADDR=localhost
# MASTER_PORT=6000
# NNODES=2
# NODE_RANK=0
# WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))
NPUS_PER_NODE=16
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))



# model config
MODEL_SCALE="1b"
case "${MODEL_SCALE}" in
    "356M")
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=16
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=8
        GLOBAL_BATCH_SIZE=1024
        ;;
    "1b") 
        TP=1
        EP=4
        PP=2
        CP=1
        CP_TYPE='ulysses_cp_algo'
        NUM_LAYERS=4
        NUM_EXPERTS=64
        NUM_GROUPS=8
        TOPK=8
        GROUP_TOPK=4
        HIDDEN_SIZE=7168
        FFN_HIDDEN_SIZE=18432
        # MOE_FFN_HIDDEN_SIZE=18432
        # NUM_ATTENTION_HEADS=128
        # NUM_QUERY_GROUPS=2
        MBS=1
        GBS=32
        SEQ_LEN=4096
        # ROUTER_BALANCING_TYPE=none
        TRAIN_ITERS=2000
        ;;
    *)
        echo "Invalid version specified"
        exit 1
        ;;
esac


# please fill these path configurations
PROJECT_DIR="npu_mindspeed"
EXP_NAME="ds3_1b_test_4l_16npu"
GROUP_NAME="910C_test"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

CKPT_LOAD_DIR="/sharedata/zimoliu/ckpts/${EXP_NAME}"
CKPT_SAVE_DIR="/sharedata/zimoliu/ckpts/${EXP_NAME}"
DATA_PATH="/sharedata/zimoliu/data/alpaca_zh_text_document"
TOKENIZER_PATH="/sharedata/zimoliu/models/Qwen2.5-7B-Instruct"

DATACACHE_DIR="./data-cache/${EXP_NAME}"
TENSORBOARD_DIR="./tensorboard/${EXP_NAME}"
WANDB_DIR="./wandb/${EXP_NAME}"

mkdir -p ${CKPT_SAVE_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${WANDB_DIR}


DISTRIBUTED_ARGS=(
    --nproc_per_node "${NPUS_PER_NODE}"
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
)

MLA_ARGS=(
    --multi-latent-attention
    --qk-pos-emb-head-dim 64
    --qk-head-dim 128
    --q-lora-rank 1536
    --kv-lora-rank 512
    --v-head-dim 128
    --qk-layernorm
    --mla-fa-without-pad
)

MOE_ARGS=(
    --moe-router-dtype fp32
    --moe-grouped-gemm
    --moe-permutation-async-comm
    --moe-token-dispatcher-type alltoall
    --moe-permute-fusion
    --first-k-dense-replace 1
    --moe-layer-freq 1
    --n-shared-experts 0
    --num-experts 64
    --moe-router-topk 8
    --moe-ffn-hidden-size 2048
    --moe-router-load-balancing-type none
    --moe-router-num-groups 8
    --moe-router-group-topk 4
    --moe-router-topk-scaling-factor 2.5
    --moe-aux-loss-coeff 0.0001
    --seq-aux
    --norm-topk-prob
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --expert-tensor-parallel-size 1
)

MTP_ARGS=(
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.3
    --mtp-mem-efficient-logits
)

ROPE_ARGS=(
    --beta-fast 32
    --beta-slow 1
    --rope-scaling-factor 40
    --rope-scaling-mscale 1.0
    --rope-scaling-mscale-all-dim 1.0
    --rope-scaling-original-max-position-embeddings 4096
    --rope-scaling-type yarn
)

DUALPIPE_ARGS=(
    --moe-fb-overlap
    --schedules-method dualpipev
)

MEM_ARGS=(
    --use-distributed-optimizer
    --recompute-method uniform
    --recompute-granularity full
    --recompute-num-layers 1
)

GPT_ARGS=(
    --spec mindspeed_llm.tasks.models.spec.deepseek_spec layer_spec
    # --no-gradient-accumulation-fusion
    # --reset-attention-mask
    --gemm-gradient-accumulation-fusion
    # --noop-layers 61,62,63
    --manual-gc
    --manual-gc-interval 50
    # --noop-layers 3
    --no-shared-storage
    # --reuse-fp32-param
    --use-flash-attn
    --use-mcore-models
    --tensor-model-parallel-size "${TP}"
    --pipeline-model-parallel-size "${PP}"
    --expert-model-parallel-size "${EP}"
    --sequence-parallel
    --context-parallel-size "${CP}"
    --context-parallel-algo "${CP_TYPE}"
    --num-layers "${NUM_LAYERS}"
    --hidden-size 7168
    --ffn-hidden-size 18432
    --num-attention-heads 128
    --tokenizer-type PretrainedFromHF
    --tokenizer-name-or-path "${TOKENIZER_PATH}"
    --seq-length "${SEQ_LEN}"
    --max-position-embeddings 163840
    --micro-batch-size "${MBS}"
    --global-batch-size "${GBS}"
    --make-vocab-size-divisible-by 1
    --lr 1.0e-5
    --train-iters 2000
    --lr-decay-style cosine
    --untie-embeddings-and-output-weights
    --disable-bias-linear
    --attention-dropout 0.0
    --init-method-std 0.02
    --hidden-dropout 0.0
    --position-embedding-type rope
    --normalization RMSNorm
    --use-fused-rotary-pos-emb
    --use-rotary-position-embeddings
    --use-fused-swiglu
    --use-fused-rmsnorm
    --swiglu
    --no-masked-softmax-fusion
    --attention-softmax-in-fp32
    --min-lr 1.0e-7
    --weight-decay 1e-2
    --lr-warmup-iters 500
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.999
    --initial-loss-scale 65536
    # --vocab-size 152576
    --padded-vocab-size 152576
    --rotary-base 10000
    --norm-epsilon 1e-6
    --no-load-optim
    --no-load-rng
    --bf16
    --use-ascend-coc
    --coc-fused-kernel
    --distributed-timeout-minutes 120
)

DATA_ARGS=(
    --data-path "${DATA_PATH}"
    --split 100,0,0
)


EVAL_AND_LOGGING_ARGS=(
    --no-load-optim
    --no-load-rng
    --log-interval 1
    --save-interval 2000
    --eval-interval 2000
    --save $CKPT_SAVE_DIR 
    --load $CKPT_LOAD_DIR 
    --eval-iters 32
    # --eval-and-save-only
    ### tensorboard & wandb
    --tensorboard-dir $TENSORBOARD_DIR 
    --log-timers-to-tensorboard
    # --timing-log-level 2
    --log-throughput
    --log-params-norm
    # --use-wandb
    # --wandb-project $PROJECT_DIR
    # --wandb-exp-name $EXP_NAME
    # --wandb-entity liuzimo22
    # --wandb-group $GROUP_NAME
    # --wandb-save-dir $WANDB_DIR
)

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

torchrun ${DISTRIBUTED_ARGS[@]} ../../../pretrain_gpt.py \
    ${GPT_ARGS[@]} \
    ${MLA_ARGS[@]} \
    ${ROPE_ARGS[@]} \
    ${DUALPIPE_ARGS[@]} \
    ${MEM_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${MTP_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    --distributed-backend nccl \
    # --load ${CKPT_LOAD_DIR} \
    # --save ${CKPT_SAVE_DIR} \
    2>&1 | tee ${LOG_FILE}