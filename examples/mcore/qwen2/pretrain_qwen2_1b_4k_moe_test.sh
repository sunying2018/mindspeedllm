
#!/bin/bash
export HCCL_CONNECT_TIMEOUT=1200
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONPATH="/sharedata/sy/code/MindSpeed-LLM:$PYTHONPATH"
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
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=2
        NUM_LAYERS=16
        NUM_EXPERTS=16
        TOPK=2
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        MOE_FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        NUM_QUERY_GROUPS=4
        MICRO_BATCH_SIZE=1
        GLOBAL_BATCH_SIZE=256
        SEQ_LEN=4096
        ROUTER_BALANCING_TYPE='aux_loss'
        ;;
    "1.2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=36
        HIDDEN_SIZE=1024
        FFN_HIDDEN_SIZE=4096
        NUM_ATTENTION_HEADS=16
        GLOBAL_BATCH_SIZE=2048
        ;;
    "2b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=2
        PIPELINE_MODEL_PARALLEL_SIZE=4
        NUM_LAYERS=4
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=16384
        NUM_ATTENTION_HEADS=28
        GLOBAL_BATCH_SIZE=256
        ;;
    "7b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=1
        PIPELINE_MODEL_PARALLEL_SIZE=8
        NUM_LAYERS=28
        HIDDEN_SIZE=3584
        FFN_HIDDEN_SIZE=18944
        NUM_ATTENTION_HEADS=28
        MICRO_BATCH_SIZE=1
        GLOBAL_BATCH_SIZE=256
        SEQ_LEN=8192
        ;;
    "20b") 
        TENSOR_MODEL_PARALLEL_SIZE=1
        EXPERT_MODEL_PARALLEL_SIZE=8
        PIPELINE_MODEL_PARALLEL_SIZE=1
        NUM_LAYERS=18
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=256
        ;;
    "60b")
        TENSOR_MODEL_PARALLEL_SIZE=1
        CONTEXT_PARALLEL_SIZE=8
        EXPERT_MODEL_PARALLEL_SIZE=4
        PIPELINE_MODEL_PARALLEL_SIZE=4
        NUM_LAYERS=30
        HIDDEN_SIZE=4096
        FFN_HIDDEN_SIZE=8192
        NUM_ATTENTION_HEADS=32
        GLOBAL_BATCH_SIZE=32
        ;;
    *)
        echo "Invalid version specified"
        exit 1
        ;;
esac


# please fill these path configurations
PROJECT_DIR="npu_mindspeed"
EXP_NAME="qwen2_test"
GROUP_NAME="910C_test"
LOG_DIR="./logs/${EXP_NAME}_${NODE_RANK}"
mkdir -p ${LOG_DIR}

CKPT_LOAD_DIR="/sharedata/sy/ckpts/${EXP_NAME}"
CKPT_SAVE_DIR="/sharedata/sy/ckpts/${EXP_NAME}"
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
    --nproc_per_node "$NPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

GPT_ARGS=(
    --use-mcore-models
    --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec
    --kv-channels 128
    --qk-layernorm
    --norm-topk-prob
    # --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}"
    # --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE}"
    # --sequence-parallel
    --num-layers "${NUM_LAYERS}"
    --hidden-size "${HIDDEN_SIZE}"
    --ffn-hidden-size "${FFN_HIDDEN_SIZE}"
    # --num-attention-heads
    --tokenizer-type PretrainedFromHF
    --tokenizer-name-or-path "${TOKENIZER_PATH}"
    # --seq-length "${SEQ_LEN}"
    --max-position-embeddings "${SEQ_LEN}"
    # --micro-batch-size "${MICRO_BATCH_SIZE}"
    # --global-batch-size "${GLOBAL_BATCH_SIZE}"
    # --decoder-first-pipeline-num-layers 3
    # --decoder-last-pipeline-num-layers 1
    --make-vocab-size-divisible-by 1
    --padded-vocab-size 152576
    --rotary-base 1000000
    --lr 1.25e-6
    --train-iters 2000
    --lr-decay-style cosine
    --untie-embeddings-and-output-weights
    --disable-bias-linear
    # --attention-dropout 0.0
    # --init-method-std 0.01
    # --hidden-dropout 0.0
    --position-embedding-type rope
    # --position-embedding-type none
    --normalization RMSNorm
    # --use-fused-rmsnorm
    --swiglu
    # --use-flash-attn
    # --use-fused-rotary-pos-emb
    # --use-rotary-position-embeddings
    # --use-fused-swiglu
    # --no-masked-softmax-fusion
    --attention-softmax-in-fp32
    # --min-lr 1.25e-7
    # --weight-decay 1e-1
    # --lr-warmup-fraction 0.01
    # --clip-grad 1.0
    # --optimizer adam
    # --adam-beta1 0.9
    # --adam-beta2 0.95
    # --add-qkv-bias
    # --initial-loss-scale 4096
    --no-load-optim
    --no-load-rng
    --seed 42
    # --fp16
    --zb-version 0
    # --cross-entropy-loss-fusion
    # --cross-entropy-fusion-impl pypto
    # --bf16
    # --use-precision-aware-optimizer
    # --exp-avg-dtype fp16
    # --exp-avg-sq-dtype fp16
    # --group-query-attention
    # --num-query-groups 4
    --use-distributed-optimizer
    --overlap-grad-reduce
    --ckpt-format torch
    --no-gradient-accumulation-fusion
    --reuse-fp32-param
    --num-attention-heads "${NUM_ATTENTION_HEADS}"
    --group-query-attention
    --num-query-groups "${NUM_QUERY_GROUPS}"
)

# MAMBA_ARGS=(
#     # --spec mindspeed_llm.tasks.models.spec.mamba_spec layer_spec
#     --reuse-fp32-param
#     --num-attention-heads "${NUM_ATTENTION_HEADS}"
#     --group-query-attention
#     --num-query-groups "${NUM_QUERY_GROUPS}"
#     # --mamba-num-groups 8
#     # --mamba-chunk-size 128
#     # --mamba-state-dim 128
#     # --mamba-d-conv 4
#     # --mamba-expand 2
#     # --mamba-head-dim 64
#     # --hybrid-attention-ratio 0.08
#     # --hybrid-mlp-ratio 0.5
#     --no-gradient-accumulation-fusion
#     --norm-epsilon 1e-6

# )

MOE_ARGS=(
    --num-experts "${NUM_EXPERTS}"
    --moe-router-topk "${TOPK}"
    --moe-router-load-balancing-type "${ROUTER_BALANCING_TYPE}"
    --moe-ffn-hidden-size "${MOE_FFN_HIDDEN_SIZE}"
    --moe-grouped-gemm
    --moe-permutation-async-comm
    --moe-token-dispatcher-type alltoall_seq
    --moe-alltoall-overlap-comm
    --use-fused-moe-token-permute-and-unpermute
    # --moe-token-dispatcher-type alltoall
    # --moe-permute-fusion
    # --moe-expert-capacity-factor 1.0
    --moe-layer-freq -1
    --first-k-dense-replace -1
    --moe-aux-loss-coeff 0.001
    # --moe-z-loss-coeff 0.001
)

OPTIMIZE_ARGS=(
    --use-flash-attn
    --use-fused-rotary-pos-emb
    # --sequence-parallel
    --use-rotary-position-embeddings
    --use-fused-swiglu
    --use-fused-rmsnorm
    --no-masked-softmax-fusion
    --use-distributed-optimizer
    --gemm-gradient-accumulation-fusion
    # --recompute-method uniform
    # --recompute-granularity full
    # --recompute-num-layers 1
)

TRAIN_ARGS=(
    --micro-batch-size "${MICRO_BATCH_SIZE}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --lr 1.25e-6
    --lr-decay-style cosine
    --min-lr 1.25e-7
    --weight-decay 1e-1
    --lr-warmup-fraction 0.01
    --attention-dropout 0.0
    --init-method-std 0.01
    --hidden-dropout 0.0
    --clip-grad 1.0
    --optimizer adam
    --adam-beta1 0.9
    --adam-beta2 0.95
    --initial-loss-scale 4096
    --seed 42
    --bf16
    # --train-iters "${TRAIN_ITERS}"
    --train-iters 2000
    --seq-length "${SEQ_LEN}"
    --no-shared-storage
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}"
    --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE}"
    --expert-model-parallel-size "${EXPERT_MODEL_PARALLEL_SIZE}"
    # --context-parallel-size "${CP}"
    # --context-parallel-algo "${CP_TYPE}"
)


DATA_ARGS=(
    --data-path "$DATA_PATH"
    --split 100,0,0
)

# OUTPUT_ARGS="
#     --log-interval 1 \
#     --save-interval 2000 \
#     --eval-interval 2000 \
#     --eval-iters 0 \
#     --tensorboard-dir $TENSORBOARD_DIR \
#     --log-timers-to-tensorboard \
#     --log-throughput
# "

EVAL_AND_LOGGING_ARGS=(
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
    ${MOE_ARGS[@]} \
    ${OPTIMIZE_ARGS[@]} \
    ${TRAIN_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    --distributed-backend nccl \
    --ai-framework mindspore \
    # --load ${CKPT_LOAD_DIR} \
    # --save ${CKPT_SAVE_DIR} \
    2>&1 | tee ${LOG_FILE}
