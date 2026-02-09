#!/bin/bash

export HCCL_CONNECT_TIMEOUT=1200
export PYTHONPATH="/sharedata/sy/code/MindSpeed-LLM:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1
# export CPU_AFFINITY_CONF=1
# export TASK_QUEUE_ENABLE=2
# export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
# export HCCL_CONNECT_TIMEOUT=3600
# export STREAMS_PER_DEVICE=32

# 如果使用wandb的话需要提前导入api key eg:export WANDB_API_KEY=
NPUS_PER_NODE=16
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

PROJECT_DIR="npu_mindspeed"
EXP_NAME="dsv3_adapt_pretrain_longterm"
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


TP=1
PP=2
EP=8
CP=1
CP_TYPE='ulysses_cp_algo'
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

MOE_ARGS="
    --moe-grouped-gemm \
    --moe-permutation-async-comm \
    --moe-token-dispatcher-type alltoall \
    --first-k-dense-replace 3 \
    --moe-layer-freq 1 \
    --moe-shared-expert-intermediate-size 2048 \
    --num-experts 128 \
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

MTP_ARGS="
    --mtp-num-layers 1 \
    --mtp-loss-scaling-factor 0.3 \
"

DUALPIPE_ARGS="
    --schedules-method dualpipev \
"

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


GPT_ARGS="
    --transformer-impl local \
    --spec mindspeed_llm.tasks.models.spec.deepseek_spec layer_spec \
    --gemm-gradient-accumulation-fusion \
    --manual-gc \
    --manual-gc-interval 50 \
    --no-shared-storage \
    --use-distributed-optimizer \
    --use-flash-attn \
    --use-mcore-models \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --expert-model-parallel-size ${EP} \
    --expert-tensor-parallel-size 1 \
    --sequence-parallel \
    --context-parallel-size ${CP} \
    --context-parallel-algo  ${CP_TYPE} \
    --num-layers ${NUM_LAYERS} \
    --hidden-size 7168 \
    --ffn-hidden-size 18432 \
    --num-attention-heads 128 \
    --tokenizer-type PretrainedFromHF  \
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
    --load $CKPT_LOAD_DIR
"

DIST_ARGS="
    --distributed-backend nccl
"
LOGGING_ARGS=(
    --log-interval 1 \
    --log-timers-to-tensorboard \
    --log-memory-to-tensorboard \
    --log-validation-ppl-to-tensorboard \
    --log-throughput \
    --log-interval 1 \
    --logging-level 40 \
    --save-interval 1000 \
    --eval-interval 200 \
    --eval-iters 8 \
    --tensorboard-log-interval 1 \
    --tensorboard-dir "${TENSORBOARD_DIR}" \
    --use-wandb \
    --wandb-project ${PROJECT_DIR} \
    --wandb-exp-name $EXP_NAME \
    --no-load-optim \
    --no-load-rng
)

python -m torch.distributed.launch $DISTRIBUTED_ARGS --log_dir ${LOG_DIR}  ../../../pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $MLA_ARGS \
    $MEM_ARGS \
    $ROPE_ARGS \
    $MOE_ARGS \
    $MOE_ARGS \
    $MTP_ARGS \
    $DIST_ARGS \
    ${LOGGING_ARGS[@]} 2>&1 | tee ${LOG_DIR}/train.log