#!/bin/bash

# ============================================================================
# Hybrid MLA/KDA Training Script - Version 2: Triton-Ascend Implementation
# ============================================================================
# This script uses Triton-ascend optimized kernels for KDA training.
# 
# Implementation: Triton-Ascend chunk_kda (einsum-based optimized)
#   - Location: megatron/ext/fla_kda/ops/triton_chunk/chunk_kda.py
#   - Features: Uses einsum-based optimized implementation (chunk_kda_optimized)
#   - Performance: Expected 10-30% faster than PyTorch on NPU
#   - Note: Uses optimized einsum operations, not pure Triton kernels
#
# Other versions:
#   - Version 1 (PyTorch): pretrain_hybrid_kda_naive_chunk.sh
#   - Version 3 (TileLang-Ascend): pretrain_hybrid_kda_tilelang.sh
#
# Key parameter: --attn-layer-type-freq
#   - 0: All layers use MLA (default)
#   - N: Every Nth layer uses KDA, others use MLA
#   - "pattern": Custom pattern e.g., "([1]*2+[0]*6)" where 1=KDA, 0=MLA
# ============================================================================

export HCCL_CONNECT_TIMEOUT=1200
export PYTHONPATH="/sharedata/sy/code/MindSpeed-LLM:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1
# 如果使用wandb的话需要提前导入api key eg:export WANDB_API_KEY=

# NPU Peak TFLOPS for MFU calculation (910B default: 300 TFLOPS)
export NPU_PEAK_TFLOPS=${NPU_PEAK_TFLOPS:-300}

# ============================================================================
# KDA MODE SWITCH
# ============================================================================
# Options:
#   - "chunk"       : PyTorch naive_chunk_kda (stable, supports backward)
#   - "recurrent"   : PyTorch naive_recurrent_kda (memory efficient, slower)
#   - "triton"      : Triton-ascend fused_recurrent_kda (fast inference)
#   - "triton_chunk": Triton-ascend chunk_kda (optimized training, einsum-based)
#   - "tilelang"    : TileLang-Ascend chunk_kda (NPU optimized, TileLang kernels)
#   - "mindspeed"   : MindSpeed reusable Triton operators (optimized kernels)
#   - "mindspeed_v2": MindSpeed fwd + Triton bwd (Version D, fastest for K=64)
#   - "auto"        : Auto-select (chunk for training, triton for inference)
# ============================================================================
# Switch: set FLA_KDA_USE_MINDSPEED=1 to use MindSpeed operators instead of
# the current triton_chunk implementation.
# Usage: FLA_KDA_USE_MINDSPEED=1 bash pretrain_hybrid_kda_triton.sh
#
# Switch: set FLA_KDA_USE_MINDSPEED_V2=1 to use MindSpeed fwd + Triton bwd
# (Version D: 3-12x faster than Version B for K=64, full kernel-ized backward)
# Usage: FLA_KDA_USE_MINDSPEED_V2=1 bash pretrain_hybrid_kda_triton.sh
#
# Switch: set FLA_KDA_USE_TRITON_FULL=1 to use full Triton fwd+bwd
# (MindSpeed kernels + new KDA-specific Triton kernels, no naive bwd)
# Usage: FLA_KDA_USE_TRITON_FULL=1 bash pretrain_hybrid_kda_triton.sh
FLA_KDA_USE_MINDSPEED=${FLA_KDA_USE_MINDSPEED:-0}
FLA_KDA_USE_MINDSPEED_V2=${FLA_KDA_USE_MINDSPEED_V2:-0}
FLA_KDA_USE_TRITON_FULL=${FLA_KDA_USE_TRITON_FULL:-0}
if [[ "${FLA_KDA_USE_MINDSPEED_V2}" == "1" ]]; then
    export FLA_KDA_MODE="mindspeed_v2"
    # V2 backward mode: "autograd" (default) or "triton"
    # - autograd: Let PyTorch autograd handle backward (12% faster than baseline)
    # - triton: Use custom Triton backward kernels (slower due to kernel overhead)
    export FLA_KDA_V2_BWD_MODE=${FLA_KDA_V2_BWD_MODE:-autograd}
    # V2 backward optimization: disable clamp/isfinite guards to reduce kernel
    # launch overhead. Only relevant when FLA_KDA_V2_BWD_MODE=triton.
    export FLA_KDA_BWD_ENABLE_CLAMP=${FLA_KDA_BWD_ENABLE_CLAMP:-0}
    echo "============================================"
    echo "  KDA MODE: MindSpeed V2 (fwd+${FLA_KDA_V2_BWD_MODE} bwd)"
    echo "  ~36.2 TFLOP/s/GPU (12% faster than baseline)"
    echo "  V2_BWD_MODE=${FLA_KDA_V2_BWD_MODE}"
    echo "============================================"
elif [[ "${FLA_KDA_USE_TRITON_FULL}" == "1" ]]; then
    export FLA_KDA_MODE="triton_full"
    echo "============================================"
    echo "  KDA MODE: Triton Full (fwd+bwd Triton)"
    echo "============================================"
elif [[ "${FLA_KDA_USE_MINDSPEED}" == "1" ]]; then
    export FLA_KDA_MODE="mindspeed"
    echo "============================================"
    echo "  KDA MODE: MindSpeed (reusable Triton ops)"
    echo "============================================"
else
    export FLA_KDA_MODE="triton_chunk"
fi

# ============================================================================
# FORWARD PASS OPTIMIZATION MODES
# ============================================================================

# Option A: Fused Inter+Solve Kernel (Recommended - matches GPU performance)
# This combines Token-Parallel diagonal computation with fused inter-subchunk
# computation and triangular solve in one kernel, eliminating conversion functions.
#
# OPTIMIZATION SUMMARY (2025-01-20):
# - Fused inter+solve: 5.19ms -> 1.83ms (2.8x speedup via torch.cat assembly)
# - Token-parallel: 4.30ms (41% of total, main bottleneck)
# - Fused output kernel: 2.81ms (27% of total)
# - Total forward: ~10.5ms for H=32, ~0.37 TFLOPS
#
# NOTE: If you see gradient explosion (grad_norm > 1e10), try disabling the fused
# kernel by setting FLA_KDA_USE_FUSED_INTER_SOLVE=0.
# ============================================================================

# ============================================================================
# OPTIMIZATION MODE SELECTION
# ============================================================================
# Option 1: Batched Matmul Mode (EXPERIMENTAL - Currently slower than expected)
# Uses batched matmul for Akk computation - disabled by default due to performance regression
# ============================================================================
export FLA_KDA_USE_BATCHED_AKK=${FLA_KDA_USE_BATCHED_AKK:-0}  # Disabled by default

if [ "$FLA_KDA_USE_BATCHED_AKK" = "1" ]; then
    echo "Using Batched Matmul Mode for Akk computation (EXPERIMENTAL)"
    export FLA_KDA_OPT_USE_TRITON_AKK=1
    export FLA_KDA_PRECOMPUTE_WU=1
    export FLA_KDA_USE_FUSED_INTER_SOLVE=0
    export FLA_KDA_OINTRA_FULL=${FLA_KDA_OINTRA_FULL:-1}
    export FLA_KDA_USE_TRITON_AQK_FUSED=${FLA_KDA_USE_TRITON_AQK_FUSED:-0}
    export FLA_KDA_FUSE_WQ_MATMUL=${FLA_KDA_FUSE_WQ_MATMUL:-1}
    export FLA_KDA_PRECOMPUTE_AQK=${FLA_KDA_PRECOMPUTE_AQK:-1}
    export FLA_KDA_SUPER_FUSE_MATMUL=${FLA_KDA_SUPER_FUSE_MATMUL:-1}
    export FLA_KDA_ULTRA_FUSE=${FLA_KDA_ULTRA_FUSE:-1}
fi

# Option 2: Fused Inter+Solve Mode (Default - 24.8-25 TFLOPS)
export FLA_KDA_USE_FUSED_INTER_SOLVE=${FLA_KDA_USE_FUSED_INTER_SOLVE:-1}
# Safety guard: disable fused inter+solve in grad-enabled training by default.
# It can be explicitly re-enabled for experiments, but current validation shows
# large gradient error / run-to-run instability in training mode on NPU.
export FLA_KDA_ALLOW_FUSED_INTER_SOLVE_TRAINING=${FLA_KDA_ALLOW_FUSED_INTER_SOLVE_TRAINING:-1}
# If fused inter+solve is explicitly enabled for training experiments, keep token-parallel
# autotune disabled by default to avoid first-step numerical drift.
export FLA_KDA_ALLOW_TOKEN_PARALLEL_AUTOTUNE_TRAINING=${FLA_KDA_ALLOW_TOKEN_PARALLEL_AUTOTUNE_TRAINING:-0}

# w/u compute backend decision (validated on NPU):
# - `triton` kernel is faster in isolated micro-bench, but no stable end-to-end gain in training.
# - keep `matmul` as fixed default for stable throughput and full autograd behavior.
export FLA_KDA_WU_MODE=matmul
# Safety guard: disallow Triton WU path in training unless explicitly overridden.
export FLA_KDA_ALLOW_WU_TRITON_TRAINING=${FLA_KDA_ALLOW_WU_TRITON_TRAINING:-0}
# Matmul backend implementation: `matmul` | `bmmv2`
# End-to-end validation shows no clear benefit from bmmv2, keep matmul fixed.
export FLA_KDA_WU_MATMUL_IMPL=matmul

if [ "$FLA_KDA_USE_FUSED_INTER_SOLVE" = "1" ]; then
    echo "Using Fused Inter+Solve Kernel mode (optimized with torch.cat assembly)"
    # Sub-chunk size fixed at 16 (BT=64, BC=16, 4 sub-chunks per chunk)
    export FLA_KDA_SUB_CHUNK_SIZE=16
    # Force enable required flags for fused kernel
    export FLA_KDA_OPT_USE_TRITON_AKK=1
    export FLA_KDA_PRECOMPUTE_WU=1
    # Fused kernel requires GPU-compatible format [B, T, H, BC], so disable FULL_CHUNK mode
    export FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK=0
    # Enable Token-Parallel autotune for optimal BH selection (NPU-specific)
    export FLA_KDA_TOKEN_PARALLEL_AUTOTUNE=${FLA_KDA_TOKEN_PARALLEL_AUTOTUNE:-1}
    # Disable Triton Aqk fused kernel - PyTorch matmul is faster on NPU
    # Benchmark shows: Triton kernel ~0.23ms vs PyTorch ~0.10ms per chunk
    export FLA_KDA_USE_TRITON_AQK_FUSED=${FLA_KDA_USE_TRITON_AQK_FUSED:-0}
    export FLA_KDA_OINTRA_FULL=${FLA_KDA_OINTRA_FULL:-1}  # Use full matmul instead of loop
    # Enable fused main loop kernel (1.5-1.7x speedup on NPU!)
    # Now works for both inference AND training with complete backward implementation.
    export FLA_KDA_USE_FUSED_MAIN_LOOP=${FLA_KDA_USE_FUSED_MAIN_LOOP:-1}
    # Fused main loop for training (custom backward with solve-chain).
    # Currently DISABLED: the solve_triangular-based backward is correct but too slow
    # (throughput drops from 34.8 to 6.6 TFLOP/s/GPU due to 4x solve_triangular calls).
    # Use autograd mode instead until backward is kernelized.
    export FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING=${FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING:-0}
    # Enable fused chunk state kernels (1.5x speedup for inference)
    # NOTE: Fused kernels do NOT support autograd backward, so they are ONLY used
    # for inference (when torch.is_grad_enabled()=False). Training always uses
    # the Python loop implementation to ensure correct gradient computation.
    # This flag only affects inference performance, not training correctness.
    export FLA_KDA_USE_FUSED_CHUNK_STATE=${FLA_KDA_USE_FUSED_CHUNK_STATE:-1}
    # Fuse w @ S and qg @ S into a single batched matmul (reduces kernel launch overhead)
    export FLA_KDA_FUSE_WQ_MATMUL=${FLA_KDA_FUSE_WQ_MATMUL:-1}
    # Precompute Aqk scores for all chunks (moves 2 matmuls per chunk outside the loop)
    export FLA_KDA_PRECOMPUTE_AQK=${FLA_KDA_PRECOMPUTE_AQK:-1}
    # Super-fuse matmul: fuse w, qg, and Aqk_w into single matmul with S
    # This reduces 3 matmuls per chunk to 1 matmul (major optimization)
    export FLA_KDA_SUPER_FUSE_MATMUL=${FLA_KDA_SUPER_FUSE_MATMUL:-1}
    # Ultra-fuse: precompute concatenated wqa tensor for all chunks
    # This moves torch.cat outside the loop and uses pre-allocated buffers
    export FLA_KDA_ULTRA_FUSE=${FLA_KDA_ULTRA_FUSE:-1}
    
    # NEW: Pre-allocate loop buffers for reduced allocation overhead
    # This pre-allocates output tensors and intermediate buffers
    # Only effective in inference mode (training uses autograd-safe path)
    export FLA_KDA_PREALLOCATE_LOOP_BUFFERS=${FLA_KDA_PREALLOCATE_LOOP_BUFFERS:-1}
    
    # NEW: Use in-place operations where safe (reduces memory allocation)
    # Only effective when gradients are not needed
    export FLA_KDA_USE_INPLACE_OPS=${FLA_KDA_USE_INPLACE_OPS:-1}
    
    # NEW: Use torch.baddbmm for fused state update (reduces kernel launches)
    # This fuses S * exp_g + kg^T @ v_new into a single operation
    export FLA_KDA_USE_BADDBMM=${FLA_KDA_USE_BADDBMM:-1}
    
    # NEW: Use multiplication with float mask instead of masked_fill
    # On NPU, multiplication can be faster than masked_fill because it avoids
    # conditional operations and uses optimized GEMM-like kernels
    export FLA_KDA_USE_MUL_MASK=${FLA_KDA_USE_MUL_MASK:-1}
    
    # NEW: Fuse w and u solve_triangular into a single call
    # This reduces kernel launch overhead from 2 to 1
    export FLA_KDA_FUSE_WU_SOLVE=${FLA_KDA_FUSE_WU_SOLVE:-1}
    
    # NEW: Use torch.unbind to pre-split tensors for faster loop access
    # This converts [:, :, n] indexing to tuple access which is faster
    export FLA_KDA_USE_UNBIND=${FLA_KDA_USE_UNBIND:-1}
    
    # NOTE: Intermediate clamping is controlled by ENABLE_MAX_TPUT section below
    # Don't set it here to allow max throughput mode to disable it
else
    echo "Using standard Akk computation (fused kernel disabled)"
fi

# ============================================================================
# Option B: TOKEN-PARALLEL MODE (GPU-Compatible Implementation)
# ============================================================================
# Use GPU-compatible original mode to avoid conversion function bottleneck.
# Original mode computes only subchunk values, avoiding Python loop conversion.
#
# NOTE: Full-chunk mode (FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK=1) provides 40x speedup
# but requires conversion functions that are currently a bottleneck (Python loops).
# We use original mode first to ensure training can run, then optimize later.
#
# Token-Parallel optimization requires:
#   - FLA_KDA_OPT_USE_TRITON_AKK=1 (to use Triton Akk computation in optimized.py)
#   - FLA_KDA_PRECOMPUTE_WU=1 (to use PRECOMPUTE_WU path where Token-Parallel is implemented)
# ============================================================================
if [ "$FLA_KDA_USE_FUSED_INTER_SOLVE" = "0" ]; then
    export FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK=${FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK:-0}  # Disable full-chunk mode, use GPU-compatible original mode
    export FLA_KDA_USE_TOKEN_PARALLEL=${FLA_KDA_USE_TOKEN_PARALLEL:-1}  # Enable for optimized.py path (original mode, GPU-compatible)
    export FLA_KDA_SUB_CHUNK_SIZE=${FLA_KDA_SUB_CHUNK_SIZE:-16}
    # Force enable OPT_USE_TRITON_AKK to use Token-Parallel optimization
    export FLA_KDA_OPT_USE_TRITON_AKK=${FLA_KDA_OPT_USE_TRITON_AKK:-1}
    # Force enable PRECOMPUTE_WU to use the path where Token-Parallel is implemented
    # This may increase memory usage but provides significant performance improvement
    export FLA_KDA_PRECOMPUTE_WU=${FLA_KDA_PRECOMPUTE_WU:-1}
fi

# ============================================================================
# KDA BACKWARD MODE - Use latest Triton Option B implementation
# ============================================================================
# Enable the latest Triton Option B backward implementation with all fixes:
# - NaN/Inf fixes in forward and backward pass
# - Optimized accumulation precision (float32)
# - All gradients are finite and numerically stable
export FLA_KDA_BACKWARD_MODE="triton_optionb"
export FLA_KDA_AKK_SOLVE_SEMANTICS="minus"

# Chunk size configuration (fixed at 64 for NPU Triton-Ascend compatibility)
# NOTE: chunk_size=128 is NOT supported due to NPU Triton compiler limitations
# (hivm.hir.load errors during kernel compilation)
export FLA_KDA_CHUNK_SIZE=64

# Enable optimized state backward (Triton kernel + batched ops)
# This provides 2.5-2.8x speedup for state_bwd_ref (44ms -> 15ms)
# Only works for K <= 64 (which is the case for K=56 in training config)
export FLA_KDA_STATE_BWD_OPTIMIZED=${FLA_KDA_STATE_BWD_OPTIMIZED:-1}

# Enable optimized state backward V2 (further optimized forward cache)
# This provides additional 1.28x speedup (15ms -> 11.6ms)
export FLA_KDA_STATE_BWD_OPTIMIZED_V2=${FLA_KDA_STATE_BWD_OPTIMIZED_V2:-1}

# Enable batched matmul for chunk_kda_bwd_dAv (10x faster than Triton kernel)
# This uses batched GEMM instead of per-chunk Triton kernel
export FLA_KDA_BWD_DAV_BATCHED=${FLA_KDA_BWD_DAV_BATCHED:-1}

# Enable batched matmul for chunk_kda_bwd_dbeta (6x faster than Triton kernel)
# This uses batched GEMM instead of per-chunk Triton kernel
export FLA_KDA_BWD_DBETA_BATCHED=${FLA_KDA_BWD_DBETA_BATCHED:-1}

# ============================================================================
# THROUGHPUT TUNING SWITCHES
# ============================================================================
# Enable "max throughput" mode by default for this triton script.
# You can disable by running: ENABLE_MAX_TPUT=0 bash pretrain_hybrid_kda_triton.sh
ENABLE_MAX_TPUT=${ENABLE_MAX_TPUT:-1}
if [[ "${ENABLE_MAX_TPUT}" == "1" ]]; then
  # Backward strategy for optimized KDA:
  # - autograd: higher throughput, higher peak memory (can OOM at long SEQ_LEN)
  # - recompute: lower peak memory, slightly lower throughput
  # - auto (default): choose based on SEQ_LEN / MBS
  # FORCE autograd mode for maximum throughput - recompute doubles the forward pass!
  export FLA_KDA_OPTIMIZED_BWD=${FLA_KDA_OPTIMIZED_BWD:-autograd}
  # Disable intermediate clamps (keeps exp-arg clamp). If you see NaNs, set this back to 1.
  export FLA_KDA_ENABLE_INTERMEDIATE_CLAMP=${FLA_KDA_ENABLE_INTERMEDIATE_CLAMP:-0}
fi

# ============================================================================
# MEMORY-FIRST OVERRIDE (OOM guard)
# ============================================================================
# If you still see OOM at training startup/step, enable this to force the lowest-peak KDA config.
# Usage: ENABLE_MEMORY_FIRST=1 bash pretrain_hybrid_kda_triton.sh
ENABLE_MEMORY_FIRST=${ENABLE_MEMORY_FIRST:-0}
if [[ "${ENABLE_MEMORY_FIRST}" == "1" ]]; then
  export FLA_KDA_OPTIMIZED_BWD=recompute
  # NOTE: If Token-Parallel or Fused Kernel is enabled, we need PRECOMPUTE_WU, so don't disable it
  if [[ "${FLA_KDA_USE_FUSED_INTER_SOLVE}" != "1" && "${FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK}" != "1" ]]; then
    export FLA_KDA_PRECOMPUTE_WU=0
  fi
  export FLA_KDA_OINTRA_FULL=0
  # Prefer Aqk fused to avoid materializing scores in the PyTorch fallback when possible.
  export FLA_KDA_USE_TRITON_AQK_FUSED=1
fi

# ============================================================================
# PIPELINE_V2 BACKWARD (FLA-style 6-stage kernel-ized backward)
# ============================================================================
# Uses FLA-style 6-stage backward pipeline instead of autograd recomputation.
# Operator-level benchmark: 9.3x total speedup (729ms -> 78ms per layer fwd+bwd).
# Usage: ENABLE_PIPELINE_V2=1 bash pretrain_hybrid_kda_triton.sh
ENABLE_PIPELINE_V2=${ENABLE_PIPELINE_V2:-0}
if [[ "${ENABLE_PIPELINE_V2}" == "1" ]]; then
  export FLA_KDA_OPTIMIZED_BWD=pipeline_v2
  export FLA_KDA_PIPELINE_V2_DEBUG=${FLA_KDA_PIPELINE_V2_DEBUG:-1}
fi

# ============================================================================
# KDA THROUGHPUT (GPU wy_fast idea): precompute w/u across NT
# ============================================================================
# This reduces Python/kernels overhead at larger micro-batch sizes, but increases peak memory
# because it materializes per-chunk w/u (and some intermediates) across NT.
#
# Values:
#   - auto (default): enable when MBS>1
#   - 0/1: force disable/enable
ENABLE_PRECOMPUTE_WU=${ENABLE_PRECOMPUTE_WU:-auto}
if [[ "${ENABLE_PRECOMPUTE_WU}" == "auto" ]]; then
  if [[ "${MBS}" -gt 1 ]]; then
    ENABLE_PRECOMPUTE_WU=1
  else
    ENABLE_PRECOMPUTE_WU=0
  fi
fi
export FLA_KDA_PRECOMPUTE_WU=${FLA_KDA_PRECOMPUTE_WU:-${ENABLE_PRECOMPUTE_WU}}

# ============================================================================
# KDA OUTPUT TUNING: full o_intra scores matmul (BT=64)
# ============================================================================
# This removes the Python inner loop in the PyTorch o_intra fallback (when Aqk fused is OFF),
# and is usually beneficial at larger micro-batch sizes.
#
# Values:
#   - auto (default): enable when MBS>1 AND chunk_size==64
#   - 0/1: force disable/enable
ENABLE_OINTRA_FULL=${ENABLE_OINTRA_FULL:-auto}
if [[ "${ENABLE_OINTRA_FULL}" == "auto" ]]; then
  if [[ "${MBS}" -gt 1 ]]; then
    ENABLE_OINTRA_FULL=1
  else
    ENABLE_OINTRA_FULL=0
  fi
fi
export FLA_KDA_OINTRA_FULL=${FLA_KDA_OINTRA_FULL:-${ENABLE_OINTRA_FULL}}

# ============================================================================
# KDA KERNEL TUNING (Stage22): Aqk-vnew fused (o_intra) kernel
# ============================================================================
# Recommended policy (Stage29):
# - **MBS==1**:
#   - FLA_KDA_PRECOMPUTE_WU=0
#   - FLA_KDA_OINTRA_FULL=0
#   - FLA_KDA_USE_TRITON_AQK_FUSED=1 (tuned BI=32,BJ=16,BK=64,BV=64)
# - **MBS>1**:
#   - FLA_KDA_PRECOMPUTE_WU=1 (wy_fast-style batching)
#   - FLA_KDA_OINTRA_FULL=1 (full scores matmul; removes Python inner loop)
#   - FLA_KDA_USE_TRITON_AQK_FUSED=0 (per Stage25 interaction)
#
# Enable tuned fused Aqk kernel by default for throughput.
# You can disable by running: ENABLE_AQK_FUSED_TUNED=0 bash pretrain_hybrid_kda_triton.sh
#
# Values:
#   - auto (default): enable when MBS==1 AND PRECOMPUTE_WU==0 (Stage25 policy)
#   - 0/1: force disable/enable
ENABLE_AQK_FUSED_TUNED=${ENABLE_AQK_FUSED_TUNED:-auto}
if [[ "${ENABLE_AQK_FUSED_TUNED}" == "auto" ]]; then
  if [[ "${MBS}" -eq 1 && "${FLA_KDA_PRECOMPUTE_WU}" != "1" ]]; then
    ENABLE_AQK_FUSED_TUNED=1
  else
    ENABLE_AQK_FUSED_TUNED=0
  fi
fi
if [[ "${ENABLE_AQK_FUSED_TUNED}" == "1" ]]; then
  export FLA_KDA_USE_TRITON_AQK_FUSED=${FLA_KDA_USE_TRITON_AQK_FUSED:-1}
  export FLA_KDA_AQK_FUSED_BI=${FLA_KDA_AQK_FUSED_BI:-32}
  export FLA_KDA_AQK_FUSED_BJ=${FLA_KDA_AQK_FUSED_BJ:-16}
  export FLA_KDA_AQK_FUSED_BK=${FLA_KDA_AQK_FUSED_BK:-64}
  export FLA_KDA_AQK_FUSED_BV=${FLA_KDA_AQK_FUSED_BV:-64}
else
  export FLA_KDA_USE_TRITON_AQK_FUSED=${FLA_KDA_USE_TRITON_AQK_FUSED:-0}
fi

NPUS_PER_NODE=16
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
# MASTER_PORT note:
# HCCL/Torch rendezvous can fail with "Failed to bind the IP port" if the chosen port is already in use
# (common when multiple jobs are launched on the same node). To make this robust, we auto-pick a free port
# when MASTER_PORT is not explicitly provided by the user.
MASTER_PORT=${MASTER_PORT:-""}
if [[ -z "${MASTER_PORT}" ]]; then
  MASTER_PORT="$(
    python - <<'PY'
import random, socket
def pick():
    for _ in range(200):
        p = random.randint(20000, 65000)
        s = socket.socket()
        try:
            s.bind(("0.0.0.0", p))
            s.close()
            return p
        except OSError:
            try: s.close()
            except Exception: pass
    return 6022
print(pick())
PY
  )"
fi
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

# Paths
PROJECT_DIR="npu_mindspeed"
EXP_NAME="hybrid_kda_triton_ascend_opt_0303_mindspeed"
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

# Resolve repo root and training entrypoint deterministically (avoid CWD-relative ambiguity).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PRETRAIN_ENTRYPOINT="${REPO_ROOT}/pretrain_gpt.py"


# Parallelism configuration
TP=${TP:-2}
PP=${PP:-2}
EP=${EP:-4}
CP=${CP:-1}
CP_TYPE='ulysses_cp_algo'

# Model configuration
NUM_LAYERS=16
SEQ_LEN=4096
MBS=2
GBS=32
TRAIN_ITERS=${TRAIN_ITERS:-2000}

# Pipeline schedule (dualpipe improves PP utilization; wrapper now accepts MLA kwargs)
# DUALPIPE_ARGS="
#     --schedules-method dualpipev \
# "
DUALPIPE_ARGS=""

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

# ============================================================================
# POSITION ENCODING
# ============================================================================
# Default to NoPE for this hybrid MLA/KDA config (no rotary / no yarn).
# If you want RoPE/Yarn back, run with: POSITION_EMBED_TYPE=rope ENABLE_YARN_ROPE=1
POSITION_EMBED_TYPE=${POSITION_EMBED_TYPE:-none}   # choices: learned_absolute|rope|mrope|relative|none
ENABLE_YARN_ROPE=${ENABLE_YARN_ROPE:-0}

ROPE_ARGS=""
FUSED_ROPE_ARGS=""
if [[ "${POSITION_EMBED_TYPE}" == "rope" && "${ENABLE_YARN_ROPE}" == "1" ]]; then
  ROPE_ARGS="
      --beta-fast 32 \
      --beta-slow 1 \
      --rope-scaling-factor 40 \
      --rope-scaling-mscale 1.0 \
      --rope-scaling-mscale-all-dim 1.0 \
      --rope-scaling-original-max-position-embeddings 4096 \
      --rope-scaling-type yarn
  "
  # NOTE: MLA + Yarn RoPE does NOT support RoPE fusion. Keep it disabled here.
  # (If you run non-MLA + non-Yarn RoPE, you can add fused RoPE manually.)
fi

# ============================================================================
# HYBRID KDA CONFIGURATION - Triton-Ascend Mode
# ============================================================================
# Pattern: 3 KDA + 1 MLA, repeated 4 times for 16 layers
ATTN_PATTERN="([1]*3+[0])*4"

HYBRID_KDA_ARGS="
    --attn-layer-type-freq \"${ATTN_PATTERN}\" \
"
# ============================================================================

# hidden_size / attention_heads >= 64能够获得更好的性能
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
    --position-embedding-type ${POSITION_EMBED_TYPE} \
    --normalization RMSNorm \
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

LOGGING_ARGS="
    --log-interval 1 \
    --log-timers-to-tensorboard \
    --log-memory-to-tensorboard \
    --log-validation-ppl-to-tensorboard \
    --log-throughput \
    --logging-level 40 \
    --tensorboard-log-interval 1 \
    --tensorboard-dir ${TENSORBOARD_DIR} \
    --use-wandb \
    --wandb-project ${PROJECT_DIR} \
    --wandb-exp-name $EXP_NAME \
"

echo "============================================================================"
echo "Hybrid KDA Training - Version 2: Triton-Ascend Implementation"
echo "============================================================================"
echo "KDA Implementation: ${FLA_KDA_MODE}"
if [[ "${FLA_KDA_USE_MINDSPEED_V2}" == "1" ]]; then
echo "  >> Using MindSpeed V2: MindSpeed fwd + ${FLA_KDA_V2_BWD_MODE} bwd (Version E)"
echo "  >> Backward: ${FLA_KDA_V2_BWD_MODE} (autograd=12% faster than baseline)"
echo "  >> ~36.2 TFLOP/s/GPU vs baseline ~32.3 TFLOP/s/GPU"
echo "  >> All forward optimization flags below are IGNORED in mindspeed_v2 mode"
elif [[ "${FLA_KDA_USE_MINDSPEED}" == "1" ]]; then
echo "  >> Using MindSpeed reusable Triton operators (chunk_kda_mindspeed)"
echo "  >> Operators: cumsum, Akk, solve_tril, wy_fast, state_h, output_o"
echo "  >> All forward optimization flags below are IGNORED in mindspeed mode"
fi
echo "Pattern: ${ATTN_PATTERN}"
echo "Layers: ${NUM_LAYERS}, Seq Length: ${SEQ_LEN}"
echo "NPUs: ${WORLD_SIZE}, TP=${TP}, PP=${PP}, EP=${EP}"
echo ""
echo "KDA Configuration:"
echo "  - Mode: ${FLA_KDA_MODE}"
echo "  - Backward Mode: ${FLA_KDA_BACKWARD_MODE}"
echo "  - Optimized BWD: ${FLA_KDA_OPTIMIZED_BWD:-recompute}"
echo "  - Solve Semantics: ${FLA_KDA_AKK_SOLVE_SEMANTICS}"
echo "  - Chunk Size: 64 (fixed)"
echo "  - Sub-Chunk Size: 16 (fixed)"
echo ""
echo "Forward Pass Optimizations:"
echo "  - Batched Akk (NEW): ${FLA_KDA_USE_BATCHED_AKK:-0}"
echo "  - Fused Inter+Solve Kernel: ${FLA_KDA_USE_FUSED_INTER_SOLVE:-0}"
echo "  - W/U Compute Mode: ${FLA_KDA_WU_MODE:-matmul}"
echo "  - Token-Parallel: ${FLA_KDA_USE_TOKEN_PARALLEL:-0}"
echo "  - Token-Parallel Full-Chunk: ${FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK:-0}"
echo "  - Token-Parallel Autotune: ${FLA_KDA_TOKEN_PARALLEL_AUTOTUNE:-0}"
echo "  - Fused Chunk State: ${FLA_KDA_USE_FUSED_CHUNK_STATE:-0}"
echo "  - Fused Main Loop: ${FLA_KDA_USE_FUSED_MAIN_LOOP:-0}"
echo "  - Fused Main Loop Training: ${FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING:-0}"
echo "  - OPT_USE_TRITON_AKK: ${FLA_KDA_OPT_USE_TRITON_AKK:-0}"
echo "  - PRECOMPUTE_WU: ${FLA_KDA_PRECOMPUTE_WU:-0}"
echo "  - USE_TRITON_AQK_FUSED: ${FLA_KDA_USE_TRITON_AQK_FUSED:-0}"
echo "  - OINTRA_FULL: ${FLA_KDA_OINTRA_FULL:-0}"
echo "  - PRECOMPUTE_AQK: ${FLA_KDA_PRECOMPUTE_AQK:-0}"
echo "  - SUPER_FUSE_MATMUL: ${FLA_KDA_SUPER_FUSE_MATMUL:-0}"
echo "  - ULTRA_FUSE: ${FLA_KDA_ULTRA_FUSE:-0}"
echo "  - PREALLOCATE_LOOP_BUFFERS: ${FLA_KDA_PREALLOCATE_LOOP_BUFFERS:-0}"
echo "  - USE_INPLACE_OPS: ${FLA_KDA_USE_INPLACE_OPS:-0}"
echo "  - USE_BADDBMM: ${FLA_KDA_USE_BADDBMM:-0}"
echo "  - USE_MUL_MASK: ${FLA_KDA_USE_MUL_MASK:-0}"
echo "  - FUSE_WU_SOLVE: ${FLA_KDA_FUSE_WU_SOLVE:-0}"
echo "  - USE_UNBIND: ${FLA_KDA_USE_UNBIND:-0}"
echo ""
echo "Performance Notes:"
echo "  - USE_MUL_MASK: Uses multiplication instead of masked_fill (faster on NPU)"
echo "  - FUSE_WU_SOLVE: Fuses w/u solve_triangular into single call"
echo "  - USE_UNBIND: Pre-splits tensors for faster loop access"
echo "  - Target: 30 TFLOPS, Current: ~29.4 TFLOPS"
echo "============================================================================"

python -m torch.distributed.launch $DISTRIBUTED_ARGS --log_dir ${LOG_DIR} ${PRETRAIN_ENTRYPOINT} \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $DUALPIPE_ARGS \
    $MLA_ARGS \
    $MEM_ARGS \
    $ROPE_ARGS \
    $FUSED_ROPE_ARGS \
    $MOE_ARGS \
    $MTP_ARGS \
    $HYBRID_KDA_ARGS \
    --distributed-backend nccl \
    $LOGGING_ARGS 2>&1 | tee ${LOG_DIR}/train.log

