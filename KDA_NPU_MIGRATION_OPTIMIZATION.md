# KDA NPU 迁移优化分析

基于 `triton-ascend/docs/sources/programming-guide/migration.md` 的迁移指南分析。

## 迁移指南关键点

### 1. coreDim 限制
- NPU `coreDim` 不能超过 65535 (UINT16_MAX)
- 解决方案1: 设置 `TRITON_ALL_BLOCKS_PARALLEL=1`
- 解决方案2: 增大 BLOCK_SIZE 减少 grid 大小

### 2. UB 空间溢出
- NPU UB 缓存容量有限 (~192KB)
- 解决方案: 引入 BLOCK_SIZE_SUB 参数，将大块细分处理

### 3. 分块处理模式
```python
# 优化模式: 大 BLOCK_SIZE + 内部 SUB_BLOCK 循环
for sub_block_idx in range(num_sub_blocks):
    # 分批加载和处理数据
    ...
```

---

## 当前 KDA 实现分析

### Grid 配置检查

1. **Token-Parallel Kernel** (`intra_token_parallel.py`):
   - Grid: `(B * T, cdiv(H, BH))`
   - 已有 grid 限制检查: `if grid[0] * grid[1] >= 65535`
   - 动态调整 BH 来控制 grid 大小 ✅

2. **Backward Kernels** (`bwd.py`):
   - Grid: `(NT, B * H)` 或 `(NT, B * H, NK)`
   - 对于 B=2, T=2048, H=8, NT=32: grid = 32 * 16 = 512 ✅ (远小于 65535)

3. **Fused Main Loop** (`fused_main_loop.py`):
   - Grid: `(B * H, cdiv(V, BV))`
   - 对于 B=2, H=8, V=128, BV=64: grid = 16 * 2 = 32 ✅

### 潜在问题

**当前 KDA 的主要问题不是 coreDim 超限，而是:**

1. **Kernel 数量过多**: ~500 次 kernel launch
2. **Python 循环开销**: 32 次迭代
3. **小 kernel 效率低**: 每个 kernel 处理数据量小

---

## 优化建议

### 方案1: 应用分块处理模式 (来自迁移指南)

当前 KDA 的 chunk_size=64，sub_chunk_size=16。可以尝试:

```python
# 增大 BLOCK_SIZE 减少 kernel 数量
MAIN_BLOCK_SIZE = 256  # 4x 当前 chunk_size
SUB_BLOCK_SIZE = 64    # 当前 chunk_size

# 在 kernel 内部循环处理
for sub_block_idx in range(4):
    # 处理 64 个 token
    ...
```

**预期收益**: 减少 4x kernel launch

### 方案2: 设置 TRITON_ALL_BLOCKS_PARALLEL=1

```bash
export TRITON_ALL_BLOCKS_PARALLEL=1
```

这可能允许更大的 grid 配置，提高并行度。

### 方案3: 融合多个 chunk 到单个 kernel

当前每个 chunk 需要多个 kernel:
- Akk 计算
- solve_triangular
- o_intra 计算
- state 更新

可以尝试将多个 chunk 的计算融合到单个 kernel:

```python
@triton.jit
def fused_multi_chunk_kernel(..., NUM_CHUNKS: tl.constexpr):
    """处理 NUM_CHUNKS 个 chunk 在单个 kernel 中"""
    for chunk_idx in range(NUM_CHUNKS):
        # 计算 Akk
        # 计算 o_intra
        # 更新 state (需要同步)
```

**挑战**: state 更新需要跨 chunk 同步

### 方案4: 使用 NPU 原生算子

最有效的优化是使用 NPU 原生算子替代 Triton kernel:

```python
# 类似 npu_fusion_attention 的 KDA 原生实现
torch_npu.npu_kda_attention(q, k, v, g, beta, ...)
```

这需要华为提供 NPU 原生 KDA 算子支持。

---

## 立即可尝试的优化

### 1. 设置环境变量
```bash
export TRITON_ALL_BLOCKS_PARALLEL=1
```

### 2. 增大 chunk_size (如果 UB 允许)
```bash
# 当前: chunk_size=64
# 尝试: chunk_size=128 (之前报错，可能需要调整 sub_chunk_size)
export FLA_KDA_CHUNK_SIZE=128
export FLA_KDA_SUB_CHUNK_SIZE=32  # 增大 sub_chunk_size
```

### 3. 减少 kernel launch 的 Python 开销
```python
# 使用 torch.compile 编译主循环
@torch.compile
def _chunk_loop(q5, k5, v5, g5, b5, S, ...):
    for n in range(NT):
        ...
```

---

## 测试脚本

```python
import os
import torch
import torch_npu

# 设置优化环境变量
os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"

# 测试 KDA 性能
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized

# ... 运行基准测试
```
