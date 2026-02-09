# KDA 显存占用分析：为什么比标准 Attention 占用更多显存

## 概述

虽然 KDA (Kimi Delta Attention) 在计算上是线性复杂度（O(n)），但在显存占用上比标准 Attention 更高。这是因为 KDA 需要存储额外的状态和中间张量。

## 标准 Attention 的显存占用

标准 Attention (如 Flash Attention) 的显存占用主要包括：

1. **输入张量**: `q`, `k`, `v` - 形状 `[B, T, H, D]`
2. **输出张量**: `o` - 形状 `[B, T, H, D]`
3. **中间激活**: Flash Attention 通过分块计算，峰值显存约为 `O(B * H * block_size * D)`

**总显存**: 约 `O(B * T * H * D)` (通过分块可以降低峰值)

## KDA 的显存占用

从 `naive_chunk_kda` 实现分析，KDA 需要存储以下额外张量：

### 1. **状态张量 S** (最关键)
```python
S = k.new_zeros(B, H, K, V)  # 形状: [B, H, K, V]
```
- **大小**: `B * H * K * V * 4 bytes` (float32)
- **作用**: 存储累积的状态信息，用于递归式更新
- **生命周期**: 在整个序列处理过程中保持存在
- **示例**: 对于 `B=1, H=128, K=64, V=128`，约 **4 MB**

### 2. **注意力矩阵 A** (每个 chunk)
```python
A = torch.zeros(*q.shape[:-1], BT, dtype=torch.float, device=q.device)  # [B, H, NT, BT, BT]
A_chunk = torch.zeros(B, H, BT, BT, dtype=torch.float, device=q.device)  # 每个 chunk
```
- **大小**: `B * H * BT * BT * 4 bytes` (每个 chunk)
- **作用**: 计算 chunk 内的注意力权重
- **生命周期**: 每个 chunk 计算时存在
- **示例**: 对于 `B=1, H=128, BT=64`，每个 chunk 约 **2 MB**

### 3. **累积和 g_cumsum**
```python
g = g.cumsum(-2)  # 形状: [B, H, NT, BT, K]
```
- **大小**: `B * H * NT * BT * K * 4 bytes`
- **作用**: 存储 gate 的累积和，用于计算注意力权重
- **生命周期**: 整个前向传播过程
- **示例**: 对于 `B=1, H=128, T=4096, BT=64, K=64`，约 **8 MB**

### 4. **中间张量 w 和 u**
```python
w = A @ (g.exp() * k)  # 形状: [B, H, NT, BT, K]
u = A @ v              # 形状: [B, H, NT, BT, V]
```
- **大小**: `B * H * NT * BT * (K + V) * 4 bytes`
- **作用**: 用于计算 delta 更新
- **生命周期**: 整个前向传播过程
- **示例**: 对于 `B=1, H=128, T=4096, BT=64, K=64, V=128`，约 **12 MB**

### 5. **临时张量 v_i**
```python
v_i = u_i - w_i @ S  # 形状: [B, H, BT, V]
```
- **大小**: `B * H * BT * V * 4 bytes` (每个 chunk)
- **作用**: 计算 delta 后的 value
- **生命周期**: 每个 chunk 计算时

### 6. **克隆操作**
```python
A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :, :i].clone()).sum(-2)
```
- **影响**: 创建额外的临时副本，增加峰值显存

## 显存占用对比

### 标准 Attention (Flash Attention)
```
峰值显存 ≈ O(B * H * block_size * D)
通过分块，可以控制在较小范围内
```

### KDA (Chunk Mode)
```
基础张量: O(B * T * H * D)  (q, k, v, o)
状态张量: O(B * H * K * V)  (S，持续存在)
累积和:   O(B * H * T * K)  (g_cumsum)
中间矩阵: O(B * H * BT * BT) (A_chunk，每个chunk)
中间张量: O(B * H * T * (K+V)) (w, u)
----------------------------------------
总计: ≈ O(B * T * H * (D + K + V)) + O(B * H * K * V)
```

## 具体数值示例

假设配置：
- `B = 1` (micro batch size)
- `T = 4096` (sequence length)
- `H = 128` (num heads)
- `K = 64` (key dim)
- `V = 128` (value dim)
- `BT = 64` (chunk size)
- `NT = 64` (num chunks)

### 标准 Attention
```
输入: 1 * 4096 * 128 * 64 * 4 = 134 MB (q, k, v)
输出: 1 * 4096 * 128 * 128 * 4 = 268 MB (o)
峰值: ~400 MB (通过分块优化)
```

### KDA
```
基础张量:
  q, k, v: 1 * 4096 * 128 * 64 * 4 = 134 MB
  o: 1 * 4096 * 128 * 128 * 4 = 268 MB

状态张量:
  S: 1 * 128 * 64 * 128 * 4 = 4 MB

累积和:
  g_cumsum: 1 * 128 * 64 * 64 * 64 * 4 = 8 MB

中间矩阵 (每个chunk):
  A_chunk: 1 * 128 * 64 * 64 * 4 = 2 MB (峰值)

中间张量:
  w: 1 * 128 * 64 * 64 * 64 * 4 = 8 MB
  u: 1 * 128 * 64 * 64 * 128 * 4 = 16 MB

临时张量:
  v_i: 1 * 128 * 64 * 128 * 4 = 4 MB (每个chunk)

总计: ~450-500 MB (峰值可能更高)
```

## 为什么 KDA 显存占用更高？

1. **状态累积**: KDA 需要维护状态张量 `S`，这是递归式的，必须保持在整个序列处理过程中
2. **中间矩阵**: 每个 chunk 需要计算完整的注意力矩阵 `A_chunk`，虽然可以分块，但仍需要存储
3. **累积和**: 需要存储 `g` 的累积和，增加了额外的显存开销
4. **Delta 计算**: 需要额外的中间张量 `w` 和 `u` 来计算 delta 更新
5. **克隆操作**: 在计算过程中有多个 `.clone()` 操作，创建临时副本

## 优化建议

1. **减少 chunk size**: 较小的 `chunk_size` 可以减少 `A_chunk` 的大小
2. **使用梯度检查点**: 通过 recompute 减少激活值存储
3. **混合精度**: 使用 bf16/fp16 可以减少显存占用
4. **状态压缩**: 如果可能，压缩状态张量 `S` 的表示
5. **延迟计算**: 某些中间张量可以延迟计算，减少峰值显存

## 总结

虽然 KDA 在计算复杂度上是线性的（O(n)），但由于需要存储状态和多个中间张量，其显存占用比标准 Attention 高约 **20-30%**。这是为了获得线性复杂度而付出的代价。

