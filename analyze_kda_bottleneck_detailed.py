#!/usr/bin/env python
"""深入分析 KDA 的时间分布"""
import os
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"

import sys
sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")
sys.path.insert(0, "/sharedata/sy/code/flash-linear-attention")

import torch
import torch_npu
import time

torch.npu.set_device("npu:0")

B, T, H, D = 2, 2048, 16, 128
chunk_size = 64
NT = T // chunk_size
dtype = torch.bfloat16

print("=" * 70)
print("KDA 时间分布分析")
print("=" * 70)

# 1. 测试单个 matmul 的性能
print("\n1. 单个 matmul 性能测试 (bf16)")
print("-" * 50)

a = torch.randn(B*H, D, chunk_size, device="npu:0", dtype=dtype)
b = torch.randn(B*H, chunk_size, D, device="npu:0", dtype=dtype)

for _ in range(5):
    _ = torch.bmm(a, b)
torch.npu.synchronize()

times = []
for _ in range(20):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    _ = torch.bmm(a, b)
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

bmm_time = sum(times) / len(times)
bmm_flops = 2 * B * H * D * chunk_size * D
bmm_tflops = bmm_flops / (bmm_time / 1000) / 1e12
print(f"Single bmm [B*H, {D}, {chunk_size}] @ [B*H, {chunk_size}, {D}]:")
print(f"  Time: {bmm_time:.4f} ms")
print(f"  FLOPs: {bmm_flops / 1e6:.2f} MFLOPs")
print(f"  Achieved: {bmm_tflops:.2f} TFLOP/s")

# 2. 测试 solve_triangular 性能 (float32)
print("\n2. solve_triangular 性能测试 (float32)")
print("-" * 50)

M = torch.randn(B*H*NT, chunk_size, chunk_size, device="npu:0", dtype=torch.float32)
M = torch.tril(M)
rhs = torch.randn(B*H*NT, chunk_size, D, device="npu:0", dtype=torch.float32)

for _ in range(3):
    _ = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
torch.npu.synchronize()

times = []
for _ in range(10):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    _ = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

solve_time = sum(times) / len(times)
print(f"solve_triangular [B*H*NT, {chunk_size}, {chunk_size}] \\ [B*H*NT, {chunk_size}, {D}]:")
print(f"  Time: {solve_time:.4f} ms")
print(f"  Shape: M=[{B*H*NT}, {chunk_size}, {chunk_size}], rhs=[{B*H*NT}, {chunk_size}, {D}]")

# 3. 测试 NPU kernel launch 开销
print("\n3. NPU kernel launch 开销测试")
print("-" * 50)

a_small = torch.randn(1, 1, device="npu:0", dtype=dtype)
b_small = torch.randn(1, 1, device="npu:0", dtype=dtype)

for _ in range(10):
    _ = a_small + b_small
torch.npu.synchronize()

times = []
for _ in range(100):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    _ = a_small + b_small
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

launch_time = sum(times) / len(times)
print(f"Single kernel launch overhead: {launch_time:.4f} ms")

# 4. 估算 KDA 中的 kernel 数量
print("\n4. KDA kernel 数量估算")
print("-" * 50)

ops_per_chunk = 15
total_ops = ops_per_chunk * NT
print(f"Estimated ops per chunk: {ops_per_chunk}")
print(f"Total ops for {NT} chunks: {total_ops}")
print(f"Estimated kernel launch overhead: {launch_time * total_ops:.2f} ms")

# 5. 测试 KDA 实际时间
print("\n5. KDA 实际时间")
print("-" * 50)

q = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
k = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
v = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
g = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
beta = torch.rand(B, T, H, device="npu:0", dtype=dtype).sigmoid()

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

for _ in range(2):
    _ = chunk_kda_optimized(q, k, v, g, beta, scale=D**-0.5, chunk_size=chunk_size)
torch.npu.synchronize()

times = []
for _ in range(5):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    _ = chunk_kda_optimized(q, k, v, g, beta, scale=D**-0.5, chunk_size=chunk_size)
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

kda_time = sum(times) / len(times)
print(f"KDA total time: {kda_time:.2f} ms")

# 6. 对比 NPU FA
print("\n6. NPU FA comparison")
print("-" * 50)

q_fa = torch.randn(B, H, T, D, device="npu:0", dtype=dtype)
k_fa = torch.randn(B, H, T, D, device="npu:0", dtype=dtype)
v_fa = torch.randn(B, H, T, D, device="npu:0", dtype=dtype)

for _ in range(3):
    _ = torch_npu.npu_fusion_attention(
        q_fa, k_fa, v_fa, H, 'BNSD',
        pse=None, padding_mask=None, atten_mask=None,
        scale=D ** -0.5, pre_tockens=65536, next_tockens=0,
        keep_prob=1.0, inner_precise=0, sparse_mode=0
    )[0]
torch.npu.synchronize()

times = []
for _ in range(10):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    _ = torch_npu.npu_fusion_attention(
        q_fa, k_fa, v_fa, H, 'BNSD',
        pse=None, padding_mask=None, atten_mask=None,
        scale=D ** -0.5, pre_tockens=65536, next_tockens=0,
        keep_prob=1.0, inner_precise=0, sparse_mode=0
    )[0]
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

fa_time = sum(times) / len(times)
print(f"NPU FA time: {fa_time:.3f} ms")
print(f"KDA/FA ratio: {kda_time / fa_time:.1f}x")

# 7. 总结
print("\n" + "=" * 70)
print("Summary: Why KDA is slow")
print("=" * 70)
print(f"""
1. solve_triangular overhead: {solve_time:.2f} ms
   - KDA-specific operation, FA doesn't have this
   - Requires float32 precision, adds type conversion overhead
   
2. Kernel launch overhead: ~{launch_time * total_ops:.1f} ms (estimated)
   - KDA has {total_ops} independent kernel calls
   - NPU FA is a single fused kernel
   
3. Python loop overhead:
   - KDA has {NT} Python loop iterations
   - Each iteration has Python interpreter overhead
   
4. Memory bandwidth:
   - KDA needs multiple reads/writes of intermediate results
   - NPU FA completes all computation in HBM

Key difference:
- NPU FA: Single highly optimized NPU native kernel
- KDA Triton: Multiple small kernels + Python loop + solve_triangular

Optimization directions:
1. Fuse entire KDA into single NPU kernel (like NPU FA)
2. Replace solve_triangular with Neumann series
3. Reduce kernel launch count
4. Use NPU native API instead of Triton
""")
