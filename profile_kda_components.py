#!/usr/bin/env python
"""Profile KDA components timing"""
import os
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_TOKEN_PARALLEL_AUTOTUNE"] = "1"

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
print("KDA Component Timing")
print("=" * 70)
print(f"Config: B={B}, T={T}, H={H}, D={D}, chunk_size={chunk_size}")
print()

q = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
k = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
v = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
g = torch.randn(B, T, H, D, device="npu:0", dtype=dtype)
beta = torch.rand(B, T, H, device="npu:0", dtype=dtype).sigmoid()

# 1. Full KDA
print("1. Full KDA forward")
print("-" * 50)

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

# Warmup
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
print(f"Time: {kda_time:.2f} ms")

# 2. NPU FA
print("\n2. NPU Flash Attention")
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
print(f"Time: {fa_time:.3f} ms")

# 3. 测试单个 matmul 性能
print("\n3. Single matmul performance")
print("-" * 50)

# 模拟 KDA 中最大的 matmul: [B*H, BT, K] @ [B*H, K, V]
a = torch.randn(B*H*NT, chunk_size, D, device="npu:0", dtype=dtype)
b = torch.randn(B*H*NT, D, D, device="npu:0", dtype=dtype)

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
bmm_flops = 2 * B * H * NT * chunk_size * D * D
bmm_tflops = bmm_flops / (bmm_time / 1000) / 1e12
print(f"bmm [{B*H*NT}, {chunk_size}, {D}] @ [{B*H*NT}, {D}, {D}]:")
print(f"  Time: {bmm_time:.4f} ms")
print(f"  FLOPs: {bmm_flops / 1e9:.2f} GFLOPs")
print(f"  Achieved: {bmm_tflops:.2f} TFLOP/s")

# 4. 测试 kernel launch 开销
print("\n4. Kernel launch overhead")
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
print(f"Single kernel launch: {launch_time:.4f} ms")

# 5. 总结
print("\n" + "=" * 70)
print("Summary")
print("=" * 70)
print(f"KDA time: {kda_time:.2f} ms")
print(f"NPU FA time: {fa_time:.3f} ms")
print(f"KDA/FA ratio: {kda_time/fa_time:.1f}x")
print()
print("Key bottlenecks in KDA:")
print(f"1. Many small kernel launches (estimated {launch_time * 500:.1f} ms for ~500 ops)")
print(f"2. Python loop overhead ({NT} iterations)")
print(f"3. Memory bandwidth (multiple intermediate tensors)")
print()
print("Why NPU FA is fast:")
print("1. Single fused kernel - no launch overhead")
print("2. Tiled computation in HBM - minimal memory traffic")
print("3. Highly optimized NPU native implementation")
print()
print("To match NPU FA performance, KDA needs:")
print("1. Single fused NPU kernel (like npu_fusion_attention)")
print("2. Or significantly reduce kernel count via aggressive fusion")
