#!/usr/bin/env python
"""Profile KDA to find bottlenecks."""

import os
import time

# Set KDA environment variables
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"

import torch
import torch_npu

import sys
sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized


def profile_solve_triangular():
    """Profile solve_triangular performance."""
    device = 'npu:0'
    torch.npu.set_device(device)
    
    print("Profile: torch.linalg.solve_triangular")
    print("=" * 60)
    
    # Typical KDA parameters
    B, H, NT = 2, 16, 32  # batch=2, heads=16, chunks=32
    BT = 64  # chunk size
    K = 128  # head dim
    
    # Create test tensors
    M = torch.randn(B * H * NT, BT, BT, device=device, dtype=torch.float32)
    M = torch.tril(M)  # Lower triangular
    M.diagonal(dim1=-2, dim2=-1).fill_(1.0)  # Unit diagonal
    
    rhs = torch.randn(B * H * NT, BT, K, device=device, dtype=torch.float32)
    
    # Warmup
    for _ in range(3):
        _ = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    torch.npu.synchronize()
    
    # Benchmark
    num_runs = 10
    torch.npu.synchronize()
    start = time.time()
    for _ in range(num_runs):
        _ = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    torch.npu.synchronize()
    elapsed = (time.time() - start) / num_runs * 1000
    
    print(f"  Shape: M={M.shape}, rhs={rhs.shape}")
    print(f"  Time: {elapsed:.2f} ms")
    
    # Compare with batched matmul (just for reference)
    torch.npu.synchronize()
    start = time.time()
    for _ in range(num_runs):
        _ = torch.bmm(M, rhs)
    torch.npu.synchronize()
    elapsed_matmul = (time.time() - start) / num_runs * 1000
    print(f"  Matmul (for reference): {elapsed_matmul:.2f} ms")
    print()


def profile_kda_forward():
    """Profile KDA forward pass."""
    device = 'npu:0'
    torch.npu.set_device(device)
    
    print("Profile: KDA Forward Pass")
    print("=" * 60)
    
    B, T, H, K = 2, 2048, 16, 128
    
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    g = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=torch.bfloat16).sigmoid()
    
    print(f"  Shape: B={B}, T={T}, H={H}, K={K}")
    
    # Warmup
    for _ in range(2):
        with torch.no_grad():
            _, _ = chunk_kda_optimized(q, k, v, g, beta)
    torch.npu.synchronize()
    
    # Benchmark
    num_runs = 5
    torch.npu.synchronize()
    start = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _, _ = chunk_kda_optimized(q, k, v, g, beta)
    torch.npu.synchronize()
    elapsed = (time.time() - start) / num_runs * 1000
    
    print(f"  Forward time: {elapsed:.2f} ms")
    print()


def profile_npu_flash_attention():
    """Profile NPU Flash Attention for comparison."""
    device = 'npu:0'
    torch.npu.set_device(device)
    
    print("Profile: NPU Flash Attention")
    print("=" * 60)
    
    B, T, H, K = 2, 2048, 16, 128
    
    q = torch.randn(B, H, T, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, T, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, H, T, K, device=device, dtype=torch.bfloat16)
    
    print(f"  Shape: B={B}, T={T}, H={H}, K={K}")
    
    # Warmup
    for _ in range(2):
        _ = torch_npu.npu_fusion_attention(
            q, k, v, H, 'BNSD',
            scale=K ** -0.5,
            pre_tockens=65536,
            next_tockens=0,
        )[0]
    torch.npu.synchronize()
    
    # Benchmark
    num_runs = 5
    torch.npu.synchronize()
    start = time.time()
    for _ in range(num_runs):
        _ = torch_npu.npu_fusion_attention(
            q, k, v, H, 'BNSD',
            scale=K ** -0.5,
            pre_tockens=65536,
            next_tockens=0,
        )[0]
    torch.npu.synchronize()
    elapsed = (time.time() - start) / num_runs * 1000
    
    print(f"  Forward time: {elapsed:.2f} ms")
    print()


if __name__ == "__main__":
    profile_solve_triangular()
    profile_kda_forward()
    profile_npu_flash_attention()
