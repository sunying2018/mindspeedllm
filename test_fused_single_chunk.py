#!/usr/bin/env python3
"""Test and benchmark the fused single chunk kernel."""

import os
import time
import torch

# Set NPU device
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import torch_npu

def test_correctness():
    """Test correctness of fused single chunk kernel."""
    from megatron.ext.fla_kda.ops.triton_chunk.fused_single_chunk import (
        fused_chunk_forward_single_kernel
    )
    
    B, H, BT, K, V = 2, 8, 64, 128, 128
    device = 'npu'
    dtype = torch.float16
    
    print(f"Testing correctness: B={B}, H={H}, BT={BT}, K={K}, V={V}")
    
    # Create test inputs
    w = torch.randn(B, H, BT, K, device=device, dtype=dtype) * 0.1
    u = torch.randn(B, H, BT, V, device=device, dtype=dtype) * 0.1
    qg = torch.randn(B, H, BT, K, device=device, dtype=dtype) * 0.1
    kg = torch.randn(B, H, BT, K, device=device, dtype=dtype) * 0.1
    Aqk_w = torch.randn(B, H, BT, K, device=device, dtype=dtype) * 0.1
    o_intra_u = torch.randn(B, H, BT, V, device=device, dtype=dtype) * 0.1
    exp_g_last = torch.randn(B, H, K, device=device, dtype=torch.float32).abs().clamp(0.5, 2.0)
    S = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.1
    S_ref = S.clone()
    
    # Reference implementation (separate operations)
    wS = torch.matmul(w.float(), S_ref)  # [B, H, BT, V]
    v_new_ref = u.float() - wS
    o_inter_ref = torch.matmul(qg.float(), S_ref)  # [B, H, BT, V]
    o_intra_ref = o_intra_u.float() - torch.matmul(Aqk_w.float(), S_ref)
    o_ref = o_inter_ref + o_intra_ref
    
    # State update reference
    S_ref = S_ref * exp_g_last.unsqueeze(-1)
    S_ref = S_ref + torch.matmul(kg.float().transpose(-1, -2), v_new_ref)
    
    # Fused implementation
    o_fused = fused_chunk_forward_single_kernel(
        w, u, qg, kg, Aqk_w, o_intra_u, exp_g_last, S
    )
    
    # Compare
    o_diff = (o_fused.float() - o_ref).abs().max().item()
    s_diff = (S - S_ref).abs().max().item()
    
    print(f"Output max diff: {o_diff:.6f}")
    print(f"State max diff: {s_diff:.6f}")
    
    # Check if within tolerance
    tol = 1e-2  # fp16 tolerance
    if o_diff < tol and s_diff < tol:
        print("✓ Correctness test PASSED")
        return True
    else:
        print("✗ Correctness test FAILED")
        return False


def benchmark_single_chunk():
    """Benchmark fused vs separate kernel launches."""
    from megatron.ext.fla_kda.ops.triton_chunk.fused_single_chunk import (
        fused_chunk_forward_single_kernel
    )
    
    B, H, BT, K, V = 2, 8, 64, 128, 128
    device = 'npu'
    dtype = torch.float16
    
    print(f"\nBenchmarking: B={B}, H={H}, BT={BT}, K={K}, V={V}")
    
    # Create test inputs
    w = torch.randn(B, H, BT, K, device=device, dtype=dtype)
    u = torch.randn(B, H, BT, V, device=device, dtype=dtype)
    qg = torch.randn(B, H, BT, K, device=device, dtype=dtype)
    kg = torch.randn(B, H, BT, K, device=device, dtype=dtype)
    Aqk_w = torch.randn(B, H, BT, K, device=device, dtype=dtype)
    o_intra_u = torch.randn(B, H, BT, V, device=device, dtype=dtype)
    exp_g_last = torch.randn(B, H, K, device=device, dtype=torch.float32).abs()
    
    warmup = 10
    iters = 100
    
    # Benchmark separate operations
    S_sep = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
    
    # Warmup
    for _ in range(warmup):
        wS = torch.matmul(w.float(), S_sep)
        v_new = u.float() - wS
        o_inter = torch.matmul(qg.float(), S_sep)
        o_intra = o_intra_u.float() - torch.matmul(Aqk_w.float(), S_sep)
        o = o_inter + o_intra
        S_sep = S_sep * exp_g_last.unsqueeze(-1)
        S_sep = S_sep + torch.matmul(kg.float().transpose(-1, -2), v_new)
    
    torch.npu.synchronize()
    
    # Timed run
    start = time.perf_counter()
    for _ in range(iters):
        wS = torch.matmul(w.float(), S_sep)
        v_new = u.float() - wS
        o_inter = torch.matmul(qg.float(), S_sep)
        o_intra = o_intra_u.float() - torch.matmul(Aqk_w.float(), S_sep)
        o = o_inter + o_intra
        S_sep = S_sep * exp_g_last.unsqueeze(-1)
        S_sep = S_sep + torch.matmul(kg.float().transpose(-1, -2), v_new)
    torch.npu.synchronize()
    sep_time = (time.perf_counter() - start) / iters * 1000
    
    print(f"Separate ops: {sep_time:.3f} ms/chunk")
    
    # Benchmark fused kernel
    S_fused = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
    
    # Warmup
    for _ in range(warmup):
        o = fused_chunk_forward_single_kernel(
            w, u, qg, kg, Aqk_w, o_intra_u, exp_g_last, S_fused
        )
    
    torch.npu.synchronize()
    
    # Timed run
    start = time.perf_counter()
    for _ in range(iters):
        o = fused_chunk_forward_single_kernel(
            w, u, qg, kg, Aqk_w, o_intra_u, exp_g_last, S_fused
        )
    torch.npu.synchronize()
    fused_time = (time.perf_counter() - start) / iters * 1000
    
    print(f"Fused kernel: {fused_time:.3f} ms/chunk")
    print(f"Speedup: {sep_time / fused_time:.2f}x")
    
    return sep_time, fused_time


def estimate_full_forward_savings():
    """Estimate savings for full forward pass with 32 chunks."""
    NT = 32  # Number of chunks for SEQ_LEN=2048, chunk_size=64
    
    print(f"\n=== Estimated savings for full forward (NT={NT} chunks) ===")
    
    # Kernel launch overhead estimate (conservative)
    launch_overhead_ms = 0.15  # ~0.1-0.2ms per launch on NPU
    
    # Current: ~5 kernel launches per chunk
    current_launches = NT * 5
    current_overhead = current_launches * launch_overhead_ms
    
    # Fused: 1 kernel launch per chunk
    fused_launches = NT * 1
    fused_overhead = fused_launches * launch_overhead_ms
    
    print(f"Current: {current_launches} kernel launches, ~{current_overhead:.1f}ms overhead")
    print(f"Fused: {fused_launches} kernel launches, ~{fused_overhead:.1f}ms overhead")
    print(f"Potential overhead reduction: {current_overhead - fused_overhead:.1f}ms ({(1 - fused_overhead/current_overhead)*100:.0f}%)")


if __name__ == "__main__":
    print("=" * 60)
    print("Fused Single Chunk Kernel Test")
    print("=" * 60)
    
    # Test correctness
    passed = test_correctness()
    
    if passed:
        # Benchmark
        benchmark_single_chunk()
        
        # Estimate full forward savings
        estimate_full_forward_savings()
    else:
        print("\nSkipping benchmark due to correctness failure")
