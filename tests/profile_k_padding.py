#!/usr/bin/env python3
"""Profile the effect of padding K from 56 to 64 on KDA end-to-end performance.

Key insight from GEMM profiling: K=56 (not 16-aligned) is 1.86x slower than K=64
for the critical wqa@S matmul. This script tests whether padding K to 64 in the
KDA computation (while keeping the model's actual K=56) improves overall throughput.

Approach: Pad q,k,g from [B,T,H,56] to [B,T,H,64] with zeros before KDA,
then slice the output back. This adds memory overhead but may speed up all GEMMs.
"""
import os, sys, time

# Set all optimization flags to match training config
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
os.environ["FLA_KDA_USE_FUSED_CHUNK_STATE"] = "1"
os.environ["FLA_KDA_FUSE_WQ_MATMUL"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_USE_MUL_MASK"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_USE_UNBIND"] = "1"
os.environ["FLA_KDA_USE_BADDBMM"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED_V2"] = "1"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"
os.environ["FLA_KDA_BWD_DBETA_BATCHED"] = "1"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"

import torch
import torch_npu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K_orig, V_orig = 2, 2048, 64, 56, 56
BT = 64
scale_orig = K_orig ** -0.5
device = 'npu'

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

torch.manual_seed(42)

def make_inputs(K, V):
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.1
    beta = torch.randn(B, T, H, device=device, dtype=torch.bfloat16).sigmoid().requires_grad_(True)
    return q, k, v, g, beta

def bench_kda(label, K, V, scale, warmup=5, iters=8):
    """Benchmark KDA forward+backward with given K,V dimensions."""
    # Warmup
    for _ in range(warmup):
        q, k, v, g, beta = make_inputs(K, V)
        o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
        o.sum().backward()
        torch.npu.synchronize()
    
    fwd_times = []
    bwd_times = []
    for i in range(iters):
        q, k, v, g, beta = make_inputs(K, V)
        torch.npu.synchronize()
        
        t0 = time.time()
        o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
        torch.npu.synchronize()
        t_fwd = time.time() - t0
        
        t1 = time.time()
        o.sum().backward()
        torch.npu.synchronize()
        t_bwd = time.time() - t1
        
        fwd_times.append(t_fwd)
        bwd_times.append(t_bwd)
    
    avg_fwd = sum(fwd_times) / len(fwd_times) * 1000
    avg_bwd = sum(bwd_times) / len(bwd_times) * 1000
    avg_total = avg_fwd + avg_bwd
    print(f"  {label}: fwd={avg_fwd:.1f}ms, bwd={avg_bwd:.1f}ms, total={avg_total:.1f}ms")
    return avg_fwd, avg_bwd, avg_total

print("=" * 70)
print("K Padding Effect on KDA Performance")
print(f"B={B}, T={T}, H={H}, BT={BT}")
print("=" * 70)

# Baseline: K=56, V=56 (actual training config)
print("\n1. Baseline: K=56, V=56 (actual training)")
fwd_56, bwd_56, total_56 = bench_kda("K=56,V=56", 56, 56, 56**-0.5)

# Test: K=64, V=64 (padded to 16-aligned)
print("\n2. Padded: K=64, V=64 (16-aligned)")
fwd_64, bwd_64, total_64 = bench_kda("K=64,V=64", 64, 64, 64**-0.5)

# Test: K=64, V=56 (only pad K)
print("\n3. Only pad K: K=64, V=56")
fwd_64_56, bwd_64_56, total_64_56 = bench_kda("K=64,V=56", 64, 56, 64**-0.5)

# Summary
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  K=56,V=56 (baseline): fwd={fwd_56:.1f}ms, bwd={bwd_56:.1f}ms, total={total_56:.1f}ms")
print(f"  K=64,V=64 (padded):   fwd={fwd_64:.1f}ms, bwd={bwd_64:.1f}ms, total={total_64:.1f}ms")
print(f"  K=64,V=56 (K only):   fwd={fwd_64_56:.1f}ms, bwd={bwd_64_56:.1f}ms, total={total_64_56:.1f}ms")
print(f"\n  K=64,V=64 vs baseline: fwd {(fwd_64/fwd_56-1)*100:+.1f}%, bwd {(bwd_64/bwd_56-1)*100:+.1f}%, total {(total_64/total_56-1)*100:+.1f}%")
print(f"  K=64,V=56 vs baseline: fwd {(fwd_64_56/fwd_56-1)*100:+.1f}%, bwd {(bwd_64_56/bwd_56-1)*100:+.1f}%, total {(total_64_56/total_56-1)*100:+.1f}%")

# Estimate training throughput impact
# Current: 34.8 TFLOP/s with total ~52.9ms per KDA layer
# If total improves by X%, throughput improves by ~X% (KDA is 75% of layers)
if total_64 < total_56:
    improvement = (1 - total_64/total_56) * 100
    print(f"\n  Potential training speedup from K=64,V=64 padding: ~{improvement:.1f}%")
    print(f"  Estimated new throughput: ~{34.8 * (total_56/total_64):.1f} TFLOP/s (rough)")
