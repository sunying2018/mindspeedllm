#!/usr/bin/env python
"""
Analyze NPU Flash Attention internals and compare with KDA.
"""

import os
import sys
import time
import torch
import torch_npu

DEVICE = "npu:0"
torch.npu.set_device(DEVICE)


def sync():
    torch.npu.synchronize()


def profile_op(name, fn, n_warmup=3, n_iters=10):
    for _ in range(n_warmup):
        fn()
    sync()
    
    times = []
    for _ in range(n_iters):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    
    return sum(times) / len(times)


def main():
    print("\n" + "="*70)
    print("NPU Flash Attention vs KDA - Deep Dive Analysis")
    print("="*70)
    
    configs = [
        (2, 2048, 16, 128),
        (2, 4096, 16, 128),
        (2, 8192, 16, 128),
    ]
    
    for B, T, H, K in configs:
        print(f"\n--- Config: B={B}, T={T}, H={H}, K={K} ---\n")
        
        scale = K ** -0.5
        
        # NPU Flash Attention
        q_bnsd = torch.randn(B, H, T, K, device=DEVICE, dtype=torch.bfloat16)
        k_bnsd = torch.randn(B, H, T, K, device=DEVICE, dtype=torch.bfloat16)
        v_bnsd = torch.randn(B, H, T, K, device=DEVICE, dtype=torch.bfloat16)
        
        def npu_fa():
            return torch_npu.npu_fusion_attention(
                q_bnsd, k_bnsd, v_bnsd, H, 'BNSD',
                pse=None, padding_mask=None, atten_mask=None,
                scale=scale, pre_tockens=65536, next_tockens=0,
                keep_prob=1.0, inner_precise=0, sparse_mode=0,
            )[0]
        
        t_npu_fa = profile_op("NPU FA", npu_fa)
        
        # Equivalent standard attention operations (what NPU FA does internally)
        # 1. Q @ K^T (attention scores)
        def qk_matmul():
            return torch.matmul(q_bnsd.float(), k_bnsd.float().transpose(-2, -1)) * scale
        t_qk = profile_op("Q @ K^T", qk_matmul)
        
        # 2. Softmax
        scores = qk_matmul()
        # For causal, we need a mask
        causal_mask = torch.triu(torch.ones(T, T, device=DEVICE, dtype=torch.bool), diagonal=1)
        scores_masked = scores.masked_fill(causal_mask, float('-inf'))
        
        def softmax():
            return torch.softmax(scores_masked, dim=-1)
        t_softmax = profile_op("Softmax", softmax)
        
        # 3. Attention @ V
        attn_weights = softmax()
        def attn_v():
            return torch.matmul(attn_weights, v_bnsd.float())
        t_attn_v = profile_op("Attn @ V", attn_v)
        
        # Total for naive implementation
        t_naive_total = t_qk + t_softmax + t_attn_v
        
        print(f"NPU Flash Attention:      {t_npu_fa:>8.2f} ms (single fused kernel)")
        print(f"")
        print(f"Naive Standard Attention breakdown:")
        print(f"  Q @ K^T (matmul):       {t_qk:>8.2f} ms")
        print(f"  Softmax:                {t_softmax:>8.2f} ms")
        print(f"  Attn @ V (matmul):      {t_attn_v:>8.2f} ms")
        print(f"  --------------------------------")
        print(f"  Naive Total:            {t_naive_total:>8.2f} ms")
        print(f"")
        print(f"NPU FA Speedup vs Naive:  {t_naive_total/t_npu_fa:.1f}x")
        
        # Memory analysis
        # NPU FA: O(T) working memory (tiled)
        # Naive: O(T^2) for attention scores matrix
        attn_scores_memory = B * H * T * T * 4 / 1024 / 1024  # float32, MB
        print(f"")
        print(f"Memory Analysis:")
        print(f"  Attention scores [B,H,T,T]: {attn_scores_memory:.1f} MB")
        print(f"  NPU FA working memory: O(T) - much smaller (tiled)")
        
        # FLOPs analysis
        # Standard Attention FLOPs = 2*B*H*T*T*K (QK^T) + B*H*T*T (softmax) + 2*B*H*T*T*K (Attn@V)
        # = 4*B*H*T*T*K + B*H*T*T ≈ 4*B*H*T^2*K
        flops_attn = 4 * B * H * T * T * K
        tflops_attn = flops_attn / (t_npu_fa / 1000) / 1e12
        print(f"")
        print(f"FLOP Analysis:")
        print(f"  Standard Attention FLOPs: {flops_attn/1e9:.2f} GFLOPs")
        print(f"  NPU FA Throughput: {tflops_attn:.2f} TFLOPs/s")
    
    # Summary
    print("\n" + "="*70)
    print("Summary: Why NPU Flash Attention is Fast")
    print("="*70)
    print("""
1. SINGLE FUSED KERNEL
   - NPU FA: 1 kernel launch
   - Naive Attention: 3+ kernel launches (QK^T, softmax, Attn@V)
   - KDA: 50+ kernel launches (Triton kernels + many PyTorch ops)

2. TILED COMPUTATION (Flash Attention Algorithm)
   - Computes attention in tiles, keeping data in on-chip memory (SRAM/L2)
   - Never materializes full T×T attention matrix
   - NPU FA working memory: O(T) instead of O(T²)

3. NPU HARDWARE OPTIMIZATION
   - Hand-tuned by Huawei for NPU architecture
   - Optimal use of NPU's matrix units (Cube/Vector cores)
   - Memory access patterns optimized for NPU HBM bandwidth

4. NO PYTHON OVERHEAD
   - NPU FA: Pure C++/NPU kernel, no Python in hot path
   - KDA: Python loop over NT chunks, Python function calls

5. MEMORY BANDWIDTH EFFICIENCY
   - NPU FA: Single pass through Q, K, V (minimal HBM access)
   - KDA: Multiple passes, intermediate tensors written to HBM

KEY INSIGHT:
NPU Flash Attention achieves near-peak hardware utilization because it's
a single, highly-optimized kernel that keeps data on-chip and minimizes
memory traffic. KDA, even with optimizations, has fundamental overhead
from multiple kernel launches and Python control flow.
""")


if __name__ == "__main__":
    main()
