#!/usr/bin/env python
"""Profile KDA forward pass to identify bottlenecks by stage."""

import os
import sys
import time

# Set environment for triton_chunk mode
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"

import torch
import torch_npu

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

DEVICE = "npu:0"


def profile_kda_stages():
    """Profile each stage of KDA forward pass."""
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized
    
    # Test configuration
    B, T, H, K, V = 2, 2048, 16, 128, 128
    BT = 64
    NT = T // BT
    
    print("=" * 70)
    print("KDA Forward Pass Stage Profiling")
    print("=" * 70)
    print(f"Config: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT}, NT={NT}")
    print("=" * 70)
    
    torch.npu.set_device(DEVICE)
    
    # Generate test data
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=DEVICE, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=DEVICE, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device=DEVICE, dtype=torch.bfloat16)
    g = torch.randn(B, T, H, K, device=DEVICE, dtype=torch.bfloat16) * 0.1
    beta = torch.rand(B, T, H, device=DEVICE, dtype=torch.bfloat16).sigmoid()
    scale = K ** -0.5
    
    # Warmup
    print("\nWarming up...")
    for _ in range(3):
        with torch.no_grad():
            _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    torch.npu.synchronize()
    
    # Profile full forward pass
    print("\n--- Full Forward Pass ---")
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            o, final_state = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    
    full_fwd_time = sum(times) / len(times)
    print(f"Full forward: {full_fwd_time:.2f} ms")
    
    # Now profile individual stages by instrumenting the code
    # We'll manually call the precomputation and main loop parts
    
    from einops import rearrange
    import torch.nn.functional as F
    
    # Pad if needed
    if T % BT != 0:
        pad_len = BT - (T % BT)
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        g = F.pad(g, (0, 0, 0, 0, 0, pad_len))
        beta = F.pad(beta, (0, 0, 0, pad_len))
        T_padded = T + pad_len
    else:
        T_padded = T
    
    NT = T_padded // BT
    
    print(f"\n--- Stage Profiling (NT={NT} chunks) ---")
    
    # Stage 1: Reshape and cumsum
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            g_reshape = rearrange(g, 'b (n c) h k -> b h n c k', c=BT)
            g_cumsum = g_reshape.cumsum(dim=3)
            gcs5 = g_cumsum.to(torch.float32)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 1 (reshape + cumsum): {sum(times)/len(times):.2f} ms")
    
    # Stage 2: Reshape all tensors
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            q5 = rearrange(q * scale, 'b (n c) h k -> b h n c k', c=BT).to(torch.float32)
            k5 = rearrange(k, 'b (n c) h k -> b h n c k', c=BT).to(torch.float32)
            v5 = rearrange(v, 'b (n c) h v -> b h n c v', c=BT).to(torch.float32)
            b5 = rearrange(beta, 'b (n c) h -> b h n c', c=BT).to(torch.float32)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 2 (reshape tensors): {sum(times)/len(times):.2f} ms")
    
    # Stage 3: Compute kg_pos, kg_neg, qg
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            gcs5_clamped = torch.clamp(gcs5, min=-50, max=50)
            kg_pos5 = k5 * gcs5_clamped.exp() * b5.unsqueeze(-1)
            kg_neg5 = k5 * (-gcs5_clamped).exp()
            qg5 = q5 * gcs5_clamped.exp()
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 3 (kg_pos, kg_neg, qg): {sum(times)/len(times):.2f} ms")
    
    # Stage 4: Akk computation
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            Akk_raw5 = torch.matmul(kg_pos5, kg_neg5.transpose(-1, -2))  # [B,H,NT,BT,BT]
            tril_mask = torch.tril(torch.ones(BT, BT, device=DEVICE), diagonal=-1)
            Akk5 = Akk_raw5 * tril_mask
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 4 (Akk matmul): {sum(times)/len(times):.2f} ms")
    
    # Stage 5a: Neumann solve (M = I - Akk)
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            M5 = torch.eye(BT, device=DEVICE) - Akk5
            # Approximate inverse using Neumann series
            invM = torch.eye(BT, device=DEVICE).expand_as(Akk5).clone()
            Akk_power = Akk5.clone()
            for _ in range(4):  # 4 iterations
                invM = invM + Akk_power
                Akk_power = torch.matmul(Akk_power, Akk5)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 5a (Neumann solve - approx): {sum(times)/len(times):.2f} ms")
    
    # Stage 5b: solve_triangular (actual bottleneck!)
    rhs_kg5 = kg_pos5  # k * beta * exp(g)
    rhs_v5 = v5 * b5.unsqueeze(-1)  # v * beta
    M2 = M5.reshape(-1, BT, BT)  # [B*H*NT, BT, BT]
    rhs_kg2 = rhs_kg5.reshape(-1, BT, K)
    rhs_v2 = rhs_v5.reshape(-1, BT, V)
    
    times = []
    for _ in range(5):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            # This is the actual bottleneck!
            w2 = torch.linalg.solve_triangular(M2, rhs_kg2, upper=False, unitriangular=True)
            u2 = torch.linalg.solve_triangular(M2, rhs_v2, upper=False, unitriangular=True)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 5b (solve_triangular x2): {sum(times)/len(times):.2f} ms  <-- BOTTLENECK!")
    
    # Alternative: fused solve_triangular
    times = []
    for _ in range(5):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            rhs_fused = torch.cat([rhs_kg2, rhs_v2], dim=-1)  # [B*H*NT, BT, K+V]
            sol_fused = torch.linalg.solve_triangular(M2, rhs_fused, upper=False, unitriangular=True)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 5c (solve_triangular fused): {sum(times)/len(times):.2f} ms")
    
    # Stage 6: w, u computation
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            rhs_kg5 = kg_pos5  # k * beta * exp(g)
            rhs_v5 = v5 * b5.unsqueeze(-1)  # v * beta
            w5 = torch.matmul(invM, rhs_kg5)
            u5 = torch.matmul(invM, rhs_v5)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 6 (w, u matmul): {sum(times)/len(times):.2f} ms")
    
    # Stage 7: Aqk and precomputed outputs
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            Aqk5 = torch.matmul(qg5, kg_neg5.transpose(-1, -2))
            tril_mask_diag = torch.tril(torch.ones(BT, BT, device=DEVICE))
            Aqk5 = Aqk5 * tril_mask_diag
            o_intra_u5 = torch.matmul(Aqk5, u5)
            Aqk_w5 = torch.matmul(Aqk5, w5)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 7 (Aqk, o_intra_u, Aqk_w): {sum(times)/len(times):.2f} ms")
    
    # Stage 8: Main loop (simplified)
    # Precompute wqa for ultra-fuse mode
    wqa5 = torch.cat([w5, qg5, Aqk_w5], dim=3)  # [B,H,NT,3*BT,K]
    kg5_T = w5.transpose(-1, -2)  # Approximation
    
    g_last5 = gcs5[:, :, :, -1, :]  # [B,H,NT,K]
    exp_g_last5 = torch.clamp(g_last5, min=-50, max=50).exp()
    
    S = torch.zeros(B, H, K, V, device=DEVICE, dtype=torch.float32)
    o_chunks = []
    
    times = []
    for _ in range(5):
        S.zero_()
        o_chunks.clear()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for n in range(NT):
                wqa = wqa5[:, :, n]  # [B,H,3*BT,K]
                o_intra_u = o_intra_u5[:, :, n]  # [B,H,BT,V]
                un = u5[:, :, n]  # [B,H,BT,V]
                
                # Single matmul
                wqa_S = torch.matmul(wqa, S)  # [B,H,3*BT,V]
                w_S = wqa_S[:, :, :BT]
                o_inter = wqa_S[:, :, BT:2*BT]
                Aqk_w_S = wqa_S[:, :, 2*BT:]
                
                v_new = un - w_S
                o_chunk = o_inter + o_intra_u - Aqk_w_S
                o_chunks.append(o_chunk)
                
                # State update
                exp_g = exp_g_last5[:, :, n, :].unsqueeze(-1)
                kg_T = kg5_T[:, :, n]
                S = S * exp_g + torch.matmul(kg_T, v_new)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 8 (main loop, {NT} iters): {sum(times)/len(times):.2f} ms")
    
    # Count kernel launches in main loop per iteration
    kernels_per_iter = 4  # matmul, sub, add, state_update
    total_kernel_launches = NT * kernels_per_iter
    print(f"  -> Kernel launches in main loop: ~{total_kernel_launches}")
    print(f"  -> Per iteration: {sum(times)/len(times)/NT:.3f} ms")
    
    # Stage 9: Output reshape
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            o_stacked = torch.stack(o_chunks, dim=2)  # [B,H,NT,BT,V]
            o = rearrange(o_stacked, 'b h n c v -> b (n c) h v')
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"Stage 9 (output reshape): {sum(times)/len(times):.2f} ms")
    
    print("\n" + "=" * 70)
    print("Summary: Identify which stage dominates forward pass time")
    print("=" * 70)


if __name__ == "__main__":
    profile_kda_stages()
