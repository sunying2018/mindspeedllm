#!/usr/bin/env python
"""
Detailed profiling of KDA attention stages to identify bottlenecks.

This script breaks down KDA into individual stages and measures each one:
1. Input preparation (reshape, permute)
2. Cumsum and exp computation
3. Akk computation (via various methods)
4. Triangular solve (w, u computation)
5. Main loop (per-chunk processing)
6. State update

Also profiles NPU Flash Attention for comparison.
"""

import os
import sys
import time
import torch

# Set optimized KDA environment (same as training script)
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_USE_MUL_MASK"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_USE_UNBIND"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"

import torch_npu

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

DEVICE = "npu:0"
torch.npu.set_device(DEVICE)


def sync():
    """Synchronize NPU."""
    torch.npu.synchronize()


def timed(name, fn, *args, **kwargs):
    """Time a function call."""
    sync()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return result, elapsed_ms


def profile_kda_stages(B=2, T=2048, H=16, K=128, V=128, dtype=torch.bfloat16, n_iters=5):
    """Profile each stage of KDA."""
    print(f"\n{'='*70}")
    print(f"Profiling KDA Stages: B={B}, T={T}, H={H}, K={K}, V={V}")
    print(f"{'='*70}")
    
    BT = 64  # chunk_size
    NT = T // BT
    scale = K ** -0.5
    
    # Create inputs
    q = torch.randn(B, T, H, K, device=DEVICE, dtype=dtype)
    k = torch.randn(B, T, H, K, device=DEVICE, dtype=dtype)
    v = torch.randn(B, T, H, V, device=DEVICE, dtype=dtype)
    g = torch.randn(B, T, H, K, device=DEVICE, dtype=dtype) * 0.1  # Small g for stability
    beta = torch.rand(B, T, H, device=DEVICE, dtype=dtype).sigmoid()
    
    results = {}
    
    # Stage 1: Reshape and permute
    def stage1_reshape():
        q5 = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
        k5 = k.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
        v5 = v.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4)
        g5 = g.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
        b5 = beta.reshape(B, NT, BT, H).permute(0, 3, 1, 2)
        return q5, k5, v5, g5, b5
    
    # Warmup
    for _ in range(3):
        stage1_reshape()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("reshape", stage1_reshape)
        times.append(t)
    results["Stage 1: Reshape/Permute"] = sum(times) / len(times)
    
    q5, k5, v5, g5, b5 = stage1_reshape()
    q5f = q5.float() * scale
    k5f = k5.float()
    v5f = v5.float()
    g5f = g5.float()
    b5f = b5.float()
    
    # Stage 2: Cumsum and exp
    def stage2_cumsum_exp():
        gcs5 = g5f.cumsum(dim=-2)
        gcs5_c = torch.clamp(gcs5, min=-50.0, max=50.0)
        gexp5 = torch.exp(gcs5_c)
        gexpn5 = torch.exp(-gcs5_c)
        return gcs5, gexp5, gexpn5
    
    for _ in range(3):
        stage2_cumsum_exp()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("cumsum_exp", stage2_cumsum_exp)
        times.append(t)
    results["Stage 2: Cumsum + Exp"] = sum(times) / len(times)
    
    gcs5, gexp5, gexpn5 = stage2_cumsum_exp()
    g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K).contiguous()
    
    # Stage 3: kg_pos/kg_neg computation
    def stage3_kg():
        kg_pos5 = k5f * gexp5
        kg_neg5 = k5f * gexpn5
        return kg_pos5, kg_neg5
    
    for _ in range(3):
        stage3_kg()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("kg", stage3_kg)
        times.append(t)
    results["Stage 3: kg_pos/kg_neg"] = sum(times) / len(times)
    
    kg_pos5, kg_neg5 = stage3_kg()
    
    # Stage 4: Token-parallel diagonal computation
    from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
    
    BC = 16
    Aqk_diag = torch.zeros((B, T, H, BT), device=DEVICE, dtype=dtype)
    Akkd = torch.zeros((B, T, H, BC), device=DEVICE, dtype=torch.float32)
    
    def stage4_token_parallel():
        Aqk_diag.zero_()
        Akkd.zero_()
        chunk_kda_fwd_intra_token_parallel(
            q=q, k=k, gk=g_cumsum, beta=beta,
            Aqk=Aqk_diag, Akk=Akkd,
            scale=scale, chunk_size=BT, sub_chunk_size=BC,
        )
        return Aqk_diag, Akkd
    
    for _ in range(3):
        stage4_token_parallel()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("token_parallel", stage4_token_parallel)
        times.append(t)
    results["Stage 4: Token-Parallel (Aqk/Akk diag)"] = sum(times) / len(times)
    
    # Stage 5: Fused Inter+Solve
    from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu
    
    Akk = torch.zeros((B, T, H, BT), device=DEVICE, dtype=torch.float32)
    
    def stage5_fused_inter_solve():
        Akk.zero_()
        chunk_kda_fwd_inter_solve_fused_npu(
            q=q, k=k, g=g_cumsum, beta=beta,
            Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk, scale=scale,
            chunk_size=BT, sub_chunk_size=BC
        )
        return Akk
    
    for _ in range(3):
        stage5_fused_inter_solve()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("fused_inter_solve", stage5_fused_inter_solve)
        times.append(t)
    results["Stage 5: Fused Inter+Solve"] = sum(times) / len(times)
    
    Akk = stage5_fused_inter_solve()
    
    # Stage 6: Convert Akk_inv and compute w5, u5
    def stage6_wu_compute():
        Akk_inv = Akk.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous().to(dtype)
        invM = Akk_inv.float()
        rhs_kg5 = kg_pos5 * b5f.unsqueeze(-1)
        rhs_v5 = v5f * b5f.unsqueeze(-1)
        w5 = torch.matmul(invM, rhs_kg5)
        u5 = torch.matmul(invM, rhs_v5)
        return w5, u5, invM
    
    for _ in range(3):
        stage6_wu_compute()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("wu_compute", stage6_wu_compute)
        times.append(t)
    results["Stage 6: w/u Compute (matmul)"] = sum(times) / len(times)
    
    w5, u5, invM = stage6_wu_compute()
    
    # Stage 7: Precompute for main loop
    def stage7_precompute():
        g_last5 = gcs5[:, :, :, -1:, :]
        gdiff5 = torch.clamp(g_last5 - gcs5, min=-50.0, max=50.0)
        kg5 = k5f * torch.exp(gdiff5)
        kg5_T = kg5.transpose(-1, -2)
        g_last5_c = torch.clamp(g_last5[:, :, :, 0, :], min=-50.0, max=50.0)
        exp_g_last5 = torch.exp(g_last5_c)
        qg5 = q5f * gexp5
        return kg5_T, exp_g_last5, qg5
    
    for _ in range(3):
        stage7_precompute()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("precompute", stage7_precompute)
        times.append(t)
    results["Stage 7: Precompute (kg, exp_g, qg)"] = sum(times) / len(times)
    
    kg5_T, exp_g_last5, qg5 = stage7_precompute()
    
    # Stage 8: Aqk precompute
    eye = torch.eye(BT, dtype=torch.float32, device=DEVICE)
    tril_mask_diag = torch.tril(torch.ones(BT, BT, dtype=torch.float32, device=DEVICE), diagonal=0)
    
    def stage8_aqk_precompute():
        Aqk5 = torch.matmul(qg5, kg_neg5.transpose(-1, -2))
        Aqk5 = Aqk5 * tril_mask_diag
        o_intra_u5 = torch.matmul(Aqk5, u5)
        Aqk_w5 = torch.matmul(Aqk5, w5)
        wqa5 = torch.cat([w5, qg5, Aqk_w5], dim=3)
        return Aqk5, o_intra_u5, wqa5
    
    for _ in range(3):
        stage8_aqk_precompute()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("aqk_precompute", stage8_aqk_precompute)
        times.append(t)
    results["Stage 8: Aqk Precompute"] = sum(times) / len(times)
    
    Aqk5, o_intra_u5, wqa5 = stage8_aqk_precompute()
    
    # Stage 9: Main loop (chunk processing)
    def stage9_main_loop():
        S = torch.zeros((B, H, K, V), device=DEVICE, dtype=torch.float32)
        o_chunks = []
        
        wqa_list = torch.unbind(wqa5, dim=2)
        o_intra_u_list = torch.unbind(o_intra_u5, dim=2)
        kg_T_list = torch.unbind(kg5_T, dim=2)
        exp_g_list = torch.unbind(exp_g_last5, dim=2)
        u_list = torch.unbind(u5, dim=2)
        
        for n in range(NT):
            wqa = wqa_list[n]
            o_intra_u = o_intra_u_list[n]
            un = u_list[n]
            
            wqa_S = torch.matmul(wqa, S)
            w_S = wqa_S[:, :, :BT]
            o_inter = wqa_S[:, :, BT:2*BT]
            Aqk_w_S = wqa_S[:, :, 2*BT:]
            
            v_new = un - w_S
            o_chunk = o_inter + o_intra_u - Aqk_w_S
            
            exp_g = exp_g_list[n].unsqueeze(-1)
            kg_T = kg_T_list[n]
            S = S * exp_g + torch.matmul(kg_T, v_new)
            
            o_chunks.append(o_chunk)
        
        o_stacked = torch.stack(o_chunks, dim=2)
        o_out = o_stacked.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)
        return o_out
    
    for _ in range(3):
        stage9_main_loop()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("main_loop", stage9_main_loop)
        times.append(t)
    results["Stage 9: Main Loop (NT chunks)"] = sum(times) / len(times)
    
    # Full KDA forward
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized
    
    def full_kda():
        with torch.no_grad():
            return chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    
    for _ in range(3):
        full_kda()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("full_kda", full_kda)
        times.append(t)
    results["FULL KDA Forward"] = sum(times) / len(times)
    
    return results


def profile_npu_fa(B=2, T=2048, H=16, K=128, dtype=torch.bfloat16, n_iters=5):
    """Profile NPU Flash Attention."""
    print(f"\n{'='*70}")
    print(f"Profiling NPU Flash Attention: B={B}, T={T}, H={H}, K={K}")
    print(f"{'='*70}")
    
    q = torch.randn(B, H, T, K, device=DEVICE, dtype=dtype)
    k = torch.randn(B, H, T, K, device=DEVICE, dtype=dtype)
    v = torch.randn(B, H, T, K, device=DEVICE, dtype=dtype)
    scale = K ** -0.5
    
    def npu_fa():
        return torch_npu.npu_fusion_attention(
            q, k, v, H, 'BNSD',
            pse=None, padding_mask=None, atten_mask=None,
            scale=scale, pre_tockens=65536, next_tockens=0,
            keep_prob=1.0, inner_precise=0, sparse_mode=0,
        )[0]
    
    for _ in range(3):
        npu_fa()
    sync()
    
    times = []
    for _ in range(n_iters):
        _, t = timed("npu_fa", npu_fa)
        times.append(t)
    
    return sum(times) / len(times)


def main():
    print("\n" + "="*70)
    print("KDA vs NPU Flash Attention - Detailed Performance Analysis")
    print("="*70)
    
    # Test configuration
    configs = [
        (2, 2048, 16, 128, 128),
        (2, 4096, 16, 128, 128),
    ]
    
    for B, T, H, K, V in configs:
        # Profile KDA stages
        kda_results = profile_kda_stages(B, T, H, K, V)
        
        # Profile NPU FA
        npu_fa_time = profile_npu_fa(B, T, H, K)
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"Summary: B={B}, T={T}, H={H}, K={K}")
        print(f"{'='*70}")
        
        total_stages = 0
        for stage, time_ms in kda_results.items():
            if "FULL" not in stage:
                total_stages += time_ms
            print(f"{stage:<45}: {time_ms:>8.2f} ms")
        
        print(f"-" * 70)
        print(f"{'Sum of stages':<45}: {total_stages:>8.2f} ms")
        print(f"{'NPU Flash Attention':<45}: {npu_fa_time:>8.2f} ms")
        print(f"-" * 70)
        print(f"{'KDA / NPU FA ratio':<45}: {kda_results['FULL KDA Forward'] / npu_fa_time:>8.1f}x slower")
        
        # Calculate stage percentages
        full_time = kda_results['FULL KDA Forward']
        print(f"\n--- Stage Breakdown (% of total) ---")
        for stage, time_ms in kda_results.items():
            if "FULL" not in stage:
                pct = 100 * time_ms / full_time
                print(f"{stage:<45}: {pct:>5.1f}%")


if __name__ == "__main__":
    main()
