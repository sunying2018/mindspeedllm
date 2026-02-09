#!/usr/bin/env python
"""
Breakdown Main Loop operations to find specific bottlenecks.
"""

import os
import sys
import time
import torch

os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"

import torch_npu

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

DEVICE = "npu:0"
torch.npu.set_device(DEVICE)


def sync():
    torch.npu.synchronize()


def profile_op(name, fn, n_warmup=3, n_iters=10):
    """Profile a single operation."""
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
    
    mean_ms = sum(times) / len(times)
    return mean_ms


def main():
    B, T, H, K, V = 2, 2048, 16, 128, 128
    BT = 64
    NT = T // BT
    
    print(f"\n{'='*70}")
    print(f"Main Loop Operation Breakdown: B={B}, T={T}, H={H}, K={K}")
    print(f"Chunks: NT={NT}, Chunk size: BT={BT}")
    print(f"{'='*70}\n")
    
    # Create test tensors (matching main loop shapes)
    S = torch.randn(B, H, K, V, device=DEVICE, dtype=torch.float32)
    wqa = torch.randn(B, H, 3*BT, K, device=DEVICE, dtype=torch.float32)
    un = torch.randn(B, H, BT, V, device=DEVICE, dtype=torch.float32)
    o_intra_u = torch.randn(B, H, BT, V, device=DEVICE, dtype=torch.float32)
    exp_g = torch.randn(B, H, K, 1, device=DEVICE, dtype=torch.float32)
    kg_T = torch.randn(B, H, K, BT, device=DEVICE, dtype=torch.float32)
    v_new = torch.randn(B, H, BT, V, device=DEVICE, dtype=torch.float32)
    
    # Individual operations in main loop
    print("--- Single Operation Costs (per chunk) ---\n")
    
    # 1. wqa @ S matmul
    t1 = profile_op("wqa @ S", lambda: torch.matmul(wqa, S))
    print(f"1. wqa @ S matmul:       {t1:.3f} ms")
    print(f"   Shape: [{B},{H},{3*BT},{K}] @ [{B},{H},{K},{V}] = [{B},{H},{3*BT},{V}]")
    
    # 2. Slice operations (view, no computation)
    wqa_S = torch.matmul(wqa, S)
    t2 = profile_op("slice", lambda: (wqa_S[:,:,:BT], wqa_S[:,:,BT:2*BT], wqa_S[:,:,2*BT:]))
    print(f"2. Slice operations:     {t2:.3f} ms (views, should be ~0)")
    
    # 3. v_new = un - w_S
    w_S = wqa_S[:,:,:BT]
    t3 = profile_op("v_new = un - w_S", lambda: un - w_S)
    print(f"3. v_new = un - w_S:     {t3:.3f} ms")
    
    # 4. o_chunk = o_inter + o_intra_u - Aqk_w_S
    o_inter = wqa_S[:,:,BT:2*BT]
    Aqk_w_S = wqa_S[:,:,2*BT:]
    t4 = profile_op("o_chunk add", lambda: o_inter + o_intra_u - Aqk_w_S)
    print(f"4. o_chunk additions:    {t4:.3f} ms")
    
    # 5. S *= exp_g (element-wise)
    S_copy = S.clone()
    t5 = profile_op("S * exp_g", lambda: S_copy * exp_g)
    print(f"5. S * exp_g:            {t5:.3f} ms")
    
    # 6. kg_T @ v_new matmul
    t6 = profile_op("kg_T @ v_new", lambda: torch.matmul(kg_T, v_new))
    print(f"6. kg_T @ v_new matmul:  {t6:.3f} ms")
    print(f"   Shape: [{B},{H},{K},{BT}] @ [{B},{H},{BT},{V}] = [{B},{H},{K},{V}]")
    
    # 7. State update combined
    S_test = S.clone()
    t7 = profile_op("state update", lambda: S_test * exp_g + torch.matmul(kg_T, v_new))
    print(f"7. Full state update:    {t7:.3f} ms")
    
    # Total per-chunk
    per_chunk_total = t1 + t3 + t4 + t7
    print(f"\n--- Per-chunk total: {per_chunk_total:.3f} ms ---")
    print(f"--- Estimated NT={NT} chunks: {per_chunk_total * NT:.3f} ms ---")
    
    # Python loop overhead
    print(f"\n--- Python Loop Overhead Analysis ---\n")
    
    # Full loop without computation
    o_chunks = []
    
    def empty_loop():
        for n in range(NT):
            pass
    t_empty = profile_op("empty loop", empty_loop)
    print(f"Empty Python loop (NT={NT}): {t_empty:.3f} ms")
    
    # Loop with list append
    def loop_append():
        lst = []
        for n in range(NT):
            lst.append(n)
        return lst
    t_append = profile_op("loop + append", loop_append)
    print(f"Loop + list.append:          {t_append:.3f} ms")
    
    # Loop with tensor indexing
    wqa5 = torch.randn(B, H, NT, 3*BT, K, device=DEVICE, dtype=torch.float32)
    def loop_index():
        for n in range(NT):
            _ = wqa5[:, :, n]
    t_index = profile_op("loop + tensor index", loop_index)
    print(f"Loop + tensor indexing:      {t_index:.3f} ms")
    
    # Loop with unbind
    wqa_list = torch.unbind(wqa5, dim=2)
    def loop_unbind():
        for n in range(NT):
            _ = wqa_list[n]
    t_unbind = profile_op("loop + tuple access", loop_unbind)
    print(f"Loop + tuple access (unbind):{t_unbind:.3f} ms")
    
    # Stack operation at the end
    o_chunks = [torch.randn(B, H, BT, V, device=DEVICE, dtype=torch.float32) for _ in range(NT)]
    t_stack = profile_op("torch.stack", lambda: torch.stack(o_chunks, dim=2))
    print(f"torch.stack ({NT} tensors):   {t_stack:.3f} ms")
    
    # Permute and reshape
    o_stacked = torch.stack(o_chunks, dim=2)
    t_permute = profile_op("permute+reshape", lambda: o_stacked.permute(0,2,3,1,4).reshape(B,T,H,V))
    print(f"permute + reshape:           {t_permute:.3f} ms")
    
    # Kernel launch overhead estimation
    print(f"\n--- Kernel Launch Analysis ---\n")
    
    # Single small matmul
    a = torch.randn(32, 32, device=DEVICE, dtype=torch.float32)
    b = torch.randn(32, 32, device=DEVICE, dtype=torch.float32)
    
    n_kernels = [1, 10, 50, 100, 200]
    for n in n_kernels:
        def launch_n():
            for _ in range(n):
                torch.matmul(a, b)
        t = profile_op(f"{n} matmuls", launch_n)
        print(f"{n:3d} small matmuls (32x32): {t:.3f} ms ({t/n:.4f} ms/kernel)")
    
    # Comparison: One large matmul vs many small
    print(f"\n--- Batched vs Loop Comparison ---\n")
    
    # Many small matmuls in loop
    def many_small():
        for _ in range(NT):
            torch.matmul(wqa, S)
    t_many = profile_op(f"{NT} matmuls in loop", many_small)
    print(f"{NT} separate wqa@S matmuls: {t_many:.3f} ms")
    
    # One batched matmul (already NT in batch)
    wqa_batch = torch.randn(B*H*NT, 3*BT, K, device=DEVICE, dtype=torch.float32)
    S_batch = torch.randn(B*H*NT, K, V, device=DEVICE, dtype=torch.float32)
    t_batch = profile_op("1 batched matmul", lambda: torch.bmm(wqa_batch, S_batch))
    print(f"1 batched matmul (same work): {t_batch:.3f} ms")
    print(f"Speedup from batching: {t_many/t_batch:.1f}x")


if __name__ == "__main__":
    main()
