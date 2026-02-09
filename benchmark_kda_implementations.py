#!/usr/bin/env python
"""
Benchmark KDA implementations: PyTorch vs Triton vs TileLang

Compares three implementations:
1. PyTorch Reference (vectorized)
2. Triton-Chunk (triton_chunk/optimized.py)
3. TileLang-Chunk (tilelang_chunk/chunk_kda.py)

Measures:
- Forward pass time
- Backward pass time (optional)
- Memory usage
"""

import os
import sys
import time
import argparse
from typing import Optional, Tuple

# Set environment variables before imports
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"

import torch
import torch_npu

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

DEVICE = "npu:0"


def get_pytorch_reference():
    """Pure PyTorch reference implementation."""
    
    def chunk_kda_pytorch(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = None,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """Reference PyTorch implementation with explicit loops."""
        if scale is None:
            scale = q.shape[-1] ** -0.5
        
        B, T, H, K = q.shape
        V = v.shape[-1]
        BT = chunk_size
        NT = T // BT
        
        q = q * scale
        
        # Compute cumsum of g within chunks
        g_chunks = g.view(B, NT, BT, H, K)
        g_cumsum = g_chunks.cumsum(dim=2).view(B, T, H, K)
        
        # Initialize output and state
        o = torch.zeros_like(v)
        S = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
        
        MAX_EXP = 50.0
        
        for t in range(NT):
            t_start = t * BT
            t_end = (t + 1) * BT
            
            q_t = q[:, t_start:t_end].float()  # [B, BT, H, K]
            k_t = k[:, t_start:t_end].float()
            v_t = v[:, t_start:t_end].float()
            g_t = g_cumsum[:, t_start:t_end].float()
            beta_t = beta[:, t_start:t_end].float()
            
            # Transpose for einsum: [B, H, BT, K]
            q_t = q_t.transpose(1, 2)
            k_t = k_t.transpose(1, 2)
            v_t = v_t.transpose(1, 2)
            g_t = g_t.transpose(1, 2)
            beta_t = beta_t.transpose(1, 2)
            
            # Compute Akk matrix
            Akk = torch.zeros(B, H, BT, BT, device=q.device, dtype=torch.float32)
            for i in range(BT):
                for j in range(i):
                    g_diff = torch.clamp(g_t[:, :, i:i+1, :] - g_t[:, :, j:j+1, :], -MAX_EXP, MAX_EXP)
                    Akk[:, :, i, j] = beta_t[:, :, i] * (k_t[:, :, i, :] * k_t[:, :, j, :] * g_diff.exp().squeeze(-2)).sum(-1)
            
            # Solve (I - Akk)^{-1} using Neumann series
            A = -Akk
            for i in range(1, BT):
                A[:, :, i, :i] = A[:, :, i, :i] + (A[:, :, i, :, None] * A[:, :, :, :i]).sum(-2)
            A = A + torch.eye(BT, device=q.device)
            A = A * beta_t.unsqueeze(-1)
            
            # Compute w and u
            g_exp = torch.clamp(g_t, -MAX_EXP, MAX_EXP).exp()
            w = A @ (g_exp * k_t)  # [B, H, BT, K]
            u = A @ v_t  # [B, H, BT, V]
            
            # Compute v_new
            v_new = u - w @ S  # [B, H, BT, V]
            
            # Compute Aqk and output
            Aqk = torch.zeros(B, H, BT, BT, device=q.device, dtype=torch.float32)
            for i in range(BT):
                for j in range(i + 1):
                    g_diff = torch.clamp(g_t[:, :, i:i+1, :] - g_t[:, :, j:j+1, :], -MAX_EXP, MAX_EXP)
                    Aqk[:, :, i, j] = (q_t[:, :, i, :] * k_t[:, :, j, :] * g_diff.exp().squeeze(-2)).sum(-1)
            
            o_t = (q_t * g_exp) @ S + Aqk @ v_new
            o[:, t_start:t_end] = o_t.transpose(1, 2).to(v.dtype)
            
            # Update state
            g_last = g_t[:, :, -1:, :]
            S = S * torch.clamp(g_last, -MAX_EXP, MAX_EXP).exp().squeeze(-2).unsqueeze(-1)
            g_diff = torch.clamp(g_last - g_t, -MAX_EXP, MAX_EXP)
            S = S + (k_t * g_diff.exp()).transpose(-1, -2) @ v_new
        
        return o
    
    return chunk_kda_pytorch


def get_triton_implementation():
    """Get triton_chunk implementation."""
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized
    
    def triton_kda(q, k, v, g, beta, scale=None, chunk_size=64):
        o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=chunk_size)
        return o
    
    return triton_kda


def get_tilelang_implementation():
    """Get tilelang_chunk implementation."""
    try:
        from megatron.ext.fla_kda.ops.tilelang_chunk.chunk_kda import chunk_kda as tilelang_chunk_kda
        
        def tilelang_kda(q, k, v, g, beta, scale=None, chunk_size=64):
            o, _ = tilelang_chunk_kda(q, k, v, g, beta, scale=scale, chunk_size=chunk_size)
            return o
        
        return tilelang_kda
    except Exception as e:
        print(f"Warning: TileLang implementation not available: {e}")
        return None


def benchmark_impl(
    impl_fn,
    impl_name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    chunk_size: int,
    n_warmup: int = 3,
    n_iters: int = 10,
    test_backward: bool = False,
) -> dict:
    """Benchmark a KDA implementation."""
    
    results = {"name": impl_name}
    
    # Warmup
    print(f"  Warming up {impl_name}...")
    try:
        for _ in range(n_warmup):
            if test_backward:
                q_clone = q.clone().requires_grad_(True)
                k_clone = k.clone().requires_grad_(True)
                v_clone = v.clone().requires_grad_(True)
                g_clone = g.clone().requires_grad_(True)
                beta_clone = beta.clone().requires_grad_(True)
                o = impl_fn(q_clone, k_clone, v_clone, g_clone, beta_clone, scale=scale, chunk_size=chunk_size)
                loss = o.sum()
                loss.backward()
            else:
                with torch.no_grad():
                    o = impl_fn(q, k, v, g, beta, scale=scale, chunk_size=chunk_size)
        torch.npu.synchronize()
    except Exception as e:
        print(f"  Error during warmup: {e}")
        results["error"] = str(e)
        return results
    
    # Forward benchmark
    print(f"  Benchmarking {impl_name} forward...")
    times = []
    torch.npu.synchronize()
    for _ in range(n_iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            o = impl_fn(q, k, v, g, beta, scale=scale, chunk_size=chunk_size)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    
    results["forward_mean_ms"] = sum(times) / len(times)
    results["forward_min_ms"] = min(times)
    results["forward_max_ms"] = max(times)
    
    # Backward benchmark (optional)
    if test_backward:
        print(f"  Benchmarking {impl_name} backward...")
        times = []
        torch.npu.synchronize()
        for _ in range(n_iters):
            q_clone = q.clone().requires_grad_(True)
            k_clone = k.clone().requires_grad_(True)
            v_clone = v.clone().requires_grad_(True)
            g_clone = g.clone().requires_grad_(True)
            beta_clone = beta.clone().requires_grad_(True)
            
            torch.npu.synchronize()
            t0 = time.perf_counter()
            o = impl_fn(q_clone, k_clone, v_clone, g_clone, beta_clone, scale=scale, chunk_size=chunk_size)
            loss = o.sum()
            loss.backward()
            torch.npu.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        
        results["training_mean_ms"] = sum(times) / len(times)
        results["training_min_ms"] = min(times)
        results["training_max_ms"] = max(times)
    
    return results


def test_correctness(
    impl_fn,
    impl_name: str,
    ref_fn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    chunk_size: int,
) -> dict:
    """Test correctness against reference implementation."""
    print(f"  Testing correctness of {impl_name}...")
    
    with torch.no_grad():
        ref_output = ref_fn(q, k, v, g, beta, scale=scale, chunk_size=chunk_size)
        impl_output = impl_fn(q, k, v, g, beta, scale=scale, chunk_size=chunk_size)
    
    # Filter out inf/nan for comparison
    ref_valid = ref_output.isfinite()
    impl_valid = impl_output.isfinite()
    both_valid = ref_valid & impl_valid
    
    if both_valid.sum() > 0:
        diff = (ref_output[both_valid] - impl_output[both_valid]).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
    else:
        max_diff = float('inf')
        mean_diff = float('inf')
    
    return {
        "name": impl_name,
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "valid_ratio": both_valid.sum().item() / both_valid.numel(),
    }


def run_benchmark(
    batch_size: int = 2,
    seq_lengths: list = [512, 1024, 2048],
    hidden_size: int = 2048,
    num_heads: int = 16,
    head_dim: int = 128,
    chunk_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    n_warmup: int = 3,
    n_iters: int = 10,
    test_backward: bool = False,
    test_correctness_flag: bool = True,
):
    """Run full benchmark."""
    print("=" * 80)
    print("KDA Implementation Benchmark: PyTorch vs Triton vs TileLang")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {batch_size}")
    print(f"Hidden size: {hidden_size}")
    print(f"Num heads: {num_heads}")
    print(f"Head dim: {head_dim}")
    print(f"Chunk size: {chunk_size}")
    print(f"Dtype: {dtype}")
    print(f"Test backward: {test_backward}")
    print("=" * 80)
    
    torch.npu.set_device(DEVICE)
    
    # Get implementations
    print("\nLoading implementations...")
    pytorch_fn = get_pytorch_reference()
    triton_fn = get_triton_implementation()
    tilelang_fn = get_tilelang_implementation()
    
    implementations = [
        ("PyTorch Reference", pytorch_fn),
        ("Triton-Chunk", triton_fn),
    ]
    if tilelang_fn is not None:
        implementations.append(("TileLang-Chunk", tilelang_fn))
    
    print(f"Loaded {len(implementations)} implementations")
    
    all_results = {}
    
    for seq_len in seq_lengths:
        print(f"\n{'='*80}")
        print(f"Sequence Length: {seq_len}")
        print("=" * 80)
        
        # Generate test data
        torch.manual_seed(42)
        q = torch.randn(batch_size, seq_len, num_heads, head_dim, device=DEVICE, dtype=dtype)
        k = torch.randn(batch_size, seq_len, num_heads, head_dim, device=DEVICE, dtype=dtype)
        v = torch.randn(batch_size, seq_len, num_heads, head_dim, device=DEVICE, dtype=dtype)
        g = torch.randn(batch_size, seq_len, num_heads, head_dim, device=DEVICE, dtype=dtype) * 0.1
        beta = torch.rand(batch_size, seq_len, num_heads, device=DEVICE, dtype=dtype).sigmoid()
        scale = head_dim ** -0.5
        
        seq_results = {"correctness": [], "performance": []}
        
        # Test correctness against PyTorch reference
        if test_correctness_flag:
            print("\n--- Correctness Tests ---")
            for name, fn in implementations[1:]:  # Skip PyTorch reference
                if fn is not None:
                    try:
                        result = test_correctness(fn, name, pytorch_fn, q, k, v, g, beta, scale, chunk_size)
                        seq_results["correctness"].append(result)
                        print(f"  {name}: max_diff={result['max_diff']:.6e}, mean_diff={result['mean_diff']:.6e}, valid_ratio={result['valid_ratio']:.2%}")
                    except Exception as e:
                        print(f"  {name}: Error - {e}")
        
        # Performance benchmark
        print("\n--- Performance Tests ---")
        for name, fn in implementations:
            if fn is not None:
                try:
                    result = benchmark_impl(fn, name, q, k, v, g, beta, scale, chunk_size, 
                                          n_warmup, n_iters, test_backward)
                    seq_results["performance"].append(result)
                    
                    if "error" not in result:
                        print(f"\n  {name}:")
                        print(f"    Forward:  {result['forward_mean_ms']:.2f} ms (min={result['forward_min_ms']:.2f}, max={result['forward_max_ms']:.2f})")
                        if test_backward and "training_mean_ms" in result:
                            print(f"    Training: {result['training_mean_ms']:.2f} ms")
                    else:
                        print(f"\n  {name}: Error - {result['error']}")
                except Exception as e:
                    print(f"\n  {name}: Error - {e}")
        
        all_results[seq_len] = seq_results
        
        # Clean up
        del q, k, v, g, beta
        torch.npu.empty_cache()
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\n{'Seq Len':<10}", end="")
    for name, _ in implementations:
        print(f"{name:<25}", end="")
    print()
    print("-" * (10 + 25 * len(implementations)))
    
    for seq_len in seq_lengths:
        print(f"{seq_len:<10}", end="")
        for name, _ in implementations:
            perf = next((r for r in all_results[seq_len]["performance"] if r["name"] == name), None)
            if perf and "forward_mean_ms" in perf:
                print(f"{perf['forward_mean_ms']:.2f} ms{'':<17}", end="")
            else:
                print(f"{'Error':<25}", end="")
        print()
    
    # Speedup comparison
    print("\n--- Speedup vs PyTorch Reference ---")
    print(f"{'Seq Len':<10} {'Triton Speedup':<20} {'TileLang Speedup':<20}")
    print("-" * 50)
    
    for seq_len in seq_lengths:
        perfs = {r["name"]: r for r in all_results[seq_len]["performance"]}
        pytorch_time = perfs.get("PyTorch Reference", {}).get("forward_mean_ms", None)
        triton_time = perfs.get("Triton-Chunk", {}).get("forward_mean_ms", None)
        tilelang_time = perfs.get("TileLang-Chunk", {}).get("forward_mean_ms", None)
        
        triton_speedup = f"{pytorch_time / triton_time:.2f}x" if pytorch_time and triton_time else "N/A"
        tilelang_speedup = f"{pytorch_time / tilelang_time:.2f}x" if pytorch_time and tilelang_time else "N/A"
        
        print(f"{seq_len:<10} {triton_speedup:<20} {tilelang_speedup:<20}")
    
    print("\n" + "=" * 80)
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Benchmark KDA implementations")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[512, 1024, 2048],
                        help="Sequence lengths to test")
    parser.add_argument("--hidden-size", type=int, default=2048, help="Hidden size")
    parser.add_argument("--num-heads", type=int, default=16, help="Number of attention heads")
    parser.add_argument("--head-dim", type=int, default=128, help="Head dimension")
    parser.add_argument("--chunk-size", type=int, default=64, help="Chunk size")
    parser.add_argument("--n-warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--n-iters", type=int, default=5, help="Benchmark iterations")
    parser.add_argument("--test-backward", action="store_true", help="Test backward pass")
    parser.add_argument("--skip-correctness", action="store_true", help="Skip correctness tests")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 instead of BF16")
    
    args = parser.parse_args()
    
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    
    run_benchmark(
        batch_size=args.batch_size,
        seq_lengths=args.seq_lengths,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        chunk_size=args.chunk_size,
        dtype=dtype,
        n_warmup=args.n_warmup,
        n_iters=args.n_iters,
        test_backward=args.test_backward,
        test_correctness_flag=not args.skip_correctness,
    )


if __name__ == "__main__":
    main()
