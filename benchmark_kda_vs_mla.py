#!/usr/bin/env python
"""
Benchmark KDA vs Standard Attention (with NPU Flash Attention) mechanisms.

KDA (Key-Driven Attention): Chunk-wise linear attention with O(T) complexity
Standard Attention: O(T^2) complexity, uses NPU Flash Attention when available

This script compares:
1. Forward pass time
2. Backward pass time (training)
3. Memory usage
4. Throughput at different sequence lengths
"""

import os
import sys
import time
import argparse
from typing import Optional

# Set KDA environment variables
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_CHUNK_SIZE"] = "64"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED_V2"] = "1"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"
os.environ["FLA_KDA_BWD_DBETA_BATCHED"] = "1"
os.environ["FLA_KDA_USE_MUL_MASK"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_USE_UNBIND"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"

import torch

# Try to import NPU support
try:
    import torch_npu
    HAS_NPU = True
    DEVICE = "npu:0"
    # Check if NPU Flash Attention is available
    HAS_NPU_FA = hasattr(torch_npu, 'npu_fusion_attention')
except ImportError:
    HAS_NPU = False
    HAS_NPU_FA = False
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")
sys.path.insert(0, "/sharedata/sy/code/flash-linear-attention")


def get_kda_attention():
    """Get KDA attention function."""
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized
    return chunk_kda_optimized


def get_mla_attention():
    """Get MLA attention layer."""
    try:
        from fla.layers.mla import MultiheadLatentAttention
        return MultiheadLatentAttention
    except ImportError:
        print("Warning: MLA not available (flash-attn not installed)")
        return None


class KDAWrapper(torch.nn.Module):
    """Wrapper for KDA attention to match MLA interface."""
    
    def __init__(self, hidden_size, num_heads, head_dim, chunk_size=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        
        # Projections
        self.q_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.g_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.beta_proj = torch.nn.Linear(hidden_size, num_heads, bias=False)
        self.o_proj = torch.nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        
        self.kda_fn = get_kda_attention()
        self.scale = head_dim ** -0.5
        
    def forward(self, hidden_states, **kwargs):
        B, T, _ = hidden_states.shape
        
        # Project
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        g = self.g_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        beta = self.beta_proj(hidden_states).sigmoid()
        
        # KDA attention
        o, _ = self.kda_fn(q, k, v, g, beta, scale=self.scale, chunk_size=self.chunk_size)
        
        # Output projection
        o = o.view(B, T, -1)
        o = self.o_proj(o)
        
        return o, None, None


class MLAWrapper(torch.nn.Module):
    """Wrapper for Standard Attention (with NPU Flash Attention when available)."""
    
    def __init__(self, hidden_size, num_heads, head_dim):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.use_npu_fa = HAS_NPU_FA
        
        # Projections
        self.q_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.o_proj = torch.nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.scale = head_dim ** -0.5
        
    def forward(self, hidden_states, **kwargs):
        B, T, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        if self.use_npu_fa:
            # Use NPU Flash Attention
            # npu_fusion_attention expects shape [S, B, H*D] for 'SBH' layout
            # or [B, N, S, D] for 'BNSD' layout
            q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, N, T, D]
            k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            
            # NPU FA with BNSD layout
            o = torch_npu.npu_fusion_attention(
                q, k, v,
                self.num_heads,
                'BNSD',
                pse=None,
                padding_mask=None,
                atten_mask=None,
                scale=self.scale,
                pre_tockens=65536,
                next_tockens=0,
                keep_prob=1.0,
                inner_precise=0,
                sparse_mode=0,
            )[0]
            
            o = o.transpose(1, 2).contiguous().view(B, T, -1)
        else:
            # Standard attention fallback
            q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            
            # Attention scores [B, H, T, T]
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            
            # Causal mask
            causal_mask = torch.triu(torch.ones(T, T, device=hidden_states.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal_mask, float('-inf'))
            
            # Softmax
            attn_weights = torch.softmax(scores, dim=-1)
            
            # Output
            o = torch.matmul(attn_weights, v)
            o = o.transpose(1, 2).contiguous().view(B, T, -1)
        
        o = self.o_proj(o)
        return o, None, None


def benchmark_attention(
    attn_module: torch.nn.Module,
    hidden_states: torch.Tensor,
    n_warmup: int = 3,
    n_iters: int = 10,
    backward: bool = False,
) -> dict:
    """Benchmark attention module."""
    device = hidden_states.device
    
    # Warmup
    for _ in range(n_warmup):
        if backward:
            hidden_states_clone = hidden_states.clone().requires_grad_(True)
            out, _, _ = attn_module(hidden_states_clone)
            loss = out.sum()
            loss.backward()
        else:
            with torch.no_grad():
                out, _, _ = attn_module(hidden_states)
    
    if HAS_NPU:
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(n_iters):
        if HAS_NPU:
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        
        t0 = time.perf_counter()
        
        if backward:
            hidden_states_clone = hidden_states.clone().requires_grad_(True)
            out, _, _ = attn_module(hidden_states_clone)
            loss = out.sum()
            loss.backward()
        else:
            with torch.no_grad():
                out, _, _ = attn_module(hidden_states)
        
        if HAS_NPU:
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        
        times.append((time.perf_counter() - t0) * 1000)
    
    return {
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def get_memory_usage():
    """Get current memory usage in MB."""
    if HAS_NPU:
        return torch.npu.memory_allocated() / 1024 / 1024
    elif torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def run_benchmark(
    batch_size: int = 2,
    seq_lengths: list = [512, 1024, 2048, 4096],
    hidden_size: int = 2048,
    num_heads: int = 16,
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    n_warmup: int = 3,
    n_iters: int = 10,
):
    """Run full benchmark."""
    print(f"\n{'='*80}")
    print(f"KDA vs MLA Benchmark")
    print(f"{'='*80}")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {batch_size}")
    print(f"Hidden size: {hidden_size}")
    print(f"Num heads: {num_heads}")
    print(f"Head dim: {head_dim}")
    print(f"Dtype: {dtype}")
    print(f"Warmup iterations: {n_warmup}")
    print(f"Benchmark iterations: {n_iters}")
    print(f"{'='*80}\n")
    
    # Initialize device
    if HAS_NPU:
        torch.npu.set_device(DEVICE)
    
    results = {"kda": {}, "mla": {}}
    
    for seq_len in seq_lengths:
        print(f"\n--- Sequence Length: {seq_len} ---")
        
        # Create input
        hidden_states = torch.randn(
            batch_size, seq_len, hidden_size,
            device=DEVICE, dtype=dtype
        )
        
        # KDA benchmark
        print("\nKDA:")
        try:
            kda_module = KDAWrapper(hidden_size, num_heads, head_dim).to(DEVICE).to(dtype)
            
            # Forward
            fwd_result = benchmark_attention(
                kda_module, hidden_states, n_warmup, n_iters, backward=False
            )
            print(f"  Forward:  {fwd_result['mean_ms']:.2f} ms (min={fwd_result['min_ms']:.2f}, max={fwd_result['max_ms']:.2f})")
            
            # Backward (training)
            bwd_result = benchmark_attention(
                kda_module, hidden_states, n_warmup, n_iters, backward=True
            )
            print(f"  Training: {bwd_result['mean_ms']:.2f} ms (min={bwd_result['min_ms']:.2f}, max={bwd_result['max_ms']:.2f})")
            
            results["kda"][seq_len] = {
                "forward": fwd_result,
                "training": bwd_result,
            }
            
            del kda_module
            if HAS_NPU:
                torch.npu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"  Error: {e}")
            results["kda"][seq_len] = {"error": str(e)}
        
        # MLA benchmark (or standard attention fallback)
        print("\nStandard Attention:")
        try:
            mla_module = MLAWrapper(hidden_size, num_heads, head_dim).to(DEVICE).to(dtype)
            attn_type = "NPU Flash Attention" if mla_module.use_npu_fa else "Standard Attention (O(T^2))"
            print(f"  Using: {attn_type}")
            
            # Forward
            fwd_result = benchmark_attention(
                mla_module, hidden_states, n_warmup, n_iters, backward=False
            )
            print(f"  Forward:  {fwd_result['mean_ms']:.2f} ms (min={fwd_result['min_ms']:.2f}, max={fwd_result['max_ms']:.2f})")
            
            # Backward (training)
            bwd_result = benchmark_attention(
                mla_module, hidden_states, n_warmup, n_iters, backward=True
            )
            print(f"  Training: {bwd_result['mean_ms']:.2f} ms (min={bwd_result['min_ms']:.2f}, max={bwd_result['max_ms']:.2f})")
            
            results["mla"][seq_len] = {
                "forward": fwd_result,
                "training": bwd_result,
            }
            
            del mla_module
            if HAS_NPU:
                torch.npu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"  Error: {e}")
            results["mla"][seq_len] = {"error": str(e)}
    
    # Summary
    print(f"\n{'='*80}")
    print("Summary")
    print(f"{'='*80}")
    print(f"\n{'Seq Len':<10} {'KDA Fwd':<12} {'Std Fwd':<12} {'Speedup':<10} {'KDA Train':<12} {'Std Train':<12} {'Speedup':<10}")
    print("-" * 80)
    
    for seq_len in seq_lengths:
        kda_res = results["kda"].get(seq_len, {})
        mla_res = results["mla"].get(seq_len, {})
        
        if "error" in kda_res or "error" in mla_res:
            print(f"{seq_len:<10} {'Error':<12} {'Error':<12}")
            continue
        
        kda_fwd = kda_res.get("forward", {}).get("mean_ms", float('nan'))
        mla_fwd = mla_res.get("forward", {}).get("mean_ms", float('nan'))
        kda_train = kda_res.get("training", {}).get("mean_ms", float('nan'))
        mla_train = mla_res.get("training", {}).get("mean_ms", float('nan'))
        
        fwd_speedup = mla_fwd / kda_fwd if kda_fwd > 0 else float('nan')
        train_speedup = mla_train / kda_train if kda_train > 0 else float('nan')
        
        print(f"{seq_len:<10} {kda_fwd:<12.2f} {mla_fwd:<12.2f} {fwd_speedup:<10.2f}x {kda_train:<12.2f} {mla_train:<12.2f} {train_speedup:<10.2f}x")
    
    print(f"\n{'='*80}")
    print("Notes:")
    print("- KDA: Chunk-wise linear attention, O(T) complexity")
    print("- Standard Attention: O(T^2) complexity (MLA uses Flash Attention when available)")
    print("- Speedup > 1 means KDA is faster")
    print(f"{'='*80}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark KDA vs MLA")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096],
                        help="Sequence lengths to test")
    parser.add_argument("--hidden-size", type=int, default=2048, help="Hidden size")
    parser.add_argument("--num-heads", type=int, default=16, help="Number of attention heads")
    parser.add_argument("--head-dim", type=int, default=128, help="Head dimension")
    parser.add_argument("--n-warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--n-iters", type=int, default=10, help="Benchmark iterations")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 instead of BF16")
    
    args = parser.parse_args()
    
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    
    run_benchmark(
        batch_size=args.batch_size,
        seq_lengths=args.seq_lengths,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        dtype=dtype,
        n_warmup=args.n_warmup,
        n_iters=args.n_iters,
    )


if __name__ == "__main__":
    main()
