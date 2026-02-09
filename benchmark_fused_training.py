#!/sharedata/sy/envs/miniforge3/envs/py310/bin/python
"""Benchmark Fused Main Loop Training vs Standard Python Loop.

Compare training performance (forward + backward) with and without
the new FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING optimization.
"""

import os
import sys
import time

# Set base optimization flags BEFORE importing torch
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"  # Use autograd mode for fair comparison

import torch

# Import torch_npu with fallback
try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")


def _npu_sync(device: str):
    if torch_npu is None:
        return
    torch.npu.synchronize(device)


def _npu_reset_peak(device: str):
    if torch_npu is None:
        return None
    torch.npu.reset_peak_memory_stats(device)
    return True


def _npu_peak(device: str):
    if torch_npu is None:
        return None
    return int(torch.npu.max_memory_allocated(device))


def benchmark_training(seq_len, chunk_kda_optimized_fn, num_warmup=3, num_runs=10):
    """Benchmark training (forward + backward) performance."""
    B, H, K, V = 2, 16, 128, 128
    BT = 64
    T = seq_len
    
    device = "npu:0"
    dtype = torch.bfloat16
    
    # Create inputs
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype, requires_grad=True) * 0.5 + 0.5
    scale = K ** -0.5
    
    # Create grad_output for backward
    grad_output = torch.randn(B, T, H, V, device=device, dtype=dtype)
    
    # Warmup
    for _ in range(num_warmup):
        q_w = q.detach().clone().requires_grad_(True)
        k_w = k.detach().clone().requires_grad_(True)
        v_w = v.detach().clone().requires_grad_(True)
        g_w = g.detach().clone().requires_grad_(True)
        beta_w = beta.detach().clone().requires_grad_(True)
        
        o, _ = chunk_kda_optimized_fn(q_w, k_w, v_w, g_w, beta_w, scale=scale, chunk_size=BT)
        o.backward(grad_output)
        _npu_sync(device)
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        q_b = q.detach().clone().requires_grad_(True)
        k_b = k.detach().clone().requires_grad_(True)
        v_b = v.detach().clone().requires_grad_(True)
        g_b = g.detach().clone().requires_grad_(True)
        beta_b = beta.detach().clone().requires_grad_(True)
        
        _npu_sync(device)
        start = time.perf_counter()
        
        o, _ = chunk_kda_optimized_fn(q_b, k_b, v_b, g_b, beta_b, scale=scale, chunk_size=BT)
        o.backward(grad_output)
        
        _npu_sync(device)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
    
    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    
    return avg_time, std_time


def benchmark_forward_only(seq_len, chunk_kda_fwd_optimized_fn, num_warmup=3, num_runs=10):
    """Benchmark forward-only performance (with grad enabled for fair comparison)."""
    B, H, K, V = 2, 16, 128, 128
    BT = 64
    T = seq_len
    
    device = "npu:0"
    dtype = torch.bfloat16
    
    # Create inputs
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype, requires_grad=True) * 0.5 + 0.5
    scale = K ** -0.5
    
    # Warmup
    for _ in range(num_warmup):
        o, _ = chunk_kda_fwd_optimized_fn(q, k, v, g, beta, scale=scale, chunk_size=BT)
        _npu_sync(device)
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        _npu_sync(device)
        start = time.perf_counter()
        
        o, _ = chunk_kda_fwd_optimized_fn(q, k, v, g, beta, scale=scale, chunk_size=BT)
        
        _npu_sync(device)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
    
    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    
    return avg_time, std_time


def run_benchmark_subprocess(fused_training: bool, seq_lens: list) -> dict:
    """Run benchmark in subprocess to avoid module reload issues."""
    import subprocess
    import json
    
    script = f'''
import os
import sys
import time
import torch

os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "{1 if fused_training else 0}"

try:
    import torch_npu
except:
    pass

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized, chunk_kda_optimized

def _npu_sync(device):
    try:
        torch.npu.synchronize(device)
    except:
        pass

def benchmark_forward(T, num_warmup=3, num_runs=10):
    B, H, K, V, BT = 2, 16, 128, 128, 64
    device, dtype = "npu:0", torch.bfloat16
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype, requires_grad=True) * 0.5 + 0.5
    scale = K ** -0.5
    for _ in range(num_warmup):
        o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
        _npu_sync(device)
    times = []
    for _ in range(num_runs):
        _npu_sync(device)
        start = time.perf_counter()
        o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
        _npu_sync(device)
        times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times)

def benchmark_training(T, num_warmup=3, num_runs=10):
    B, H, K, V, BT = 2, 16, 128, 128, 64
    device, dtype = "npu:0", torch.bfloat16
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype, requires_grad=True) * 0.5 + 0.5
    scale = K ** -0.5
    grad_output = torch.randn(B, T, H, V, device=device, dtype=dtype)
    for _ in range(num_warmup):
        q_w = q.detach().clone().requires_grad_(True)
        k_w = k.detach().clone().requires_grad_(True)
        v_w = v.detach().clone().requires_grad_(True)
        g_w = g.detach().clone().requires_grad_(True)
        beta_w = beta.detach().clone().requires_grad_(True)
        o, _ = chunk_kda_optimized(q_w, k_w, v_w, g_w, beta_w, scale=scale, chunk_size=BT)
        o.backward(grad_output)
        _npu_sync(device)
    times = []
    for _ in range(num_runs):
        q_b = q.detach().clone().requires_grad_(True)
        k_b = k.detach().clone().requires_grad_(True)
        v_b = v.detach().clone().requires_grad_(True)
        g_b = g.detach().clone().requires_grad_(True)
        beta_b = beta.detach().clone().requires_grad_(True)
        _npu_sync(device)
        start = time.perf_counter()
        o, _ = chunk_kda_optimized(q_b, k_b, v_b, g_b, beta_b, scale=scale, chunk_size=BT)
        o.backward(grad_output)
        _npu_sync(device)
        times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times)

import json
results = {{}}
for T in {seq_lens}:
    results[T] = {{"fwd": benchmark_forward(T), "train": benchmark_training(T)}}
print("RESULTS:" + json.dumps(results))
'''
    
    result = subprocess.run(
        ["/sharedata/sy/envs/miniforge3/envs/py310/bin/python", "-c", script],
        capture_output=True, text=True, timeout=600
    )
    
    # Parse results from output
    for line in result.stdout.split('\n'):
        if line.startswith("RESULTS:"):
            return json.loads(line[8:])
    
    # If we couldn't parse results, print the output for debugging
    print(f"Subprocess output:\n{result.stdout}")
    print(f"Subprocess stderr:\n{result.stderr}")
    return {}


def main():
    print("=" * 70)
    print("Benchmark: Fused Main Loop Training vs Standard Python Loop")
    print("=" * 70)
    print(f"\nConfig: B=2, H=16, K=V=128, BT=64, dtype=bfloat16")
    print(f"Device: NPU")
    print(f"Base optimizations: FUSED_INTER_SOLVE, ULTRA_FUSE, FUSED_MAIN_LOOP, etc.")
    print()
    
    seq_lens = [1024, 2048, 4096]
    
    # Test 1: Standard Python Loop (no fused training)
    print("-" * 70)
    print("Test 1: Standard Python Loop (FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING=0)")
    print("-" * 70)
    print("  Running benchmark (this may take a while)...")
    results_standard = run_benchmark_subprocess(fused_training=False, seq_lens=seq_lens)
    for T in seq_lens:
        if T in results_standard:
            print(f"  T={T}: Fwd={results_standard[T]['fwd']:.2f}ms, Train={results_standard[T]['train']:.2f}ms")
    
    # Test 2: Fused Main Loop Training
    print("\n" + "-" * 70)
    print("Test 2: Fused Main Loop Training (FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING=1)")
    print("-" * 70)
    print("  Running benchmark (this may take a while)...")
    results_fused = run_benchmark_subprocess(fused_training=True, seq_lens=seq_lens)
    for T in seq_lens:
        if T in results_fused:
            print(f"  T={T}: Fwd={results_fused[T]['fwd']:.2f}ms, Train={results_fused[T]['train']:.2f}ms")
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary: Speedup from Fused Main Loop Training")
    print("=" * 70)
    print(f"\n{'T':>6} | {'Fwd Standard':>14} | {'Fwd Fused':>12} | {'Fwd Speedup':>12} | {'Train Standard':>15} | {'Train Fused':>12} | {'Train Speedup':>13}")
    print("-" * 100)
    
    for T in seq_lens:
        if T in results_standard and T in results_fused:
            std_fwd = results_standard[T]["fwd"]
            fused_fwd = results_fused[T]["fwd"]
            fwd_speedup = std_fwd / fused_fwd if fused_fwd > 0 else 0
            
            std_train = results_standard[T]["train"]
            fused_train = results_fused[T]["train"]
            train_speedup = std_train / fused_train if fused_train > 0 else 0
            
            print(f"{T:>6} | {std_fwd:>11.2f} ms | {fused_fwd:>9.2f} ms | {fwd_speedup:>11.2f}x | {std_train:>12.2f} ms | {fused_train:>9.2f} ms | {train_speedup:>12.2f}x")
    
    print("\n" + "=" * 70)
    print("Done!")


if __name__ == "__main__":
    main()
