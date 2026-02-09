#!/sharedata/sy/envs/miniforge3/envs/py310/bin/python
"""Simple benchmark for fused training."""
import os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"  # Required for fused main loop path
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"  # Required for fused inter solve path
os.environ["FLA_KDA_DEBUG_FUSED"] = "1"

import sys
import time
import torch
try:
    import torch_npu
except:
    pass

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized


def benchmark_training(T, num_warmup=3, num_runs=5):
    B, H, K, V, BT = 2, 16, 128, 128, 64
    device, dtype = "npu:0", torch.bfloat16
    scale = K ** -0.5
    
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype) * 0.5 + 0.5
    grad_output = torch.randn(B, T, H, V, device=device, dtype=dtype)
    
    print(f"  Warmup {num_warmup} iterations...")
    for i in range(num_warmup):
        q_w = q.detach().clone().requires_grad_(True)
        k_w = k.detach().clone().requires_grad_(True)
        v_w = v.detach().clone().requires_grad_(True)
        g_w = g.detach().clone().requires_grad_(True)
        beta_w = beta.detach().clone().requires_grad_(True)
        
        o, _ = chunk_kda_optimized(q_w, k_w, v_w, g_w, beta_w, scale=scale, chunk_size=BT)
        print(f"    Warmup {i+1}: forward done, o.shape={o.shape}, grad_fn={o.grad_fn}")
        o.backward(grad_output)
        print(f"    Warmup {i+1}: backward done")
        torch.npu.synchronize()
    
    print(f"  Running {num_runs} timed iterations...")
    times = []
    for i in range(num_runs):
        q_b = q.detach().clone().requires_grad_(True)
        k_b = k.detach().clone().requires_grad_(True)
        v_b = v.detach().clone().requires_grad_(True)
        g_b = g.detach().clone().requires_grad_(True)
        beta_b = beta.detach().clone().requires_grad_(True)
        
        torch.npu.synchronize()
        start = time.perf_counter()
        
        o, _ = chunk_kda_optimized(q_b, k_b, v_b, g_b, beta_b, scale=scale, chunk_size=BT)
        o.backward(grad_output)
        
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        print(f"    Run {i+1}: {elapsed:.2f} ms")
    
    avg = sum(times) / len(times)
    return avg


print("=" * 60)
print("Simple Fused Training Benchmark")
print("=" * 60)
print(f"ENV: FUSED_MAIN_LOOP = {os.environ.get('FLA_KDA_USE_FUSED_MAIN_LOOP')}")
print(f"ENV: FUSED_MAIN_LOOP_TRAINING = {os.environ.get('FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING')}")
print(f"ENV: OPTIMIZED_BWD = {os.environ.get('FLA_KDA_OPTIMIZED_BWD')}")

# Check global vars
from megatron.ext.fla_kda.ops.triton_chunk import optimized
print(f"GLOBAL: _USE_FUSED_MAIN_LOOP = {optimized._USE_FUSED_MAIN_LOOP}")
print(f"GLOBAL: _USE_FUSED_INTER_SOLVE = {optimized._USE_FUSED_INTER_SOLVE}")
print(f"GLOBAL: _PRECOMPUTE_WU = {optimized._PRECOMPUTE_WU}")
print()

for T in [512, 1024]:
    print(f"\nT={T}:")
    try:
        avg_time = benchmark_training(T)
        print(f"  Average: {avg_time:.2f} ms")
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
        break
