#!/sharedata/sy/envs/miniforge3/envs/py310/bin/python
"""Compare standard training vs fused main loop training performance."""

import os
import sys
import subprocess
import json
import time

# Python interpreter path
PYTHON = "/sharedata/sy/envs/miniforge3/envs/py310/bin/python"

BENCHMARK_SCRIPT = '''
import os
import sys
import json
import time

# Set env vars BEFORE any imports
mode = sys.argv[1]  # 'standard' or 'fused'

if mode == 'fused':
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
    os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
    os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
    os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
else:
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "0"
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
    os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"  # Keep fused inter solve
    os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
    os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"

os.environ["FLA_KDA_DEBUG_FUSED"] = "0"

# Now import
import torch
try:
    import torch_npu
    device = "npu"
    def sync(): torch.npu.synchronize()
except ImportError:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    def sync(): 
        if device == "cuda":
            torch.cuda.synchronize()

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized

seq_len = int(sys.argv[2])
warmup = int(sys.argv[3])
runs = int(sys.argv[4])

# Fixed parameters
B, H, K, V = 2, 16, 128, 128
BT = 64
dtype = torch.bfloat16

# Create inputs
torch.manual_seed(42)
q = torch.randn(B, seq_len, H, K, device=device, dtype=dtype, requires_grad=True)
k = torch.randn(B, seq_len, H, K, device=device, dtype=dtype, requires_grad=True)
v = torch.randn(B, seq_len, H, V, device=device, dtype=dtype, requires_grad=True)
g = torch.randn(B, seq_len, H, K, device=device, dtype=dtype, requires_grad=True)
beta = torch.randn(B, seq_len, H, device=device, dtype=dtype, requires_grad=True)
grad_output = torch.randn(B, seq_len, H, V, device=device, dtype=dtype)

scale = K ** -0.5

# Warmup
for _ in range(warmup):
    o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    o.backward(grad_output)
    # Clear gradients
    q.grad = k.grad = v.grad = g.grad = beta.grad = None

# Timed runs
times = []
for _ in range(runs):
    sync()
    t0 = time.perf_counter()
    o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    o.backward(grad_output)
    sync()
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1000)  # ms
    q.grad = k.grad = v.grad = g.grad = beta.grad = None

avg_time = sum(times) / len(times)
print(json.dumps({"mode": mode, "seq_len": seq_len, "avg_ms": avg_time, "times": times}))
'''

def run_benchmark(mode: str, seq_len: int, warmup: int = 3, runs: int = 5):
    """Run benchmark in subprocess."""
    cmd = [PYTHON, "-c", BENCHMARK_SCRIPT, mode, str(seq_len), str(warmup), str(runs)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        print(f"Error in {mode} mode:")
        print(result.stderr)
        return None
    
    # Extract JSON from output (skip warnings)
    for line in result.stdout.strip().split('\n'):
        if line.startswith('{'):
            return json.loads(line)
    return None

def main():
    print("=" * 70)
    print("KDA Training Performance Comparison")
    print("Standard vs Fused Main Loop Training")
    print("=" * 70)
    print()
    
    # Test parameters
    seq_lens = [512, 1024, 2048, 4096]
    warmup = 3
    runs = 10
    
    results = []
    
    for seq_len in seq_lens:
        print(f"Testing seq_len = {seq_len}:")
        print("-" * 40)
        
        # Standard mode
        print("  Running standard training...", end=" ", flush=True)
        std_result = run_benchmark("standard", seq_len, warmup, runs)
        if std_result:
            print(f"{std_result['avg_ms']:.2f} ms")
        else:
            print("FAILED")
            continue
        
        # Fused mode
        print("  Running fused training...", end=" ", flush=True)
        fused_result = run_benchmark("fused", seq_len, warmup, runs)
        if fused_result:
            print(f"{fused_result['avg_ms']:.2f} ms")
        else:
            print("FAILED")
            continue
        
        # Calculate speedup
        speedup = std_result['avg_ms'] / fused_result['avg_ms']
        print(f"  Speedup: {speedup:.2f}x")
        print()
        
        results.append({
            "seq_len": seq_len,
            "standard_ms": std_result['avg_ms'],
            "fused_ms": fused_result['avg_ms'],
            "speedup": speedup
        })
    
    # Summary
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"{'Seq Len':<10} {'Standard (ms)':<15} {'Fused (ms)':<15} {'Speedup':<10}")
    print("-" * 50)
    for r in results:
        print(f"{r['seq_len']:<10} {r['standard_ms']:<15.2f} {r['fused_ms']:<15.2f} {r['speedup']:<10.2f}x")
    print()
    
    if results:
        avg_speedup = sum(r['speedup'] for r in results) / len(results)
        print(f"Average speedup: {avg_speedup:.2f}x")

if __name__ == "__main__":
    main()
