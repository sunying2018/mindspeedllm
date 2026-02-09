#!/usr/bin/env python3
"""对比测试 TRITON_ALL_BLOCKS_PARALLEL 环境变量的影响

注意: 这个脚本需要运行两次:
1. 不设置环境变量: python test_triton_parallel_compare.py
2. 设置环境变量: TRITON_ALL_BLOCKS_PARALLEL=1 python test_triton_parallel_compare.py
"""

import os
import sys
import time
import torch

# 不在脚本里设置环境变量，让用户从命令行控制
print(f"TRITON_ALL_BLOCKS_PARALLEL = {os.environ.get('TRITON_ALL_BLOCKS_PARALLEL', 'NOT SET')}")

import torch_npu
from torch_npu.contrib import transfer_to_npu

# 设置 NPU
torch.npu.set_device(0)
device = torch.device("npu:0")

def benchmark_kda(B, T, H, K, V, chunk_size=64, warmup=3, repeat=10):
    """基准测试 KDA forward"""
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized
    
    # 创建输入
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float16)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float16)
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float16) * 0.1
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float16))
    
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, chunk_size=chunk_size)
        torch.npu.synchronize()
    
    # Benchmark
    times = []
    for _ in range(repeat):
        torch.npu.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, chunk_size=chunk_size)
        torch.npu.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    return avg_time, min_time

def main():
    print("=" * 60)
    print("KDA 性能基准测试")
    print("=" * 60)
    print()
    
    # 测试配置
    configs = [
        # (B, T, H, K, V, chunk_size)
        (2, 2048, 8, 128, 128, 64),
    ]
    
    print(f"{'Config':<30} {'Avg (ms)':<12} {'Min (ms)':<12}")
    print("-" * 60)
    
    for B, T, H, K, V, chunk_size in configs:
        config_str = f"B={B}, T={T}, H={H}"
        try:
            avg_time, min_time = benchmark_kda(B, T, H, K, V, chunk_size)
            print(f"{config_str:<30} {avg_time:<12.2f} {min_time:<12.2f}")
        except Exception as e:
            print(f"{config_str:<30} ERROR: {e}")
    
    print()

if __name__ == "__main__":
    main()
