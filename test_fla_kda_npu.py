#!/usr/bin/env python3
"""测试 flash-linear-attention 原版 KDA 是否能在 NPU 上运行"""

import os
import sys
import time

# 添加 flash-linear-attention 到路径
sys.path.insert(0, '/sharedata/sy/code/flash-linear-attention')

import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu

# 设置 NPU
torch.npu.set_device(0)
device = torch.device("npu:0")

def test_fla_kda():
    """测试 FLA 原版 KDA"""
    print("=" * 60)
    print("测试 flash-linear-attention 原版 KDA 在 NPU 上的兼容性")
    print("=" * 60)
    
    # 测试参数
    B, T, H, K, V = 2, 128, 4, 64, 64  # 小规模测试
    chunk_size = 64
    scale = K ** -0.5
    
    print(f"配置: B={B}, T={T}, H={H}, K={K}, V={V}, chunk_size={chunk_size}")
    print()
    
    # 创建输入
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    
    print("输入张量创建成功")
    
    # 尝试导入 FLA KDA
    try:
        from fla.ops.kda import chunk_kda
        print("✅ 成功导入 fla.ops.kda.chunk_kda")
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return
    
    # 尝试运行 forward
    print("\n尝试运行 KDA forward...")
    try:
        with torch.no_grad():
            o, final_state = chunk_kda(
                q=q, k=k, v=v, g=g, beta=beta,
                scale=scale,
                initial_state=None,
                output_final_state=False,
                chunk_size=chunk_size,
            )
        torch.npu.synchronize()
        print(f"✅ Forward 成功! 输出形状: {o.shape}")
    except Exception as e:
        print(f"❌ Forward 失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 尝试运行 backward
    print("\n尝试运行 KDA backward...")
    try:
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
        g.requires_grad_(True)
        beta.requires_grad_(True)
        
        o, final_state = chunk_kda(
            q=q, k=k, v=v, g=g, beta=beta,
            scale=scale,
            initial_state=None,
            output_final_state=False,
            chunk_size=chunk_size,
        )
        
        loss = o.sum()
        loss.backward()
        torch.npu.synchronize()
        print(f"✅ Backward 成功!")
        print(f"   dq 范数: {q.grad.norm().item():.4f}")
        print(f"   dk 范数: {k.grad.norm().item():.4f}")
        print(f"   dv 范数: {v.grad.norm().item():.4f}")
    except Exception as e:
        print(f"❌ Backward 失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 性能测试
    print("\n性能测试...")
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn(B, T, H, device=device, dtype=torch.float32))
    
    # Warmup
    for _ in range(3):
        with torch.no_grad():
            o, _ = chunk_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale)
        torch.npu.synchronize()
    
    # Benchmark
    times = []
    for _ in range(10):
        torch.npu.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            o, _ = chunk_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale)
        torch.npu.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    avg_time = sum(times) / len(times)
    print(f"平均时间: {avg_time:.2f} ms")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)

if __name__ == "__main__":
    test_fla_kda()
