#!/usr/bin/env python
"""测试 solve_triangular 的替代方案"""
import os
import sys
sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

import torch
import torch_npu
import time

torch.npu.set_device("npu:0")

B, H, NT = 2, 16, 32
BT = 64
D = 128
dtype = torch.bfloat16

print("=" * 70)
print("solve_triangular alternatives test")
print("=" * 70)

# 创建测试数据
M_bf16 = torch.randn(B*H*NT, BT, BT, device="npu:0", dtype=dtype)
M_bf16 = torch.tril(M_bf16)
M_bf16.diagonal(dim1=-2, dim2=-1).fill_(1.0)

M_fp32 = M_bf16.float()
rhs_bf16 = torch.randn(B*H*NT, BT, D, device="npu:0", dtype=dtype)
rhs_fp32 = rhs_bf16.float()

print(f"Shape: M=[{B*H*NT}, {BT}, {BT}], rhs=[{B*H*NT}, {BT}, {D}]")
print()

# 1. 原始 solve_triangular (float32)
print("1. solve_triangular (float32)")
print("-" * 50)

for _ in range(3):
    _ = torch.linalg.solve_triangular(M_fp32, rhs_fp32, upper=False, unitriangular=True)
torch.npu.synchronize()

times = []
for _ in range(5):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    sol = torch.linalg.solve_triangular(M_fp32, rhs_fp32, upper=False, unitriangular=True)
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

solve_time = sum(times) / len(times)
print(f"Time: {solve_time:.2f} ms")

# 2. Neumann 级数近似
print("\n2. Neumann series approximation")
print("-" * 50)

def neumann_solve(M, rhs, n_terms=4):
    """使用 Neumann 级数求解 Mx = rhs"""
    I = torch.eye(BT, device=M.device, dtype=M.dtype).unsqueeze(0)
    L = M - I  # 严格下三角部分
    
    result = rhs.clone()
    L_power = L
    sign = -1
    
    for i in range(n_terms):
        result = result + sign * torch.bmm(L_power, rhs)
        L_power = torch.bmm(L_power, L)
        sign = -sign
    
    return result

# Warmup
for _ in range(3):
    _ = neumann_solve(M_fp32, rhs_fp32, n_terms=8)
torch.npu.synchronize()

# 测试不同项数
for n_terms in [4, 8, 16, 32, 63]:
    times = []
    for _ in range(5):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        sol_neumann = neumann_solve(M_fp32, rhs_fp32, n_terms=n_terms)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    
    neumann_time = sum(times) / len(times)
    diff = (sol - sol_neumann).abs().max()
    print(f"n_terms={n_terms:2d}: Time={neumann_time:.2f} ms, Max diff={diff:.6f}")

# 3. 预计算逆矩阵 (如果 M 可以预计算)
print("\n3. Precomputed inverse (if M is fixed)")
print("-" * 50)

# 假设我们可以预计算 M^{-1}
# 使用 Neumann 级数计算精确逆
def compute_inverse_neumann(M, n_terms=63):
    """使用 Neumann 级数计算逆矩阵"""
    I = torch.eye(BT, device=M.device, dtype=M.dtype).unsqueeze(0).expand(M.shape[0], -1, -1)
    L = M - I
    
    M_inv = I.clone()
    L_power = L
    sign = -1
    
    for i in range(n_terms):
        M_inv = M_inv + sign * L_power
        L_power = torch.bmm(L_power, L)
        sign = -sign
    
    return M_inv

# 预计算逆
print("Computing inverse...")
M_inv = compute_inverse_neumann(M_fp32, n_terms=63)
torch.npu.synchronize()

# 测试使用预计算逆的性能
for _ in range(3):
    _ = torch.bmm(M_inv, rhs_fp32)
torch.npu.synchronize()

times = []
for _ in range(10):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    sol_inv = torch.bmm(M_inv, rhs_fp32)
    torch.npu.synchronize()
    times.append((time.perf_counter() - t0) * 1000)

inv_time = sum(times) / len(times)
diff = (sol - sol_inv).abs().max()
print(f"bmm with precomputed inverse: Time={inv_time:.2f} ms, Max diff={diff:.6f}")

# 4. 总结
print("\n" + "=" * 70)
print("Summary")
print("=" * 70)
print(f"solve_triangular: {solve_time:.2f} ms")
print(f"bmm with precomputed inverse: {inv_time:.2f} ms")
print(f"Speedup: {solve_time / inv_time:.1f}x")
print()
print("Key insight:")
print("If we can precompute M^{-1} (Akk_inv), we can replace")
print("solve_triangular with a simple bmm, which is much faster!")
print()
print("In KDA, Akk depends on the input (k, g, beta), so we cannot")
print("precompute it globally. But we already compute Akk_inv in the")
print("current implementation. The question is whether we're using it")
print("efficiently.")
