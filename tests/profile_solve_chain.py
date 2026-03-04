#!/usr/bin/env python3
"""Profile solve-chain backward step breakdown."""
import sys, os, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from einops import rearrange

torch.npu.set_device(0)

B, T, H, K, V = 2, 2048, 64, 56, 56
BT = 64
NT = T // BT
device = 'npu'
dtype = torch.float32  # solve_chain works in fp32
max_exp = 50.0

torch.manual_seed(42)
kh = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
vh = torch.randn(B, H, NT, BT, V, device=device, dtype=dtype)
gh = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype) * 0.5
beta_h = torch.randn(B, H, NT, BT, device=device, dtype=dtype).sigmoid()
dwh = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
duh = torch.randn(B, H, NT, BT, V, device=device, dtype=dtype)

gh_c = torch.clamp(gh, min=-max_exp, max=max_exp)
gexp = torch.exp(gh_c)
eng = torch.exp(-gh_c)
kg_pos = kh * gexp
kg_neg = kh * eng

N = 10
timings = {}

def timed(name, fn):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        result = fn()
    torch.npu.synchronize()
    ms = (time.perf_counter() - t0) / N * 1000
    timings[name] = ms
    return result

# Build M
def build_M():
    Akk_raw = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
    Akk_raw = Akk_raw * beta_h[..., None]
    tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=dtype), diagonal=-1)
    L_h = Akk_raw * tril_strict
    eye_local = torch.eye(BT, device=device, dtype=dtype)
    return eye_local + L_h

M_h = timed("build_M", build_M)

# Build rhs
def build_rhs():
    return beta_h[..., None] * kg_pos, beta_h[..., None] * vh

rhs_w, rhs_u = timed("build_rhs", build_rhs)

# Flatten for solve
MT_flat = M_h.transpose(-1, -2).reshape(-1, BT, BT)
M_flat = M_h.reshape(-1, BT, BT)
dw_flat = dwh.reshape(-1, BT, K)
du_flat = duh.reshape(-1, BT, V)

batch_size = MT_flat.shape[0]
print(f"Solve batch size: {batch_size} (B*H*NT = {B}*{H}*{NT})")

# Solve 1: d_rhs_w = solve(M^T, dw)
d_rhs_w = timed("solve1_drhs_w", lambda: torch.linalg.solve_triangular(
    MT_flat, dw_flat, upper=True, unitriangular=True))

# Solve 2: d_rhs_u = solve(M^T, du)
d_rhs_u = timed("solve2_drhs_u", lambda: torch.linalg.solve_triangular(
    MT_flat, du_flat, upper=True, unitriangular=True))

# dMinv matmul
def compute_dMinv():
    return (torch.matmul(dwh, rhs_w.transpose(-1, -2))
            + torch.matmul(duh, rhs_u.transpose(-1, -2)))

dMinv = timed("dMinv_matmul", compute_dMinv)
dMinv_flat = dMinv.reshape(-1, BT, BT)

# Solve 3: tmp = solve(M^T, dMinv)
tmp_flat = timed("solve3_tmp", lambda: torch.linalg.solve_triangular(
    MT_flat, dMinv_flat, upper=True, unitriangular=True))

# Solve 4: dM = -solve(M, tmp^T)
timed("solve4_dM", lambda: -torch.linalg.solve_triangular(
    M_flat, tmp_flat.transpose(-1, -2), upper=False, unitriangular=True))

# Remaining gradient computation
def remaining_grads():
    d_rhs_w_r = d_rhs_w.reshape(B, H, NT, BT, K)
    d_rhs_u_r = d_rhs_u.reshape(B, H, NT, BT, V)
    dk_from_rhs = d_rhs_w_r * beta_h[..., None] * gexp
    dg_from_rhs = d_rhs_w_r * beta_h[..., None] * kh * gexp
    dv_h = d_rhs_u_r * beta_h[..., None]
    return dk_from_rhs, dg_from_rhs, dv_h

timed("remaining_grads", remaining_grads)

total = sum(timings.values())
print(f"\n{'='*60}")
print(f"Solve-Chain Backward Breakdown (K={K}, H={H}, T={T})")
print(f"{'='*60}")
for name, ms in timings.items():
    pct = ms / total * 100
    print(f"  {name:20s}: {ms:8.2f} ms  ({pct:5.1f}%)")
print(f"  {'TOTAL':20s}: {total:8.2f} ms")
print(f"{'='*60}")

# Also test: what if we skip solve_triangular and use direct matrix multiply?
# For unit lower triangular M, M^{-1} can be computed via Neumann series
# or we can just use torch.linalg.inv
print(f"\n--- Alternative: torch.linalg.inv vs solve_triangular ---")

# torch.linalg.inv
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    Minv = torch.linalg.inv(M_flat)
torch.npu.synchronize()
inv_ms = (time.perf_counter() - t0) / N * 1000

# Then just matmul
torch.npu.synchronize()
Minv = torch.linalg.inv(M_flat)
MinvT = Minv.transpose(-1, -2)
t0 = time.perf_counter()
for _ in range(N):
    r1 = torch.matmul(MinvT, dw_flat)
    r2 = torch.matmul(MinvT, du_flat)
    r3 = torch.matmul(MinvT, dMinv_flat)
    r4 = -torch.matmul(Minv, tmp_flat.transpose(-1, -2))
torch.npu.synchronize()
mm_ms = (time.perf_counter() - t0) / N * 1000

solve_total = timings["solve1_drhs_w"] + timings["solve2_drhs_u"] + timings["solve3_tmp"] + timings["solve4_dM"]
print(f"  4x solve_triangular: {solve_total:.2f} ms")
print(f"  1x linalg.inv:       {inv_ms:.2f} ms")
print(f"  4x matmul (after inv): {mm_ms:.2f} ms")
print(f"  inv + 4x matmul:     {inv_ms + mm_ms:.2f} ms")
print(f"  Potential speedup:   {solve_total / (inv_ms + mm_ms):.2f}x")
