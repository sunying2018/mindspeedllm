#!/usr/bin/env python3
"""E2E correctness test for fused solve-chain.

Uses well-conditioned fp32 data (same approach as test_solve_chain_fused.py
which passed with abs_max < 1e-6).
"""
import sys, os, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from einops import rearrange
from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused

torch.npu.set_device(0)

B, T, H, K, V = 2, 2048, 64, 56, 56
BT = 64
NT = T // BT
device = 'npu'
max_exp = 50.0

torch.manual_seed(42)

# Generate well-conditioned data directly in chunk format
kh = torch.randn(B, H, NT, BT, K, device=device, dtype=torch.float32) * 0.1
vh = torch.randn(B, H, NT, BT, V, device=device, dtype=torch.float32)
gh = torch.randn(B, H, NT, BT, K, device=device, dtype=torch.float32) * 0.3
beta_h = torch.randn(B, H, NT, BT, device=device, dtype=torch.float32).sigmoid()
dwh = torch.randn(B, H, NT, BT, K, device=device, dtype=torch.float32) * 0.1
duh = torch.randn(B, H, NT, BT, V, device=device, dtype=torch.float32) * 0.1

gh_c = torch.clamp(gh, min=-max_exp, max=max_exp)
gexp = torch.exp(gh_c)
eng = torch.exp(-gh_c)
kg_pos = kh * gexp
kg_neg = kh * eng

# Build M
Akk_raw = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
Akk_raw = Akk_raw * beta_h[..., None]
tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=-1)
L_h = Akk_raw * tril_strict
eye = torch.eye(BT, device=device, dtype=torch.float32)
M_h = eye + L_h

# Compute Akk_inv
M_flat = M_h.reshape(-1, BT, BT)
eye_flat = eye.unsqueeze(0).expand(M_flat.shape[0], -1, -1)
Akk_inv_flat = torch.linalg.solve_triangular(M_flat, eye_flat, upper=False, unitriangular=True)
Akk_inv = Akk_inv_flat.reshape(B, H, NT, BT, BT)

rhs_w = beta_h[..., None] * kg_pos
rhs_u = beta_h[..., None] * vh

# ---- Original (solve_triangular) ----
MT_flat = M_h.transpose(-1, -2).reshape(-1, BT, BT)
dw_flat = dwh.reshape(-1, BT, K)
du_flat = duh.reshape(-1, BT, V)

d_rhs_w_orig = torch.linalg.solve_triangular(MT_flat, dw_flat, upper=True, unitriangular=True).reshape(B, H, NT, BT, K)
d_rhs_u_orig = torch.linalg.solve_triangular(MT_flat, du_flat, upper=True, unitriangular=True).reshape(B, H, NT, BT, V)

dk_rhs_orig = d_rhs_w_orig * beta_h[..., None] * gexp
dg_rhs_orig = d_rhs_w_orig * beta_h[..., None] * kh * gexp
dv_orig = d_rhs_u_orig * beta_h[..., None]
dbeta_rhs_w_orig = (d_rhs_w_orig * kg_pos).sum(dim=-1)
dbeta_rhs_u_orig = (d_rhs_u_orig * vh).sum(dim=-1)

dMinv = torch.matmul(dwh, rhs_w.transpose(-1, -2)) + torch.matmul(duh, rhs_u.transpose(-1, -2))
dMinv_flat = dMinv.reshape(-1, BT, BT)
tmp_flat = torch.linalg.solve_triangular(MT_flat, dMinv_flat, upper=True, unitriangular=True)
dMT_flat = -torch.linalg.solve_triangular(M_flat, tmp_flat.transpose(-1, -2), upper=False, unitriangular=True)
dM_orig = dMT_flat.transpose(-1, -2).reshape(B, H, NT, BT, BT)
dL_orig = dM_orig * tril_strict

M_base = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
dbeta_L_orig = (dL_orig * M_base).sum(dim=-1)
dL_beta = dL_orig * beta_h[..., None]
d_kg_pos = torch.matmul(dL_beta, kg_neg)
d_kg_neg = torch.matmul(dL_beta.transpose(-1, -2), kg_pos)
dk_L_pos = d_kg_pos * gexp
dg_L_pos = d_kg_pos * kh * gexp
dk_L_neg = d_kg_neg * eng
dg_L_neg = -d_kg_neg * kh * eng

dk_orig = dk_rhs_orig + dk_L_pos + dk_L_neg
dg_orig = dg_rhs_orig + dg_L_pos + dg_L_neg
dbeta_orig = dbeta_rhs_w_orig + dbeta_rhs_u_orig + dbeta_L_orig

# ---- Fused (module function) ----
k_bt = rearrange(kh, "b h n c k -> b (n c) h k")
v_bt = rearrange(vh, "b h n c v -> b (n c) h v")
g_bt = rearrange(gh, "b h n c k -> b (n c) h k")
beta_bt = rearrange(beta_h, "b h n c -> b (n c) h")
dw_bt = rearrange(dwh, "b h n c k -> b (n c) h k")
du_bt = rearrange(duh, "b h n c v -> b (n c) h v")

result = solve_chain_bwd_fused(
    k=k_bt, v=v_bt, g_cumsum=g_bt, beta=beta_bt,
    dw=dw_bt, du=du_bt, Akk_inv=Akk_inv,
    chunk_size=BT, max_exp_arg=max_exp,
)

# Compare
dk_fused = rearrange(result["dk_solve"], "b (n c) h k -> b h n c k", c=BT)
dv_fused = rearrange(result["dv_solve"], "b (n c) h v -> b h n c v", c=BT)
dg_fused = rearrange(result["dg_solve"], "b (n c) h k -> b h n c k", c=BT)
dbeta_fused = rearrange(result["dbeta_solve"], "b (n c) h -> b h n c", c=BT)

print("=" * 60)
print("E2E Correctness: Original vs Fused (module function)")
print("=" * 60)

all_pass = True
for name, orig, fused in [
    ("dk", dk_orig, dk_fused),
    ("dv", dv_orig, dv_fused),
    ("dg", dg_orig, dg_fused),
    ("dbeta", dbeta_orig, dbeta_fused),
]:
    abs_err = (orig - fused).abs().max().item()
    rel_err = ((orig - fused).abs() / (orig.abs() + 1e-8)).max().item()
    ok = abs_err < 1e-4
    all_pass = all_pass and ok
    print(f"  {name:8s}: abs_max={abs_err:.2e}, rel_max={rel_err:.2e} {'PASS' if ok else 'FAIL'}")

# Performance
N = 20
for _ in range(5):
    solve_chain_bwd_fused(k=k_bt, v=v_bt, g_cumsum=g_bt, beta=beta_bt,
                          dw=dw_bt, du=du_bt, Akk_inv=Akk_inv, chunk_size=BT, max_exp_arg=max_exp)
torch.npu.synchronize()

torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    solve_chain_bwd_fused(k=k_bt, v=v_bt, g_cumsum=g_bt, beta=beta_bt,
                          dw=dw_bt, du=du_bt, Akk_inv=Akk_inv, chunk_size=BT, max_exp_arg=max_exp)
torch.npu.synchronize()
fused_ms = (time.perf_counter() - t0) / N * 1000

print(f"\n  Fused solve-chain: {fused_ms:.2f} ms (vs original ~764ms)")
print(f"  Speedup: ~{764/fused_ms:.0f}x")
print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
