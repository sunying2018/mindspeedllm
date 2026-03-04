#!/usr/bin/env python3
"""Test correctness and performance of fused solve-chain backward.

Compares:
  - Original: 4x torch.linalg.solve_triangular (764ms, 96.8% of backward)
  - Fused: matmul via Akk_inv (expected dramatic speedup)

Tests both correctness (gradient matching) and performance.
"""
import sys, os, time
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from einops import rearrange

torch.npu.set_device(0)

# Actual training config
B, T, H, K, V = 2, 2048, 64, 56, 56
BT = 64
NT = T // BT
device = 'npu'
max_exp = 50.0

print(f"Config: B={B} T={T} H={H} K={K} V={V} BT={BT} NT={NT}")
print(f"Batch size for solve: {B*H*NT} = {B}*{H}*{NT}")

torch.manual_seed(42)

# Generate test data in chunk format [B, H, NT, BT, *]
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

# Build M = I + L
Akk_raw = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
Akk_raw = Akk_raw * beta_h[..., None]
tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=-1)
L_h = Akk_raw * tril_strict
eye = torch.eye(BT, device=device, dtype=torch.float32)
M_h = eye + L_h

# Build rhs
rhs_w = beta_h[..., None] * kg_pos
rhs_u = beta_h[..., None] * vh

# Compute Akk_inv = M^{-1} via solve_triangular (same as forward pass)
M_flat = M_h.reshape(-1, BT, BT)
eye_flat = eye.unsqueeze(0).expand(M_flat.shape[0], -1, -1)
Akk_inv_flat = torch.linalg.solve_triangular(M_flat, eye_flat, upper=False, unitriangular=True)
Akk_inv = Akk_inv_flat.reshape(B, H, NT, BT, BT)

print(f"\nAkk_inv computed. Verifying M @ Akk_inv = I...")
check = torch.matmul(M_h, Akk_inv)
err = (check - eye).abs().max().item()
print(f"  max |M @ M^{{-1}} - I| = {err:.2e}")

# ============================================================
# Original solve-chain (4x solve_triangular)
# ============================================================
def solve_chain_original():
    MT_flat = M_h.transpose(-1, -2).reshape(-1, BT, BT)
    dw_flat = dwh.reshape(-1, BT, K)
    du_flat = duh.reshape(-1, BT, V)

    # Solve 1: d_rhs_w = M^{-T} @ dw
    d_rhs_w = torch.linalg.solve_triangular(
        MT_flat, dw_flat, upper=True, unitriangular=True
    ).reshape(B, H, NT, BT, K)

    # Solve 2: d_rhs_u = M^{-T} @ du
    d_rhs_u = torch.linalg.solve_triangular(
        MT_flat, du_flat, upper=True, unitriangular=True
    ).reshape(B, H, NT, BT, V)

    # dk/dg/dbeta from rhs
    dk_from_rhs = d_rhs_w * beta_h[..., None] * gexp
    dg_from_rhs = d_rhs_w * beta_h[..., None] * kh * gexp
    dbeta_from_rhs_w = (d_rhs_w * kg_pos).sum(dim=-1)
    dv_h = d_rhs_u * beta_h[..., None]
    dbeta_from_rhs_u = (d_rhs_u * vh).sum(dim=-1)

    # Part B: inverse chain rule
    dMinv = (torch.matmul(dwh, rhs_w.transpose(-1, -2))
             + torch.matmul(duh, rhs_u.transpose(-1, -2)))
    M_flat_l = M_h.reshape(-1, BT, BT)
    dMinv_flat = dMinv.reshape(-1, BT, BT)

    # Solve 3: tmp = M^{-T} @ dMinv
    tmp_flat = torch.linalg.solve_triangular(
        MT_flat, dMinv_flat, upper=True, unitriangular=True
    )
    # Solve 4: dM^T = -M^{-1} @ tmp^T
    dMT_flat = -torch.linalg.solve_triangular(
        M_flat_l, tmp_flat.transpose(-1, -2), upper=False, unitriangular=True
    )
    dM = dMT_flat.transpose(-1, -2).reshape(B, H, NT, BT, BT)
    dL = dM * tril_strict

    M_base = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
    dbeta_from_L = (dL * M_base).sum(dim=-1)
    dL_beta = dL * beta_h[..., None]
    d_kg_pos = torch.matmul(dL_beta, kg_neg)
    d_kg_neg = torch.matmul(dL_beta.transpose(-1, -2), kg_pos)
    dk_from_L_pos = d_kg_pos * gexp
    dg_from_L_pos = d_kg_pos * kh * gexp
    dk_from_L_neg = d_kg_neg * eng
    dg_from_L_neg = -d_kg_neg * kh * eng

    dk = dk_from_rhs + dk_from_L_pos + dk_from_L_neg
    dg = dg_from_rhs + dg_from_L_pos + dg_from_L_neg
    dbeta = dbeta_from_rhs_w + dbeta_from_rhs_u + dbeta_from_L

    return dk, dv_h, dg, dbeta


# ============================================================
# Fused solve-chain (matmul via Akk_inv)
# ============================================================
def solve_chain_fused():
    A = Akk_inv  # M^{-1}
    AT = A.transpose(-1, -2)

    # Part A: d_rhs = A^T @ d (replaces solve(M^T, d))
    d_rhs_w = torch.matmul(AT, dwh)
    d_rhs_u = torch.matmul(AT, duh)

    dk_from_rhs = d_rhs_w * beta_h[..., None] * gexp
    dg_from_rhs = d_rhs_w * beta_h[..., None] * kh * gexp
    dbeta_from_rhs_w = (d_rhs_w * kg_pos).sum(dim=-1)
    dv_h = d_rhs_u * beta_h[..., None]
    dbeta_from_rhs_u = (d_rhs_u * vh).sum(dim=-1)

    # Part B: inverse chain rule
    # Forward: w = A @ rhs_w, u = A @ rhs_u  where A = M^{-1}
    # dA = dw @ rhs_w^T + du @ rhs_u^T  (gradient wrt A)
    dA = (torch.matmul(dwh, rhs_w.transpose(-1, -2))
          + torch.matmul(duh, rhs_u.transpose(-1, -2)))

    # Mask to strictly lower triangular (A has unit diagonal, only lower-tri part matters)
    dA = dA * tril_strict

    # FLA's approach: dM from dA via the identity d(M^{-1}) = -M^{-1} dM M^{-1}
    # => dM = -A^{-1} dA A^{-1} = -M dA M  (since A = M^{-1})
    # But we want to avoid using M directly in a solve.
    #
    # FLA computes: dA_new = A @ (tril(dA) @ A)  then dA_new = -tril(dA_new)
    # This gives dM = -tril(A @ dA @ A) which is wrong...
    #
    # Actually, FLA's code does:
    #   b_dA = tl.dot(b_dA, b_A)   # dA @ A
    #   b_dA = tl.dot(b_A, b_dA)   # A @ (dA @ A)
    #   b_dA = -tril(b_dA)
    # This computes dAkk = -tril(A @ dA @ A)
    #
    # But dAkk is the gradient wrt the Akk matrix (which is used in chunk_kda_bwd_intra).
    # In FLA, dAkk is NOT dM. It's the gradient that gets passed to chunk_kda_bwd_intra
    # for further processing.
    #
    # In our code, we need dM (gradient wrt M = I + L) to compute dk/dg/dbeta.
    # dM = -M^{-T} @ dA @ M^{-T} = -A^T @ dA @ A^T
    # (standard matrix inverse gradient: if Y = X^{-1}, dX = -Y^T dY Y^T)
    dM = -torch.matmul(AT, torch.matmul(dA, AT))
    dL = dM * tril_strict

    M_base = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
    dbeta_from_L = (dL * M_base).sum(dim=-1)
    dL_beta = dL * beta_h[..., None]
    d_kg_pos = torch.matmul(dL_beta, kg_neg)
    d_kg_neg = torch.matmul(dL_beta.transpose(-1, -2), kg_pos)
    dk_from_L_pos = d_kg_pos * gexp
    dg_from_L_pos = d_kg_pos * kh * gexp
    dk_from_L_neg = d_kg_neg * eng
    dg_from_L_neg = -d_kg_neg * kh * eng

    dk = dk_from_rhs + dk_from_L_pos + dk_from_L_neg
    dg = dg_from_rhs + dg_from_L_pos + dg_from_L_neg
    dbeta = dbeta_from_rhs_w + dbeta_from_rhs_u + dbeta_from_L

    return dk, dv_h, dg, dbeta


# ============================================================
# Correctness test
# ============================================================
print("\n" + "=" * 60)
print("Correctness Test: Original vs Fused")
print("=" * 60)

dk_orig, dv_orig, dg_orig, dbeta_orig = solve_chain_original()
dk_fused, dv_fused, dg_fused, dbeta_fused = solve_chain_fused()

for name, orig, fused in [
    ("dk", dk_orig, dk_fused),
    ("dv", dv_orig, dv_fused),
    ("dg", dg_orig, dg_fused),
    ("dbeta", dbeta_orig, dbeta_fused),
]:
    abs_err = (orig - fused).abs().max().item()
    rel_err = ((orig - fused).abs() / (orig.abs() + 1e-8)).max().item()
    print(f"  {name:8s}: abs_max={abs_err:.2e}, rel_max={rel_err:.2e}, "
          f"orig_range=[{orig.min().item():.3e}, {orig.max().item():.3e}]")

# ============================================================
# Performance test
# ============================================================
print("\n" + "=" * 60)
print("Performance Test")
print("=" * 60)

# Warmup
for _ in range(5):
    solve_chain_original()
    solve_chain_fused()
torch.npu.synchronize()

N = 20

# Original
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    solve_chain_original()
torch.npu.synchronize()
orig_ms = (time.perf_counter() - t0) / N * 1000

# Fused
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    solve_chain_fused()
torch.npu.synchronize()
fused_ms = (time.perf_counter() - t0) / N * 1000

print(f"  Original (4x solve_triangular): {orig_ms:.2f} ms")
print(f"  Fused (matmul via Akk_inv):     {fused_ms:.2f} ms")
print(f"  Speedup:                        {orig_ms / fused_ms:.2f}x")

# Also test the module-level function
print("\n" + "=" * 60)
print("Module-level function test")
print("=" * 60)

# Reshape back to [B, T, H, *] for module function
k_bt = rearrange(kh, "b h n c k -> b (n c) h k")
v_bt = rearrange(vh, "b h n c v -> b (n c) h v")
g_bt = rearrange(gh, "b h n c k -> b (n c) h k")
beta_bt = rearrange(beta_h, "b h n c -> b (n c) h")
dw_bt = rearrange(dwh, "b h n c k -> b (n c) h k")
du_bt = rearrange(duh, "b h n c v -> b (n c) h v")

from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused

result = solve_chain_bwd_fused(
    k=k_bt, v=v_bt, g_cumsum=g_bt, beta=beta_bt,
    dw=dw_bt, du=du_bt, Akk_inv=Akk_inv,
    chunk_size=BT, max_exp_arg=max_exp,
)

# Compare with original
dk_orig_bt = rearrange(dk_orig, "b h n c k -> b (n c) h k")
dv_orig_bt = rearrange(dv_orig, "b h n c v -> b (n c) h v")
dg_orig_bt = rearrange(dg_orig, "b h n c k -> b (n c) h k")
dbeta_orig_bt = rearrange(dbeta_orig, "b h n c -> b (n c) h")

for name, orig, fused in [
    ("dk_solve", dk_orig_bt, result["dk_solve"]),
    ("dv_solve", dv_orig_bt, result["dv_solve"]),
    ("dg_solve", dg_orig_bt, result["dg_solve"]),
    ("dbeta_solve", dbeta_orig_bt, result["dbeta_solve"]),
]:
    abs_err = (orig - fused).abs().max().item()
    rel_err = ((orig - fused).abs() / (orig.abs() + 1e-8)).max().item()
    print(f"  {name:12s}: abs_max={abs_err:.2e}, rel_max={rel_err:.2e}")

# Module-level performance
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    solve_chain_bwd_fused(
        k=k_bt, v=v_bt, g_cumsum=g_bt, beta=beta_bt,
        dw=dw_bt, du=du_bt, Akk_inv=Akk_inv,
        chunk_size=BT, max_exp_arg=max_exp,
    )
torch.npu.synchronize()
module_ms = (time.perf_counter() - t0) / N * 1000
print(f"\n  Module function time: {module_ms:.2f} ms")
print(f"  vs Original:         {orig_ms / module_ms:.2f}x speedup")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Original solve-chain: {orig_ms:.2f} ms")
print(f"  Fused solve-chain:    {fused_ms:.2f} ms")
print(f"  Speedup:              {orig_ms / fused_ms:.2f}x")
all_ok = all(
    (dk_orig - dk_fused).abs().max().item() < 1e-3
    for dk_orig, dk_fused in [(dk_orig, dk_fused), (dv_orig, dv_fused), (dg_orig, dg_fused)]
)
print(f"  Correctness:          {'PASS' if all_ok else 'FAIL'}")
