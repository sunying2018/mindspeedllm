#!/usr/bin/env python3
"""Small-scale test of solve_chain_fused vs autograd."""
import torch
torch.npu.set_device(0)

device = 'npu'
B, H, NT = 1, 1, 1
BT, K, V = 4, 3, 3
T = NT * BT
max_exp = 50.0

torch.manual_seed(42)
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# g_cumsum
g5 = g_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

# ========== Autograd ==========
k_ag = k_data.clone().requires_grad_(True)
v_ag = v_data.clone().requires_grad_(True)
g_ag = g_data.clone().requires_grad_(True)
beta_ag = beta_data.clone().requires_grad_(True)

g5_ag = g_ag.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5_ag = g5_ag.cumsum(dim=-2)
gcs5_c_ag = torch.clamp(gcs5_ag, min=-max_exp, max=max_exp)
gexp5_ag = torch.exp(gcs5_c_ag)
eng5_ag = torch.exp(-gcs5_c_ag)

k5f_ag = k_ag.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f_ag = v_ag.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
b5f_ag = beta_ag.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()

kg_pos5_ag = k5f_ag * gexp5_ag
kg_neg5_ag = k5f_ag * eng5_ag

tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=-1)
L_ag = torch.matmul(kg_pos5_ag * b5f_ag.unsqueeze(-1), kg_neg5_ag.transpose(-1, -2)) * tril_strict
M_ag = torch.eye(BT, device=device, dtype=torch.float32) - L_ag
A_ag = torch.linalg.inv(M_ag)

rhs_w_ag = b5f_ag.unsqueeze(-1) * kg_pos5_ag
rhs_u_ag = b5f_ag.unsqueeze(-1) * v5f_ag
w5_ag = torch.matmul(A_ag, rhs_w_ag)
u5_ag = torch.matmul(A_ag, rhs_u_ag)

torch.manual_seed(123)
dw5 = torch.randn_like(w5_ag) * 0.1
du5 = torch.randn_like(u5_ag) * 0.1

loss = (w5_ag * dw5).sum() + (u5_ag * du5).sum()
loss.backward()

dk_ag = k_ag.grad.clone()
dv_ag = v_ag.grad.clone()
dg_ag = g_ag.grad.clone()
dbeta_ag = beta_ag.grad.clone()

# ========== Manual (replicate solve_chain_fused logic) ==========
with torch.no_grad():
    gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
    gexp5 = torch.exp(gcs5_c)
    eng5 = torch.exp(-gcs5_c)
    k5f = k_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
    v5f = v_data.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
    b5f = beta_data.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()
    kg_pos5 = k5f * gexp5
    kg_neg5 = k5f * eng5
    
    L = torch.matmul(kg_pos5 * b5f.unsqueeze(-1), kg_neg5.transpose(-1, -2)) * tril_strict
    M = torch.eye(BT, device=device) - L
    A = torch.linalg.inv(M)
    AT = A.transpose(-1, -2)
    
    rhs_w = b5f.unsqueeze(-1) * kg_pos5
    rhs_u = b5f.unsqueeze(-1) * v5f
    
    # Part A: through rhs
    d_rhs_w = torch.matmul(AT, dw5)
    d_rhs_u = torch.matmul(AT, du5)
    
    dk_from_rhs = d_rhs_w * b5f.unsqueeze(-1) * gexp5
    dg_from_rhs = d_rhs_w * b5f.unsqueeze(-1) * k5f * gexp5
    dbeta_from_rhs_w = (d_rhs_w * kg_pos5).sum(dim=-1)
    dv_h = d_rhs_u * b5f.unsqueeze(-1)
    dbeta_from_rhs_u = (d_rhs_u * v5f).sum(dim=-1)
    
    # Part B: through M^{-1}
    dA = torch.matmul(dw5, rhs_w.transpose(-1, -2)) + torch.matmul(du5, rhs_u.transpose(-1, -2))
    dM = -torch.matmul(AT, torch.matmul(dA, AT))
    dL = -dM * tril_strict  # M = I - L, so dM = -dL
    
    # From L = (beta * kg_pos) @ kg_neg^T
    M_base = torch.matmul(kg_pos5, kg_neg5.transpose(-1, -2))
    dbeta_from_L = (dL * M_base).sum(dim=-1)
    
    dL_beta = dL * b5f.unsqueeze(-1)
    d_kg_pos = torch.matmul(dL_beta, kg_neg5)
    d_kg_neg = torch.matmul(dL_beta.transpose(-1, -2), kg_pos5)
    
    dk_from_L_pos = d_kg_pos * gexp5
    dg_from_L_pos = d_kg_pos * k5f * gexp5
    dk_from_L_neg = d_kg_neg * eng5
    dg_from_L_neg = -d_kg_neg * k5f * eng5
    
    dk_solve = dk_from_rhs + dk_from_L_pos + dk_from_L_neg
    dg_solve = dg_from_rhs + dg_from_L_pos + dg_from_L_neg
    dbeta_solve = dbeta_from_rhs_w + dbeta_from_rhs_u + dbeta_from_L
    
    # Convert dk_solve from [B,H,NT,BT,K] to [B,T,H,K]
    dk_manual = dk_solve.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
    dg_manual = dg_solve.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
    dv_manual = dv_h.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)
    dbeta_manual = dbeta_solve.permute(0, 2, 3, 1).reshape(B, T, H)

# Compare
print("=== Comparison ===")
for name, ref, test in [
    ("dk", dk_ag, dk_manual),
    ("dv", dv_ag, dv_manual),
    ("dg", dg_ag, dg_manual),
    ("dbeta", dbeta_ag, dbeta_manual),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    ref_max = ref.float().abs().max().item()
    ok = abs_max < 1e-5
    status = "OK" if ok else "FAIL"
    print(f"  {name:6s}: abs_diff={abs_max:.6e}, ref_max={ref_max:.6e} [{status}]")
    if not ok:
        print(f"    ref: {ref.flatten()[:8].tolist()}")
        print(f"    test: {test.flatten()[:8].tolist()}")

# Also check: what does autograd give for Part A only (Akk_inv detached)?
print("\n=== Part A only (Akk_inv detached) ===")
k_ag2 = k_data.clone().requires_grad_(True)
v_ag2 = v_data.clone().requires_grad_(True)
g_ag2 = g_data.clone().requires_grad_(True)
beta_ag2 = beta_data.clone().requires_grad_(True)

g5_ag2 = g_ag2.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5_ag2 = g5_ag2.cumsum(dim=-2)
gcs5_c_ag2 = torch.clamp(gcs5_ag2, min=-max_exp, max=max_exp)
gexp5_ag2 = torch.exp(gcs5_c_ag2)

k5f_ag2 = k_ag2.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f_ag2 = v_ag2.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
b5f_ag2 = beta_ag2.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()

kg_pos5_ag2 = k5f_ag2 * gexp5_ag2
rhs_w_ag2 = b5f_ag2.unsqueeze(-1) * kg_pos5_ag2
rhs_u_ag2 = b5f_ag2.unsqueeze(-1) * v5f_ag2

A_det = A.detach()
w5_ag2 = torch.matmul(A_det, rhs_w_ag2)
u5_ag2 = torch.matmul(A_det, rhs_u_ag2)

loss2 = (w5_ag2 * dw5).sum() + (u5_ag2 * du5).sum()
loss2.backward()

# Part A only gradients
dk_partA = k_ag2.grad.clone()
dg_partA = g_ag2.grad.clone()
dbeta_partA = beta_ag2.grad.clone()

# Compare Part A
with torch.no_grad():
    dk_partA_manual = dk_from_rhs.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
    dg_partA_manual = dg_from_rhs.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
    dbeta_partA_manual = (dbeta_from_rhs_w + dbeta_from_rhs_u).permute(0, 2, 3, 1).reshape(B, T, H)

print("Part A comparison:")
for name, ref, test in [
    ("dk_A", dk_partA, dk_partA_manual),
    ("dg_A", dg_partA, dg_partA_manual),
    ("dbeta_A", dbeta_partA, dbeta_partA_manual),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    ok = abs_max < 1e-5
    status = "OK" if ok else "FAIL"
    print(f"  {name:8s}: abs_diff={abs_max:.6e} [{status}]")

# Part B only = full - Part A
dk_partB_ag = dk_ag - dk_partA
dg_partB_ag = dg_ag - dg_partA
dbeta_partB_ag = dbeta_ag - dbeta_partA

with torch.no_grad():
    dk_partB_manual = (dk_from_L_pos + dk_from_L_neg).permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
    dg_partB_manual = (dg_from_L_pos + dg_from_L_neg).permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
    dbeta_partB_manual = dbeta_from_L.permute(0, 2, 3, 1).reshape(B, T, H)

print("\nPart B comparison:")
for name, ref, test in [
    ("dk_B", dk_partB_ag, dk_partB_manual),
    ("dg_B", dg_partB_ag, dg_partB_manual),
    ("dbeta_B", dbeta_partB_ag, dbeta_partB_manual),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    ref_max = ref.float().abs().max().item()
    ok = abs_max < 1e-5
    status = "OK" if ok else "FAIL"
    print(f"  {name:8s}: abs_diff={abs_max:.6e}, ref_max={ref_max:.6e} [{status}]")
    if not ok:
        print(f"    ref: {ref.flatten()[:8].tolist()}")
        print(f"    test: {test.flatten()[:8].tolist()}")
