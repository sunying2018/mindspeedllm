#!/usr/bin/env python3
"""Compare solve_chain_fused backward against autograd backward for w/u computation.

This time, Akk_inv is computed WITH autograd so gradients flow through M^{-1}.
"""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
NT = T // BT
scale = K ** -0.5
device = 'npu'
max_exp = 50.0

torch.manual_seed(42)
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# ========== Autograd: compute w/u with full graph ==========
k_ag = k_data.clone().requires_grad_(True)
v_ag = v_data.clone().requires_grad_(True)
g_ag = g_data.clone().requires_grad_(True)
beta_ag = beta_data.clone().requires_grad_(True)

# Compute g_cumsum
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

# Build M = I - L (minus semantics)
# L[i,j] = beta_i * (kg_pos_i · kg_neg_j^T) for j < i
L_ag = torch.matmul(kg_pos5_ag * b5f_ag.unsqueeze(-1), kg_neg5_ag.transpose(-1, -2))
tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=-1)
L_ag = L_ag * tril_strict
M_ag = torch.eye(BT, device=device, dtype=torch.float32) - L_ag

# Compute M^{-1} via torch.linalg.inv (with autograd)
A_ag = torch.linalg.inv(M_ag)  # [B, H, NT, BT, BT]

# Build rhs
rhs_w_ag = b5f_ag.unsqueeze(-1) * kg_pos5_ag  # [B, H, NT, BT, K]
rhs_u_ag = b5f_ag.unsqueeze(-1) * v5f_ag       # [B, H, NT, BT, V]

# w = A @ rhs_w, u = A @ rhs_u
w5_ag = torch.matmul(A_ag, rhs_w_ag)
u5_ag = torch.matmul(A_ag, rhs_u_ag)

# Create fake dw, du
torch.manual_seed(123)
dw5 = torch.randn_like(w5_ag) * 0.1
du5 = torch.randn_like(u5_ag) * 0.1

loss = (w5_ag * dw5).sum() + (u5_ag * du5).sum()
loss.backward()

dk_autograd = k_ag.grad.clone()
dv_autograd = v_ag.grad.clone()
dg_autograd = g_ag.grad.clone()
dbeta_autograd = beta_ag.grad.clone()

print("=== Autograd (with M^{-1} in graph) ===")
print(f"dk: abs_max={dk_autograd.abs().max().item():.4e}")
print(f"dv: abs_max={dv_autograd.abs().max().item():.4e}")
print(f"dg: abs_max={dg_autograd.abs().max().item():.4e}")
print(f"dbeta: abs_max={dbeta_autograd.abs().max().item():.4e}")

# ========== solve_chain_fused ==========
# First compute Akk_inv without grad
g5 = g_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c)
eng5 = torch.exp(-gcs5_c)
k5f = k_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
kg_pos5 = k5f * gexp5
kg_neg5 = k5f * eng5
b5f = beta_data.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()
L = torch.matmul(kg_pos5 * b5f.unsqueeze(-1), kg_neg5.transpose(-1, -2)) * tril_strict
M = torch.eye(BT, device=device, dtype=torch.float32) - L
Akk_inv = torch.linalg.inv(M)

from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused
from einops import rearrange

dw_bt = rearrange(dw5, "b h n c k -> b (n c) h k")
du_bt = rearrange(du5, "b h n c v -> b (n c) h v")

solve_result = solve_chain_bwd_fused(
    k=k_data, v=v_data, g_cumsum=g_cumsum, beta=beta_data,
    dw=dw_bt, du=du_bt,
    Akk_inv=Akk_inv,
    chunk_size=BT, max_exp_arg=max_exp,
)

dk_fused = solve_result["dk_solve"]
dv_fused = solve_result["dv_solve"]
dg_fused = solve_result["dg_solve"]
dbeta_fused = solve_result["dbeta_solve"]

print("\n=== solve_chain_fused ===")
print(f"dk: abs_max={dk_fused.abs().max().item():.4e}")
print(f"dv: abs_max={dv_fused.abs().max().item():.4e}")
print(f"dg: abs_max={dg_fused.abs().max().item():.4e}")
print(f"dbeta: abs_max={dbeta_fused.abs().max().item():.4e}")

# ========== Compare ==========
print("\n=== Comparison ===")
all_ok = True
for name, ref, test in [
    ("dk", dk_autograd, dk_fused),
    ("dv", dv_autograd, dv_fused),
    ("dg", dg_autograd, dg_fused),
    ("dbeta", dbeta_autograd, dbeta_fused),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    ref_max = ref.float().abs().max().item()
    rel = abs_max / max(ref_max, 1e-8)
    ok = abs_max < 1e-4
    status = "OK" if ok else "FAIL"
    print(f"  {name:6s}: abs_diff={abs_max:.4e}, ref_max={ref_max:.4e}, rel={rel:.4e} [{status}]")
    if not ok:
        all_ok = False

print(f"\n{'ALL PASSED' if all_ok else 'SOME FAILED'}")
