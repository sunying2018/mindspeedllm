#!/usr/bin/env python3
"""Compare solve_chain_fused backward against autograd backward for w/u computation.

The key question: does solve_chain_bwd_fused correctly compute the gradients
that would flow through w = Akk_inv @ (kg_pos * beta) and u = Akk_inv @ (v * beta)?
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
q_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# ========== Autograd path for w/u computation ==========
# We want to compute dL/dk, dL/dv, dL/dg, dL/dbeta through the w/u computation
# given dL/dw and dL/du.

# First compute g_cumsum
g5 = g_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

# Compute Akk_inv (no grad needed for this)
from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

BC = 16
Aqk_diag = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
Akkd = torch.zeros((B, T, H, BC), device=device, dtype=torch.float32)
chunk_kda_fwd_intra_token_parallel(
    q=q_data, k=k_data, gk=g_cumsum, beta=beta_data,
    Aqk=Aqk_diag, Akk=Akkd,
    scale=scale, chunk_size=BT, sub_chunk_size=BC,
)
Akk_out = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
chunk_kda_fwd_inter_solve_fused_npu(
    q=q_data, k=k_data, g=g_cumsum, beta=beta_data,
    Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
    chunk_size=BT, sub_chunk_size=BC,
)
Akk_inv = Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous().float()

# Now compute w/u with autograd
k_ag = k_data.clone().requires_grad_(True)
v_ag = v_data.clone().requires_grad_(True)
g_ag = g_data.clone().requires_grad_(True)
beta_ag = beta_data.clone().requires_grad_(True)

# Recompute g_cumsum with grad
g5_ag = g_ag.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5_ag = g5_ag.cumsum(dim=-2)
gcs5_c_ag = torch.clamp(gcs5_ag, min=-max_exp, max=max_exp)
gexp5_ag = torch.exp(gcs5_c_ag)

k5f_ag = k_ag.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f_ag = v_ag.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
b5f_ag = beta_ag.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()

kg_pos5_ag = k5f_ag * gexp5_ag
rhs_kg5_ag = kg_pos5_ag * b5f_ag.unsqueeze(-1)
rhs_v5_ag = v5f_ag * b5f_ag.unsqueeze(-1)

# Akk_inv is treated as constant (detached)
Akk_inv_det = Akk_inv.detach()
w5_ag = torch.matmul(Akk_inv_det, rhs_kg5_ag)
u5_ag = torch.matmul(Akk_inv_det, rhs_v5_ag)

# Create fake dw, du (random gradients)
torch.manual_seed(123)
dw5 = torch.randn_like(w5_ag) * 0.1
du5 = torch.randn_like(u5_ag) * 0.1

# Compute loss = sum(w5 * dw5 + u5 * du5) to get gradients
loss = (w5_ag * dw5).sum() + (u5_ag * du5).sum()
loss.backward()

dk_autograd = k_ag.grad.clone()
dv_autograd = v_ag.grad.clone()
dg_autograd = g_ag.grad.clone()
dbeta_autograd = beta_ag.grad.clone()

print("=== Autograd gradients through w/u ===")
print(f"dk: abs_max={dk_autograd.abs().max().item():.4e}")
print(f"dv: abs_max={dv_autograd.abs().max().item():.4e}")
print(f"dg: abs_max={dg_autograd.abs().max().item():.4e}")
print(f"dbeta: abs_max={dbeta_autograd.abs().max().item():.4e}")

# ========== solve_chain_fused ==========
from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused

# Convert dw5, du5 to [B, T, H, *] format
dw_bt = dw5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
du_bt = du5.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)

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

print("\n=== solve_chain_fused gradients ===")
print(f"dk: abs_max={dk_fused.abs().max().item():.4e}")
print(f"dv: abs_max={dv_fused.abs().max().item():.4e}")
print(f"dg: abs_max={dg_fused.abs().max().item():.4e}")
print(f"dbeta: abs_max={dbeta_fused.abs().max().item():.4e}")

# ========== Compare ==========
print("\n=== Comparison ===")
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
