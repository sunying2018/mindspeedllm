#!/usr/bin/env python3
"""Test solve_chain_fused without clamp to isolate the issue."""
import torch
torch.npu.set_device(0)

device = 'npu'
B, H, NT = 1, 1, 1
BT, K, V = 4, 3, 3
T = NT * BT
max_exp = 500.0  # Effectively no clamp

torch.manual_seed(42)
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.01  # Smaller to avoid overflow
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.01
g_cumsum_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.01  # Direct g_cumsum
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# ========== Autograd ==========
k_ag = k_data.clone().requires_grad_(True)
v_ag = v_data.clone().requires_grad_(True)
gc_ag = g_cumsum_data.clone().requires_grad_(True)
beta_ag = beta_data.clone().requires_grad_(True)

gc5_ag = gc_ag.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gexp5_ag = torch.exp(gc5_ag)
eng5_ag = torch.exp(-gc5_ag)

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

dk_ag_val = k_ag.grad.clone()
dv_ag_val = v_ag.grad.clone()
dgc_ag_val = gc_ag.grad.clone()
dbeta_ag_val = beta_ag.grad.clone()

# ========== solve_chain_fused ==========
import sys
sys.path.insert(0, '/sharedata/sy/code/MindSpeed-LLM')
from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused
from einops import rearrange

dw_bt = rearrange(dw5, "b h n c k -> b (n c) h k")
du_bt = rearrange(du5, "b h n c v -> b (n c) h v")

with torch.no_grad():
    gc5 = g_cumsum_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
    gexp5 = torch.exp(gc5)
    eng5 = torch.exp(-gc5)
    k5f = k_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
    kg_pos5 = k5f * gexp5
    kg_neg5 = k5f * eng5
    b5f = beta_data.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()
    L = torch.matmul(kg_pos5 * b5f.unsqueeze(-1), kg_neg5.transpose(-1, -2)) * tril_strict
    M = torch.eye(BT, device=device) - L
    Akk_inv = torch.linalg.inv(M)

solve_result = solve_chain_bwd_fused(
    k=k_data, v=v_data, g_cumsum=g_cumsum_data, beta=beta_data,
    dw=dw_bt, du=du_bt,
    Akk_inv=Akk_inv,
    chunk_size=BT, max_exp_arg=max_exp,
)

# ========== Compare ==========
print("=== No-clamp comparison ===")
all_ok = True
for name, ref, test in [
    ("dk", dk_ag_val, solve_result["dk_solve"]),
    ("dv", dv_ag_val, solve_result["dv_solve"]),
    ("dg_cumsum", dgc_ag_val, solve_result["dg_solve"]),
    ("dbeta", dbeta_ag_val, solve_result["dbeta_solve"]),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    ref_max = ref.float().abs().max().item()
    ok = abs_max < 1e-5
    status = "OK" if ok else "FAIL"
    print(f"  {name:10s}: abs_diff={abs_max:.6e}, ref_max={ref_max:.6e} [{status}]")
    if not ok:
        all_ok = False

print(f"\n{'ALL PASSED' if all_ok else 'SOME FAILED'}")
