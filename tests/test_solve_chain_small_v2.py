#!/usr/bin/env python3
"""Small-scale test of solve_chain_fused vs autograd, with proper g_cumsum handling."""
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

# ========== Autograd: use g_cumsum as input (not raw g) ==========
# This way autograd gives us dL/d(g_cumsum) directly
g5 = g_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum_data = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

k_ag = k_data.clone().requires_grad_(True)
v_ag = v_data.clone().requires_grad_(True)
gc_ag = g_cumsum_data.clone().requires_grad_(True)  # Use g_cumsum as leaf
beta_ag = beta_data.clone().requires_grad_(True)

gc5_ag = gc_ag.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gc5_c_ag = torch.clamp(gc5_ag, min=-max_exp, max=max_exp)
gexp5_ag = torch.exp(gc5_c_ag)
eng5_ag = torch.exp(-gc5_c_ag)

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
dgc_ag_val = gc_ag.grad.clone()  # This is dL/d(g_cumsum)
dbeta_ag_val = beta_ag.grad.clone()

# ========== solve_chain_fused ==========
import sys
sys.path.insert(0, '/sharedata/sy/code/MindSpeed-LLM')
from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused
from einops import rearrange

dw_bt = rearrange(dw5, "b h n c k -> b (n c) h k")
du_bt = rearrange(du5, "b h n c v -> b (n c) h v")

with torch.no_grad():
    gc5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
    gexp5 = torch.exp(gc5_c)
    eng5 = torch.exp(-gc5_c)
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

dk_fused = solve_result["dk_solve"]
dv_fused = solve_result["dv_solve"]
dgc_fused = solve_result["dg_solve"]  # This should be dL/d(g_cumsum)
dbeta_fused = solve_result["dbeta_solve"]

# ========== Compare ==========
print("=== Comparison (autograd vs solve_chain_fused) ===")
print("Both should give dL/d(g_cumsum), not dL/d(g)")
all_ok = True
for name, ref, test in [
    ("dk", dk_ag_val, dk_fused),
    ("dv", dv_ag_val, dv_fused),
    ("dg_cumsum", dgc_ag_val, dgc_fused),
    ("dbeta", dbeta_ag_val, dbeta_fused),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    ref_max = ref.float().abs().max().item()
    ok = abs_max < 1e-5
    status = "OK" if ok else "FAIL"
    print(f"  {name:10s}: abs_diff={abs_max:.6e}, ref_max={ref_max:.6e} [{status}]")
    if not ok:
        all_ok = False
        print(f"    ref:  {ref.flatten()[:12].tolist()}")
        print(f"    test: {test.flatten()[:12].tolist()}")

print(f"\n{'ALL PASSED' if all_ok else 'SOME FAILED'}")
