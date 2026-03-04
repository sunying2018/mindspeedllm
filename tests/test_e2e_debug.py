#!/usr/bin/env python3
"""E2E debug: compare autograd vs manual mode, with intermediate checks."""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "0"  # Use reference for accuracy
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
q_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# ========== Autograd mode ==========
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

q = q_data.clone().requires_grad_(True)
k = k_data.clone().requires_grad_(True)
v = v_data.clone().requires_grad_(True)
g = g_data.clone().requires_grad_(True)
beta = beta_data.clone().requires_grad_(True)

o_auto, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
loss_auto = o_auto.sum()
loss_auto.backward()

dq_auto = q.grad.clone()
dk_auto = k.grad.clone()
dv_auto = v.grad.clone()
dg_auto = g.grad.clone()
dbeta_auto = beta.grad.clone()

# ========== Recompute mode (uses ChunkKDAOptimizedFunction) ==========
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "recompute"

q2 = q_data.clone().requires_grad_(True)
k2 = k_data.clone().requires_grad_(True)
v2 = v_data.clone().requires_grad_(True)
g2 = g_data.clone().requires_grad_(True)
beta2 = beta_data.clone().requires_grad_(True)

o_recomp, _ = chunk_kda_optimized(q2, k2, v2, g2, beta2, scale=scale, chunk_size=BT)
loss_recomp = o_recomp.sum()
loss_recomp.backward()

dq_recomp = q2.grad.clone()
dk_recomp = k2.grad.clone()
dv_recomp = v2.grad.clone()
dg_recomp = g2.grad.clone()
dbeta_recomp = beta2.grad.clone()

# ========== Manual mode ==========
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"

q3 = q_data.clone().requires_grad_(True)
k3 = k_data.clone().requires_grad_(True)
v3 = v_data.clone().requires_grad_(True)
g3 = g_data.clone().requires_grad_(True)
beta3 = beta_data.clone().requires_grad_(True)

o_manual, _ = chunk_kda_optimized(q3, k3, v3, g3, beta3, scale=scale, chunk_size=BT)
loss_manual = o_manual.sum()
loss_manual.backward()

dq_manual = q3.grad.clone()
dk_manual = k3.grad.clone()
dv_manual = v3.grad.clone()
dg_manual = g3.grad.clone()
dbeta_manual = beta3.grad.clone()

# ========== Compare ==========
print("=== autograd vs recompute ===")
for name, ref, test in [
    ("dq", dq_auto, dq_recomp),
    ("dk", dk_auto, dk_recomp),
    ("dv", dv_auto, dv_recomp),
    ("dg", dg_auto, dg_recomp),
    ("dbeta", dbeta_auto, dbeta_recomp),
]:
    diff = (ref.float() - test.float()).abs().max().item()
    print(f"  {name:6s}: abs_diff={diff:.4e}")

print("\n=== autograd vs manual ===")
for name, ref, test in [
    ("dq", dq_auto, dq_manual),
    ("dk", dk_auto, dk_manual),
    ("dv", dv_auto, dv_manual),
    ("dg", dg_auto, dg_manual),
    ("dbeta", dbeta_auto, dbeta_manual),
]:
    diff = (ref.float() - test.float()).abs().max().item()
    print(f"  {name:6s}: abs_diff={diff:.4e}")

print("\n=== recompute vs manual ===")
for name, ref, test in [
    ("dq", dq_recomp, dq_manual),
    ("dk", dk_recomp, dk_manual),
    ("dv", dv_recomp, dv_manual),
    ("dg", dg_recomp, dg_manual),
    ("dbeta", dbeta_recomp, dbeta_manual),
]:
    diff = (ref.float() - test.float()).abs().max().item()
    print(f"  {name:6s}: abs_diff={diff:.4e}")
