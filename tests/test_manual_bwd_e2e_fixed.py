#!/usr/bin/env python3
"""End-to-end test: manual backward mode vs autograd mode.

Verifies that FusedMainLoopFunction.backward produces correct gradients
by comparing against PyTorch autograd on the same forward computation.
"""
import sys, os

os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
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

print("=== Autograd mode ===")
print(f"o: finite={torch.all(torch.isfinite(o_auto)).item()}, abs_max={o_auto.abs().max().item():.4e}")
print(f"dq: finite={torch.all(torch.isfinite(dq_auto)).item()}, abs_max={dq_auto.abs().max().item():.4e}")
print(f"dk: finite={torch.all(torch.isfinite(dk_auto)).item()}, abs_max={dk_auto.abs().max().item():.4e}")
print(f"dv: finite={torch.all(torch.isfinite(dv_auto)).item()}, abs_max={dv_auto.abs().max().item():.4e}")
print(f"dg: finite={torch.all(torch.isfinite(dg_auto)).item()}, abs_max={dg_auto.abs().max().item():.4e}")
print(f"dbeta: finite={torch.all(torch.isfinite(dbeta_auto)).item()}, abs_max={dbeta_auto.abs().max().item():.4e}")

# ========== Manual mode ==========
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"

q2 = q_data.clone().requires_grad_(True)
k2 = k_data.clone().requires_grad_(True)
v2 = v_data.clone().requires_grad_(True)
g2 = g_data.clone().requires_grad_(True)
beta2 = beta_data.clone().requires_grad_(True)

o_manual, _ = chunk_kda_optimized(q2, k2, v2, g2, beta2, scale=scale, chunk_size=BT)
loss_manual = o_manual.sum()
loss_manual.backward()

dq_manual = q2.grad.clone()
dk_manual = k2.grad.clone()
dv_manual = v2.grad.clone()
dg_manual = g2.grad.clone()
dbeta_manual = beta2.grad.clone()

print("\n=== Manual mode ===")
print(f"o: finite={torch.all(torch.isfinite(o_manual)).item()}, abs_max={o_manual.abs().max().item():.4e}")
print(f"dq: finite={torch.all(torch.isfinite(dq_manual)).item()}, abs_max={dq_manual.abs().max().item():.4e}")
print(f"dk: finite={torch.all(torch.isfinite(dk_manual)).item()}, abs_max={dk_manual.abs().max().item():.4e}")
print(f"dv: finite={torch.all(torch.isfinite(dv_manual)).item()}, abs_max={dv_manual.abs().max().item():.4e}")
print(f"dg: finite={torch.all(torch.isfinite(dg_manual)).item()}, abs_max={dg_manual.abs().max().item():.4e}")
print(f"dbeta: finite={torch.all(torch.isfinite(dbeta_manual)).item()}, abs_max={dbeta_manual.abs().max().item():.4e}")

# ========== Compare ==========
print("\n=== Comparison (autograd vs manual) ===")
all_ok = True
for name, ref, test in [
    ("o", o_auto, o_manual),
    ("dq", dq_auto, dq_manual),
    ("dk", dk_auto, dk_manual),
    ("dv", dv_auto, dv_manual),
    ("dg", dg_auto, dg_manual),
    ("dbeta", dbeta_auto, dbeta_manual),
]:
    diff = (ref.float() - test.float()).abs()
    abs_max = diff.max().item()
    denom = ref.float().abs().clamp(min=1e-8)
    rel_max = (diff / denom).max().item()
    ok = torch.all(torch.isfinite(test)).item() and abs_max < 0.1
    status = "OK" if ok else "FAIL"
    print(f"  {name:6s}: abs_max_diff={abs_max:.4e}, rel_max={rel_max:.4e} [{status}]")
    if not ok:
        all_ok = False

print(f"\n{'ALL PASSED' if all_ok else 'SOME FAILED'}")
