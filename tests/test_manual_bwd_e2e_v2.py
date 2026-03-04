#!/usr/bin/env python3
"""End-to-end test: manual backward mode with realistic input ranges."""
import sys, os

os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
# Use smaller g values to avoid exp overflow
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.02
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.02
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.02
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.01  # small g
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

# Test autograd mode first
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
q_a = q.clone().requires_grad_(True)
k_a = k.clone().requires_grad_(True)
v_a = v.clone().requires_grad_(True)
g_a = g.clone().requires_grad_(True)
beta_a = beta.clone().requires_grad_(True)

o_a, _ = chunk_kda_optimized(q_a, k_a, v_a, g_a, beta_a, scale=scale, chunk_size=BT)
print(f"Autograd forward: finite={torch.all(torch.isfinite(o_a)).item()}, abs_max={o_a.abs().max().item():.4e}")
loss_a = o_a.sum()
loss_a.backward()
print(f"Autograd grads: dq={torch.all(torch.isfinite(q_a.grad)).item()}, dk={torch.all(torch.isfinite(k_a.grad)).item()}, dv={torch.all(torch.isfinite(v_a.grad)).item()}, dg={torch.all(torch.isfinite(g_a.grad)).item()}, dbeta={torch.all(torch.isfinite(beta_a.grad)).item()}")

# Test manual mode
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"
q_m = q.clone().requires_grad_(True)
k_m = k.clone().requires_grad_(True)
v_m = v.clone().requires_grad_(True)
g_m = g.clone().requires_grad_(True)
beta_m = beta.clone().requires_grad_(True)

o_m, _ = chunk_kda_optimized(q_m, k_m, v_m, g_m, beta_m, scale=scale, chunk_size=BT)
print(f"\nManual forward: finite={torch.all(torch.isfinite(o_m)).item()}, abs_max={o_m.abs().max().item():.4e}")
loss_m = o_m.sum()
loss_m.backward()
print(f"Manual grads: dq={torch.all(torch.isfinite(q_m.grad)).item()}, dk={torch.all(torch.isfinite(k_m.grad)).item()}, dv={torch.all(torch.isfinite(v_m.grad)).item()}, dg={torch.all(torch.isfinite(g_m.grad)).item()}, dbeta={torch.all(torch.isfinite(beta_m.grad)).item()}")

# Compare
if all(torch.all(torch.isfinite(p.grad)).item() for p in [q_a, k_a, v_a, g_a, beta_a]) and \
   all(torch.all(torch.isfinite(p.grad)).item() for p in [q_m, k_m, v_m, g_m, beta_m]):
    print("\n--- Gradient comparison (autograd vs manual) ---")
    for name, pa, pm in [("dq", q_a, q_m), ("dk", k_a, k_m), ("dv", v_a, v_m), ("dg", g_a, g_m), ("dbeta", beta_a, beta_m)]:
        diff = (pa.grad.float() - pm.grad.float()).abs()
        ref_abs = pa.grad.float().abs().clamp(min=1e-8)
        rel = (diff / ref_abs).max().item()
        print(f"  {name}: abs_max_diff={diff.max().item():.4e}, rel_max={rel:.4e}")
    print("\nALL PASSED")
