#!/usr/bin/env python3
"""End-to-end test: manual backward mode produces finite gradients."""
import sys, os

os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"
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
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32, requires_grad=True)
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid().requires_grad_(True)

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

print("Running manual backward mode...")
o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
print(f"Forward output: finite={torch.all(torch.isfinite(o)).item()}, shape={o.shape}")

loss = o.sum()
loss.backward()

print(f"\nGradients:")
print(f"  dq: finite={torch.all(torch.isfinite(q.grad)).item()}, abs_max={q.grad.abs().max().item():.4e}")
print(f"  dk: finite={torch.all(torch.isfinite(k.grad)).item()}, abs_max={k.grad.abs().max().item():.4e}")
print(f"  dv: finite={torch.all(torch.isfinite(v.grad)).item()}, abs_max={v.grad.abs().max().item():.4e}")
print(f"  dg: finite={torch.all(torch.isfinite(g.grad)).item()}, abs_max={g.grad.abs().max().item():.4e}")
print(f"  dbeta: finite={torch.all(torch.isfinite(beta.grad)).item()}, abs_max={beta.grad.abs().max().item():.4e}")

all_finite = all(torch.all(torch.isfinite(p.grad)).item() for p in [q, k, v, g, beta])
print(f"\n{'ALL GRADIENTS FINITE' if all_finite else 'SOME GRADIENTS HAVE NaN'}")

# Compare with autograd mode
if all_finite:
    print("\n--- Comparing with autograd mode ---")
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    q2 = q.data.clone().requires_grad_(True)
    k2 = k.data.clone().requires_grad_(True)
    v2 = v.data.clone().requires_grad_(True)
    g2 = g.data.clone().requires_grad_(True)
    beta2 = beta.data.clone().requires_grad_(True)

    o2, _ = chunk_kda_optimized(q2, k2, v2, g2, beta2, scale=scale, chunk_size=BT)
    loss2 = o2.sum()
    loss2.backward()

    for name, p1, p2 in [("dq", q, q2), ("dk", k, k2), ("dv", v, v2), ("dg", g, g2), ("dbeta", beta, beta2)]:
        diff = (p1.grad.float() - p2.grad.float()).abs()
        ref_abs = p2.grad.float().abs().clamp(min=1e-8)
        print(f"  {name}: abs_max_diff={diff.max().item():.4e}, rel_max={( diff / ref_abs).max().item():.4e}")
