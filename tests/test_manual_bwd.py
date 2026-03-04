#!/usr/bin/env python3
"""Test manual backward mode vs autograd backward mode.

Verifies that FLA_KDA_OPTIMIZED_BWD=manual produces correct gradients
by comparing against FLA_KDA_OPTIMIZED_BWD=autograd.
"""
import sys, os

# Set manual mode
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED_V2"] = "1"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.npu.set_device(0)

# Training config (smaller for quick test)
B, T, H, K, V = 1, 512, 16, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'
dtype = torch.bfloat16

print(f"Config: B={B} T={T} H={H} K={K} V={V} BT={BT}")
print(f"BWD mode: {os.environ.get('FLA_KDA_OPTIMIZED_BWD')}")

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=dtype)
k = torch.randn(B, T, H, K, device=device, dtype=dtype)
v = torch.randn(B, T, H, V, device=device, dtype=dtype)
g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.3
beta = torch.randn(B, T, H, device=device, dtype=dtype).sigmoid()
do = torch.randn(B, T, H, V, device=device, dtype=dtype)

# ============================================================
# Test 1: Manual backward mode
# ============================================================
print("\n" + "=" * 60)
print("Test 1: Manual backward mode")
print("=" * 60)

os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

q_m = q.detach().clone().requires_grad_(True)
k_m = k.detach().clone().requires_grad_(True)
v_m = v.detach().clone().requires_grad_(True)
g_m = g.detach().clone().requires_grad_(True)
beta_m = beta.detach().clone().requires_grad_(True)

o_m, _ = chunk_kda_optimized(q_m, k_m, v_m, g_m, beta_m, scale=scale, chunk_size=BT)
print(f"  Forward output: {o_m.shape}, grad_fn={o_m.grad_fn}")
o_m.backward(do)
print(f"  Backward done!")
print(f"  dq: {q_m.grad.shape}, abs_max={q_m.grad.abs().max().item():.4e}")
print(f"  dk: {k_m.grad.shape}, abs_max={k_m.grad.abs().max().item():.4e}")
print(f"  dv: {v_m.grad.shape}, abs_max={v_m.grad.abs().max().item():.4e}")
print(f"  dg: {g_m.grad.shape}, abs_max={g_m.grad.abs().max().item():.4e}")
print(f"  dbeta: {beta_m.grad.shape}, abs_max={beta_m.grad.abs().max().item():.4e}")

# Check for NaN/Inf
for name, grad in [("dq", q_m.grad), ("dk", k_m.grad), ("dv", v_m.grad), ("dg", g_m.grad), ("dbeta", beta_m.grad)]:
    if torch.any(~torch.isfinite(grad)):
        print(f"  WARNING: {name} has NaN/Inf!")
    else:
        print(f"  {name}: all finite ✓")

# ============================================================
# Test 2: Autograd backward mode (reference)
# ============================================================
print("\n" + "=" * 60)
print("Test 2: Autograd backward mode (reference)")
print("=" * 60)

# Need to reload module with new env var
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"

# Force reimport by clearing the cached bwd_mode check
import importlib
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod
importlib.reload(opt_mod)
chunk_kda_optimized_reloaded = opt_mod.chunk_kda_optimized

q_a = q.detach().clone().requires_grad_(True)
k_a = k.detach().clone().requires_grad_(True)
v_a = v.detach().clone().requires_grad_(True)
g_a = g.detach().clone().requires_grad_(True)
beta_a = beta.detach().clone().requires_grad_(True)

o_a, _ = chunk_kda_optimized_reloaded(q_a, k_a, v_a, g_a, beta_a, scale=scale, chunk_size=BT)
print(f"  Forward output: {o_a.shape}, grad_fn={o_a.grad_fn}")
o_a.backward(do)
print(f"  Backward done!")
print(f"  dq: {q_a.grad.shape}, abs_max={q_a.grad.abs().max().item():.4e}")
print(f"  dk: {k_a.grad.shape}, abs_max={k_a.grad.abs().max().item():.4e}")
print(f"  dv: {v_a.grad.shape}, abs_max={v_a.grad.abs().max().item():.4e}")
print(f"  dg: {g_a.grad.shape}, abs_max={g_a.grad.abs().max().item():.4e}")
print(f"  dbeta: {beta_a.grad.shape}, abs_max={beta_a.grad.abs().max().item():.4e}")

# ============================================================
# Compare
# ============================================================
print("\n" + "=" * 60)
print("Comparison: Manual vs Autograd")
print("=" * 60)

# Forward output
o_diff = (o_m.detach().float() - o_a.detach().float()).abs().max().item()
print(f"  Forward output diff: {o_diff:.4e}")

# Gradients
for name, gm, ga in [
    ("dq", q_m.grad, q_a.grad),
    ("dk", k_m.grad, k_a.grad),
    ("dv", v_m.grad, v_a.grad),
    ("dg", g_m.grad, g_a.grad),
    ("dbeta", beta_m.grad, beta_a.grad),
]:
    abs_err = (gm.float() - ga.float()).abs().max().item()
    denom = ga.float().abs().max().item()
    rel_err = abs_err / (denom + 1e-8)
    print(f"  {name:6s}: abs_max={abs_err:.4e}, rel_max={rel_err:.4e}, ref_max={denom:.4e}")

print("\nDone!")
