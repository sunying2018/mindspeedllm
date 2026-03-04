#!/usr/bin/env python3
"""Numerical gradient check to verify which backward mode is more correct.

Uses finite differences to compute the true gradient, then compares against
autograd and manual modes.
"""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

# Small size for numerical gradient
B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
q_data = torch.randn(B, T, H, K, device=device, dtype=torch.float64) * 0.1
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float64) * 0.1
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float64) * 0.1
g_data = torch.randn(B, T, H, K, device=device, dtype=torch.float64) * 0.1
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float64).sigmoid()

def forward_fn(q, k, v, g, beta):
    """Forward function using chunk_kda_optimized."""
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized
    o, _ = chunk_kda_optimized(q.float(), k.float(), v.float(), g.float(), beta.float(), scale=scale, chunk_size=BT)
    return o.sum().double()

# Numerical gradient for dk (check a few elements)
eps = 1e-4
print("=== Numerical gradient check for dk ===")
num_checks = 5
for idx in range(num_checks):
    # Pick a random element
    torch.manual_seed(idx)
    b_i = 0
    t_i = torch.randint(0, T, (1,)).item()
    h_i = torch.randint(0, H, (1,)).item()
    k_i = torch.randint(0, K, (1,)).item()
    
    k_plus = k_data.clone()
    k_plus[b_i, t_i, h_i, k_i] += eps
    k_minus = k_data.clone()
    k_minus[b_i, t_i, h_i, k_i] -= eps
    
    f_plus = forward_fn(q_data, k_plus, v_data, g_data, beta_data)
    f_minus = forward_fn(q_data, k_minus, v_data, g_data, beta_data)
    
    dk_numerical = (f_plus - f_minus) / (2 * eps)
    
    # Autograd
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    k_ag = k_data.float().clone().requires_grad_(True)
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized
    o_ag, _ = chunk_kda_optimized(q_data.float(), k_ag, v_data.float(), g_data.float(), beta_data.float(), scale=scale, chunk_size=BT)
    o_ag.sum().backward()
    dk_autograd = k_ag.grad[b_i, t_i, h_i, k_i].item()
    
    # Manual
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"
    k_mn = k_data.float().clone().requires_grad_(True)
    o_mn, _ = chunk_kda_optimized(q_data.float(), k_mn, v_data.float(), g_data.float(), beta_data.float(), scale=scale, chunk_size=BT)
    o_mn.sum().backward()
    dk_manual = k_mn.grad[b_i, t_i, h_i, k_i].item()
    
    print(f"  [{b_i},{t_i},{h_i},{k_i}]: numerical={dk_numerical.item():.6e}, autograd={dk_autograd:.6e}, manual={dk_manual:.6e}")
    print(f"    autograd_err={abs(dk_autograd - dk_numerical.item()):.6e}, manual_err={abs(dk_manual - dk_numerical.item()):.6e}")
