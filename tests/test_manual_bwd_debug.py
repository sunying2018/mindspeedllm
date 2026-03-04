#!/usr/bin/env python3
"""Debug manual backward NaN issue with small inputs."""
import sys, os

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
os.environ["FLA_KDA_DEBUG_FUSED"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

print(f"Config: B={B} T={T} H={H} K={K} V={V} BT={BT}")

torch.manual_seed(42)
# Use small values to avoid numerical issues
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()
do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

q_m = q.detach().clone().requires_grad_(True)
k_m = k.detach().clone().requires_grad_(True)
v_m = v.detach().clone().requires_grad_(True)
g_m = g.detach().clone().requires_grad_(True)
beta_m = beta.detach().clone().requires_grad_(True)

print("\nForward...")
o_m, _ = chunk_kda_optimized(q_m, k_m, v_m, g_m, beta_m, scale=scale, chunk_size=BT)
print(f"Output: shape={o_m.shape}, finite={torch.all(torch.isfinite(o_m)).item()}")
print(f"  o range: [{o_m.min().item():.4e}, {o_m.max().item():.4e}]")

print("\nBackward...")
o_m.backward(do)

for name, param in [("dq", q_m), ("dk", k_m), ("dv", v_m), ("dg", g_m), ("dbeta", beta_m)]:
    g = param.grad
    finite = torch.all(torch.isfinite(g)).item()
    print(f"  {name}: finite={finite}, range=[{g.min().item():.4e}, {g.max().item():.4e}]")
