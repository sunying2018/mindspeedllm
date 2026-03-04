#!/usr/bin/env python3
"""Test FLA kernel with bf16 inputs to check if dtype is the issue."""
import sys, os
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'
max_exp = 50.0

torch.manual_seed(42)
# Test with bf16 inputs
q = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
k = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
w = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
g = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
do = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
dv_intra = (torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)

print(f"Input dtype: {q.dtype}")

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu

dh, dh0, dv2 = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g,
    do=do, dv=dv_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print(f"\nWith bf16 inputs:")
print(f"  dh: finite={torch.all(torch.isfinite(dh)).item()}, abs_max={dh[torch.isfinite(dh)].abs().max().item():.4e}")
print(f"  dv2: finite={torch.all(torch.isfinite(dv2)).item()}")
if torch.all(torch.isfinite(dv2)).item():
    print(f"  dv2 range: [{dv2.min().item():.4e}, {dv2.max().item():.4e}]")
else:
    nan_count = (~torch.isfinite(dv2)).sum().item()
    print(f"  NaN count: {nan_count} / {dv2.numel()}")

# Now test with fp32 inputs but cast to bf16 inside
print("\n--- Testing with fp32 inputs ---")
q32 = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k32 = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
w32 = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
g32 = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
do32 = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
dv32 = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

dh32, _, dv2_32 = chunk_kda_state_bwd_dhu(
    q=q32, k=k32, w=w32, gk=g32,
    do=do32, dv=dv32,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print(f"  dh: finite={torch.all(torch.isfinite(dh32)).item()}")
print(f"  dv2: finite={torch.all(torch.isfinite(dv2_32)).item()}")
if not torch.all(torch.isfinite(dv2_32)).item():
    nan_count = (~torch.isfinite(dv2_32)).sum().item()
    print(f"  NaN count: {nan_count} / {dv2_32.numel()}")
