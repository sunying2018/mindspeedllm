#!/usr/bin/env python3
"""Directly test FLA-style kernel dv2 output."""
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
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
w = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1  # g_cumsum
do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
dv_intra = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

print(f"Inputs: q={q.shape}, k={k.shape}, w={w.shape}, g={g.shape}")
print(f"  do={do.shape}, dv_intra={dv_intra.shape}")
print(f"  All finite: q={torch.all(torch.isfinite(q)).item()}, k={torch.all(torch.isfinite(k)).item()}")
print(f"  w={torch.all(torch.isfinite(w)).item()}, g={torch.all(torch.isfinite(g)).item()}")
print(f"  do={torch.all(torch.isfinite(do)).item()}, dv_intra={torch.all(torch.isfinite(dv_intra)).item()}")

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu

dh, dh0, dv2 = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g,
    do=do, dv=dv_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print(f"\nFLA kernel outputs:")
print(f"  dh: finite={torch.all(torch.isfinite(dh)).item()}, shape={dh.shape}, abs_max={dh.abs().max().item():.4e}")
print(f"  dv2: finite={torch.all(torch.isfinite(dv2)).item()}, shape={dv2.shape}")

if not torch.all(torch.isfinite(dv2)).item():
    nan_mask = ~torch.isfinite(dv2)
    print(f"  NaN count: {nan_mask.sum().item()} / {dv2.numel()}")
    nan_idx = nan_mask.nonzero()[0]
    print(f"  First NaN at: {nan_idx.tolist()}")
    finite_vals = dv2[torch.isfinite(dv2)]
    if finite_vals.numel() > 0:
        print(f"  Finite range: [{finite_vals.min().item():.4e}, {finite_vals.max().item():.4e}]")
else:
    print(f"  dv2 range: [{dv2.min().item():.4e}, {dv2.max().item():.4e}]")
