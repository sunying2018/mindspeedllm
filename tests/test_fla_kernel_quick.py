#!/usr/bin/env python3
"""Quick test: FLA kernel dh/dv2 correctness vs reference, isolating the kernel."""
import sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 2, 56, 56
BT = 64
NT = T // BT
scale = K ** -0.5
device = 'npu'
max_exp = 50.0

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import _chunk_kda_state_bwd_ref_impl
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu

# Use small random inputs
torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device) * 0.1
k = torch.randn(B, T, H, K, device=device) * 0.1
w = torch.randn(B, T, H, K, device=device) * 0.1
g = torch.randn(B, T, H, K, device=device) * 0.1  # g_cumsum
u = torch.randn(B, T, H, V, device=device) * 0.1
do = torch.randn(B, T, H, V, device=device) * 0.1
dv_intra = torch.randn(B, T, H, V, device=device) * 0.1

# Reference
ref = _chunk_kda_state_bwd_ref_impl(
    q=q, k=k, g=g, w=w, u=u,
    do=do, dv_new_intra=dv_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

# Triton FLA kernel
dh, dh0, dv2 = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g,
    do=do, dv=dv_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print("=== FLA kernel vs reference (fp32 inputs) ===")
print(f"dh: finite={torch.all(torch.isfinite(dh)).item()}, shape={dh.shape}")
print(f"dv2: finite={torch.all(torch.isfinite(dv2)).item()}, shape={dv2.shape}")

ref_dv = ref["dv_new_total"].float()
tri_dv = dv2.float()
if torch.all(torch.isfinite(tri_dv)).item():
    diff = (ref_dv - tri_dv).abs()
    print(f"dv2 max abs diff: {diff.max().item():.6e}")
else:
    nan_count = (~torch.isfinite(tri_dv)).sum().item()
    print(f"dv2 has {nan_count}/{tri_dv.numel()} NaN values")

# Now try bf16 inputs
print("\n=== FLA kernel vs reference (bf16 inputs) ===")
q16 = q.to(torch.bfloat16)
k16 = k.to(torch.bfloat16)
w16 = w.to(torch.bfloat16)
g16 = g.to(torch.bfloat16)
u16 = u.to(torch.bfloat16)
do16 = do.to(torch.bfloat16)
dv16 = dv_intra.to(torch.bfloat16)

ref16 = _chunk_kda_state_bwd_ref_impl(
    q=q16, k=k16, g=g16, w=w16, u=u16,
    do=do16, dv_new_intra=dv16,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

dh16, _, dv2_16 = chunk_kda_state_bwd_dhu(
    q=q16, k=k16, w=w16, gk=g16,
    do=do16, dv=dv16,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print(f"dh: finite={torch.all(torch.isfinite(dh16)).item()}")
print(f"dv2: finite={torch.all(torch.isfinite(dv2_16)).item()}")
if torch.all(torch.isfinite(dv2_16)).item():
    diff16 = (ref16["dv_new_total"].float() - dv2_16.float()).abs()
    print(f"dv2 max abs diff: {diff16.max().item():.6e}")
else:
    nan_count = (~torch.isfinite(dv2_16)).sum().item()
    print(f"dv2 has {nan_count}/{dv2_16.numel()} NaN values")
