#!/usr/bin/env python3
"""Check if invM has grad_fn in autograd mode."""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32, requires_grad=True) * 0.1
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid().requires_grad_(True)

# Monkey-patch to capture invM
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_module
_orig_fwd = opt_module.chunk_kda_fwd_optimized

captured = {}
def patched_fwd(*args, **kwargs):
    # Hook into the function to capture invM
    result = _orig_fwd(*args, **kwargs)
    return result

# Instead, let's just check by looking at intermediate tensors
# Run forward and check w5's grad_fn
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized

o, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
print(f"o.grad_fn: {o.grad_fn}")
print(f"o.requires_grad: {o.requires_grad}")

# Check if backward works
loss = o.sum()
loss.backward()

print(f"\nk.grad is not None: {k.grad is not None}")
if k.grad is not None:
    print(f"k.grad abs_max: {k.grad.abs().max().item():.4e}")
print(f"v.grad is not None: {v.grad is not None}")
if v.grad is not None:
    print(f"v.grad abs_max: {v.grad.abs().max().item():.4e}")
print(f"beta.grad is not None: {beta.grad is not None}")
if beta.grad is not None:
    print(f"beta.grad abs_max: {beta.grad.abs().max().item():.4e}")
