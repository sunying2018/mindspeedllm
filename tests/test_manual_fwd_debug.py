#!/usr/bin/env python3
"""Debug: check manual mode forward step by step."""
import sys, os

os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# First test: autograd mode (should work)
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized, chunk_kda_fwd_optimized

o_auto, _ = chunk_kda_fwd_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
print(f"Autograd forward: finite={torch.all(torch.isfinite(o_auto)).item()}, abs_max={o_auto.abs().max().item():.4e}")

# Now test: manual mode forward (FusedMainLoopFunction.forward)
# The manual mode calls chunk_kda_fwd_optimized inside no_grad, then
# calls FusedMainLoopFunction.apply with precomputed tensors.
# Let's trace what happens.

from megatron.ext.fla_kda.ops.triton_chunk.fused_main_loop_training import chunk_kda_fwd_fused_main_loop_training
from megatron.ext.fla_kda.ops.triton_chunk.optimized import _get_chunk_masks, _USE_FUSED_INTER_SOLVE

NT = T // BT
max_exp = 50.0
_, _, eye_m, tril_mask_strict_m, tril_mask_diag_m = _get_chunk_masks(BT, q.device)

q5f = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
k5f = k.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f = v.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
g5f = g.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
b5f = beta.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()

gcs5 = g5f.cumsum(dim=-2)
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c)
eng5 = torch.exp(-gcs5_c)
kg_pos5 = k5f * gexp5
kg_neg5 = k5f * eng5

# Akk_inv
from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

BC = 16
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
Aqk_diag = torch.zeros((B, T, H, BT), device=device, dtype=q.dtype)
Akkd = torch.zeros((B, T, H, BC), device=device, dtype=torch.float32)
chunk_kda_fwd_intra_token_parallel(
    q=q, k=k, gk=g_cumsum, beta=beta,
    Aqk=Aqk_diag, Akk=Akkd,
    scale=scale, chunk_size=BT, sub_chunk_size=BC,
)
Akk_out = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
chunk_kda_fwd_inter_solve_fused_npu(
    q=q, k=k, g=g_cumsum, beta=beta,
    Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
    chunk_size=BT, sub_chunk_size=BC,
)
invM = Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous().float()

rhs_kg5 = kg_pos5 * b5f.unsqueeze(-1)
rhs_v5 = v5f * b5f.unsqueeze(-1)
w5 = torch.matmul(invM, rhs_kg5)
u5 = torch.matmul(invM, rhs_v5)

Aqk5 = torch.matmul(q5f * gexp5, kg_neg5.transpose(-1, -2)) * tril_mask_diag_m

print(f"\nPrecomputed tensors:")
print(f"  w5: finite={torch.all(torch.isfinite(w5)).item()}, abs_max={w5.abs().max().item():.4e}")
print(f"  u5: finite={torch.all(torch.isfinite(u5)).item()}, abs_max={u5.abs().max().item():.4e}")
print(f"  gcs5: finite={torch.all(torch.isfinite(gcs5)).item()}, abs_max={gcs5.abs().max().item():.4e}")
print(f"  kg_neg5: finite={torch.all(torch.isfinite(kg_neg5)).item()}, abs_max={kg_neg5.abs().max().item():.4e}")
print(f"  Aqk5: finite={torch.all(torch.isfinite(Aqk5)).item()}, abs_max={Aqk5.abs().max().item():.4e}")
print(f"  invM: finite={torch.all(torch.isfinite(invM)).item()}, abs_max={invM.abs().max().item():.4e}")

# Now call FusedMainLoopFunction forward
from megatron.ext.fla_kda.ops.triton_chunk.fused_main_loop import chunk_kda_fwd_fused_main_loop

q_scaled = q * scale
o_fused, _ = chunk_kda_fwd_fused_main_loop(
    q=q_scaled, w=w5, u=u5, gcs=gcs5, kg_neg=kg_neg5,
    scale=scale, initial_state=None, output_final_state=False,
    chunk_size=BT,
)
print(f"\nFused main loop output: finite={torch.all(torch.isfinite(o_fused)).item()}, abs_max={o_fused.abs().max().item():.4e}")

# Compare
if torch.all(torch.isfinite(o_fused)).item() and torch.all(torch.isfinite(o_auto)).item():
    diff = (o_fused.float() - o_auto.float()).abs()
    print(f"Diff vs autograd: abs_max={diff.max().item():.4e}")
