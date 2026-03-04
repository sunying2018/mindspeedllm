#!/usr/bin/env python3
"""Debug: test state_bwd_optimized_v2 vs reference."""
import sys, os

os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED_V2"] = "1"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from einops import rearrange

torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
NT = T // BT
scale = K ** -0.5
device = 'npu'
max_exp = 50.0

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()
do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

# Precompute
from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

g5 = g.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

BC = 16
Aqk_diag = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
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
Akk_inv = Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous().float()

k5f = k.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f = v.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
b5f = beta.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c)
kg_pos5 = k5f * gexp5
rhs_kg5 = kg_pos5 * b5f.unsqueeze(-1)
rhs_v5 = v5f * b5f.unsqueeze(-1)
w5 = torch.matmul(Akk_inv, rhs_kg5)
u5 = torch.matmul(Akk_inv, rhs_v5)
w = w5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
u = u5.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)

# dAv
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv
kg_neg5 = k5f * torch.exp(-gcs5_c)
q5f = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
Aqk5 = torch.matmul(q5f * gexp5, kg_neg5.transpose(-1, -2))
tril_mask_diag = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=0)
Aqk5 = Aqk5 * tril_mask_diag

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import chunk_kda_state_fwd_cache_ref
cache = chunk_kda_state_fwd_cache_ref(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v").to(v.dtype)
dv_new_intra, dAqk = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale=scale, chunk_size=BT)

# Test optimized v2
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_optimized_v2 import chunk_kda_state_bwd_optimized_v2

state_grads_opt = chunk_kda_state_bwd_optimized_v2(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    do=do, dv_new_intra=dv_new_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

print("Optimized V2 state_bwd results:")
for key in state_grads_opt:
    val = state_grads_opt[key]
    if isinstance(val, torch.Tensor):
        finite = torch.all(torch.isfinite(val)).item()
        print(f"  {key}: finite={finite}, range=[{val.min().item():.4e}, {val.max().item():.4e}]")

# Test reference
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import _chunk_kda_state_bwd_ref_impl
state_grads_ref = _chunk_kda_state_bwd_ref_impl(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    do=do, dv_new_intra=dv_new_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

print("\nReference state_bwd results:")
for key in state_grads_ref:
    val = state_grads_ref[key]
    if isinstance(val, torch.Tensor):
        finite = torch.all(torch.isfinite(val)).item()
        print(f"  {key}: finite={finite}, range=[{val.min().item():.4e}, {val.max().item():.4e}]")

# Compare
print("\nComparison (opt vs ref):")
for key in ["dq_add", "dk_add", "dg_add", "dw", "du"]:
    opt = state_grads_opt[key]
    ref = state_grads_ref[key]
    if torch.all(torch.isfinite(opt)).item() and torch.all(torch.isfinite(ref)).item():
        diff = (opt.float() - ref.float()).abs().max().item()
        print(f"  {key}: abs_max_diff={diff:.4e}")
    else:
        print(f"  {key}: SKIP (NaN present)")
