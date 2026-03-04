#!/usr/bin/env python3
"""Test FLA kernel with real w/u data from the training path."""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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

# Precompute w, u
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

print("=== Data ranges ===")
print(f"q:  [{q.min().item():.4f}, {q.max().item():.4f}]")
print(f"k:  [{k.min().item():.4f}, {k.max().item():.4f}]")
print(f"w:  [{w.min().item():.4f}, {w.max().item():.4f}], abs_max={w.abs().max().item():.4f}")
print(f"u:  [{u.min().item():.4f}, {u.max().item():.4f}], abs_max={u.abs().max().item():.4f}")
print(f"g_cumsum: [{g_cumsum.min().item():.4f}, {g_cumsum.max().item():.4f}]")
print(f"do: [{do.min().item():.4f}, {do.max().item():.4f}]")

# Compute dv_new_intra
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import chunk_kda_state_fwd_cache_ref
from einops import rearrange

q5f = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
kg_neg5 = k5f * torch.exp(-gcs5_c)
Aqk5 = torch.matmul(q5f * gexp5, kg_neg5.transpose(-1, -2))
tril_mask_diag = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=0)
Aqk5 = Aqk5 * tril_mask_diag

cache = chunk_kda_state_fwd_cache_ref(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v").to(v.dtype)
dv_new_intra, dAqk = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale=scale, chunk_size=BT)

print(f"dv_new_intra: [{dv_new_intra.min().item():.4f}, {dv_new_intra.max().item():.4f}]")

# Test FLA kernel directly
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu

dh, dh0, dv2 = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g_cumsum,
    do=do, dv=dv_new_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print(f"\n=== FLA kernel with real data ===")
print(f"dh: finite={torch.all(torch.isfinite(dh)).item()}")
print(f"dv2: finite={torch.all(torch.isfinite(dv2)).item()}")

if not torch.all(torch.isfinite(dv2)).item():
    nan_mask = ~torch.isfinite(dv2)
    print(f"NaN count: {nan_mask.sum().item()} / {dv2.numel()}")
    
    # Check per-chunk
    dv2_5 = dv2.reshape(B, NT, BT, H, V)
    for n in range(NT):
        chunk_nan = (~torch.isfinite(dv2_5[:, n])).sum().item()
        chunk_total = dv2_5[:, n].numel()
        print(f"  Chunk {n}: NaN={chunk_nan}/{chunk_total}")
    
    # Check dh per-chunk
    for n in range(NT):
        dh_nan = (~torch.isfinite(dh[:, n])).sum().item()
        dh_total = dh[:, n].numel()
        if dh_nan > 0:
            print(f"  dh chunk {n}: NaN={dh_nan}/{dh_total}, abs_max(finite)={dh[:, n][torch.isfinite(dh[:, n])].abs().max().item():.4e}")

    # The kernel processes chunks in reverse. NaN in dh propagates forward.
    # Check if the issue starts at the last chunk (processed first).
    print(f"\n  dh chunk 1 (processed first): finite={torch.all(torch.isfinite(dh[:, 1])).item()}")
    print(f"  dh chunk 0 (processed second): finite={torch.all(torch.isfinite(dh[:, 0])).item()}")
    
    # Check intermediate values: what's the magnitude of w?
    # The kernel does: dh -= w^T @ dv, if w is large and dv is large, dh can overflow in bf16
    print(f"\n  w abs_max: {w.abs().max().item():.4e}")
    print(f"  dv_new_intra abs_max: {dv_new_intra.abs().max().item():.4e}")
    
    # Check if w * dv would overflow bf16 (max ~65504)
    w_max = w.abs().max().item()
    dv_max = dv_new_intra.abs().max().item()
    print(f"  w_max * dv_max * BT = {w_max * dv_max * BT:.4e} (bf16 max=65504)")
