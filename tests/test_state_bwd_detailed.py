#!/usr/bin/env python3
"""Detailed comparison of state_bwd_optimized_v2 vs reference, step by step."""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "0"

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

# Precompute w, u (same as before)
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

# ========== Reference ==========
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import _chunk_kda_state_bwd_ref_impl
ref = _chunk_kda_state_bwd_ref_impl(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    do=do, dv_new_intra=dv_new_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

# ========== Optimized v2 ==========
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_optimized_v2 import chunk_kda_state_bwd_optimized_v2
opt = chunk_kda_state_bwd_optimized_v2(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    do=do, dv_new_intra=dv_new_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

# ========== Compare each output ==========
print("=== Output comparison ===")
for key in ["dq_add", "dk_add", "dg_add", "dw", "du", "dv_new_total"]:
    r = ref[key].float()
    o = opt[key].float()
    diff = (r - o).abs()
    abs_max = diff.max().item()
    r_max = r.abs().max().item()
    o_max = o.abs().max().item()
    print(f"  {key:15s}: ref_max={r_max:.4e}, opt_max={o_max:.4e}, abs_diff={abs_max:.4e}")

# Now let's trace the issue: run the optimized v2 step by step manually
# and compare intermediate values against reference
print("\n=== Step-by-step comparison ===")

# Get Triton kernel outputs
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu
dh_triton, _, dv2_triton = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g_cumsum,
    do=do, dv=dv_new_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

# Reference also computes dS per chunk - let's extract it
# Run reference manually to get per-chunk dS
def _bhntc(x, last):
    x = x.float()
    return x.view(B, NT, BT, H, last).permute(0, 3, 1, 2, 4).contiguous()

doh = _bhntc(do, V)
dvh_intra = _bhntc(dv_new_intra, V)
qh = _bhntc(q, K) * float(scale)
wh = _bhntc(w, K)

cache_ref = chunk_kda_state_fwd_cache_ref(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)
S_list = cache_ref["S_list"]
qg_all = cache_ref["qg"]
vnew_all = cache_ref["v_new"]
kg_all = cache_ref["kg"]
gh_c = cache_ref["gh_c"]
gexp = cache_ref["gexp"]

# Run reference backward manually, collecting dS at each step
dS_ref_list = []
dv_total_ref_list = []
dS = torch.zeros((B, H, K, V), device=device, dtype=torch.float32)

for n in range(NT - 1, -1, -1):
    dS_ref_list.append(dS.clone())
    
    S_prev = S_list[n]
    qg = qg_all[:, :, n]
    v_new = vnew_all[:, :, n]
    kg = kg_all[:, :, n]
    g_last = gh_c[:, :, n, -1, :]
    exp_glast = torch.exp(g_last)
    do_chunk = doh[:, :, n]

    dS_prev = torch.matmul(qg.transpose(-1, -2), do_chunk)
    dv_from_state = torch.matmul(kg, dS)
    dkg = torch.matmul(v_new, dS.transpose(-1, -2))
    dS_prev = dS_prev + dS * exp_glast.unsqueeze(-1)
    
    dg_last = torch.sum(dS * (S_prev * exp_glast.unsqueeze(-1)), dim=-1)
    tmp = dkg * kg
    dg_last = dg_last + torch.sum(tmp, dim=-2)
    
    dv_total = dvh_intra[:, :, n] + dv_from_state
    dv_total_ref_list.append(dv_total.clone())
    
    dS_prev = dS_prev + -torch.matmul(wh[:, :, n].transpose(-1, -2), dv_total)
    dS = dS_prev

dS_ref_list.reverse()
dv_total_ref_list.reverse()

# Compare dh from Triton vs dS from reference
dh_reshaped = dh_triton.permute(0, 2, 1, 3, 4).contiguous()  # [B, H, NT, K, V]

print("\nPer-chunk dS comparison (Triton dh vs reference dS):")
for n in range(NT):
    triton_dh_n = dh_reshaped[:, :, n]  # [B, H, K, V]
    ref_dS_n = dS_ref_list[n]  # [B, H, K, V]
    diff = (triton_dh_n - ref_dS_n).abs().max().item()
    print(f"  Chunk {n}: abs_diff={diff:.4e}, triton_max={triton_dh_n.abs().max().item():.4e}, ref_max={ref_dS_n.abs().max().item():.4e}")

# Compare dv2 from Triton vs dv_total from reference
dv2h = _bhntc(dv2_triton, V)
print("\nPer-chunk dv_total comparison (Triton dv2 vs reference dv_total):")
for n in range(NT):
    triton_dv2_n = dv2h[:, :, n]  # [B, H, BT, V]
    ref_dvt_n = dv_total_ref_list[n]  # [B, H, BT, V]
    diff = (triton_dv2_n - ref_dvt_n).abs().max().item()
    print(f"  Chunk {n}: abs_diff={diff:.4e}, triton_max={triton_dv2_n.abs().max().item():.4e}, ref_max={ref_dvt_n.abs().max().item():.4e}")
