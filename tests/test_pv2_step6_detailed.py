"""Detailed step6 debugging: find exactly which part of bwd_intra_v2 introduces NaN."""
import os, sys, math, importlib.util
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_ALLOW_FUSED_INTER_SOLVE_TRAINING"] = "1"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_CHUNK_STATE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention
from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum
from megatron.ext.fla_kda.ops.triton_chunk.state_fwd_cache_optimized import chunk_kda_state_fwd_cache_optimized
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv
from megatron.ext.fla_kda.ops.triton_chunk.bwd_fla_style_pipeline_v2 import _recompute_w, _recompute_u
from megatron.ext.fla_kda.ops.triton_chunk.optimized import _get_chunk_masks
from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_BASE = os.path.join(os.path.dirname(__file__), "..", "megatron", "ext", "fla_kda", "ops", "triton_chunk")
_v3_mod = _load_mod("v3", os.path.join(_BASE, "backward", "wy_dqkg_fused_v3.py"))

hidden_size = 7168; head_dim = 56; num_heads = 128; B = 2; T = 2048; BT = 64
dtype = torch.bfloat16; scale = head_dim ** -0.5; RCP_LN2 = 1.0 / math.log(2.0); NT = T // BT
BC = 16; NC = BT // BC

torch.manual_seed(42)
layer = KimiDeltaAttention(hidden_size=hidden_size, head_dim=head_dim, num_heads=num_heads,
    num_v_heads=num_heads, mode='chunk', use_short_conv=True, norm_eps=1e-5, layer_idx=0).to("npu").to(dtype)

torch.manual_seed(123)
hs = torch.randn(B, T, hidden_size, device="npu", dtype=dtype) * 0.01

with torch.no_grad():
    q = F.silu(layer.q_proj(hs)); k = F.silu(layer.k_proj(hs)); v = F.silu(layer.v_proj(hs))
    g_raw = layer.f_proj_up(layer.f_proj_down(hs)); beta_raw = layer.b_proj(hs).sigmoid()
    q = rearrange(q, 'b t (h d) -> b t h d', d=head_dim); k = rearrange(k, 'b t (h d) -> b t h d', d=head_dim)
    v = rearrange(v, 'b t (h d) -> b t h d', d=head_dim); g_raw = rearrange(g_raw, 'b t (h d) -> b t h d', d=head_dim)
    A = layer.A_log.exp().to(g_raw.dtype); dt_bias = rearrange(layer.dt_bias.to(g_raw.dtype), '(h d) -> h d', d=head_dim)
    g_raw = g_raw + dt_bias; g = -A.view(1, 1, -1, 1) * F.softplus(g_raw)
    q = F.normalize(q, p=2, dim=-1); k = F.normalize(k, p=2, dim=-1)

g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
g_cumsum_log2 = g_cumsum * RCP_LN2

# Compute forward intermediates (same as previous script)
_, _, eye_p, _, tril_mask_diag_p = _get_chunk_masks(BT, q.device)
q5f = q.reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
k5f = k.reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
g5f = g.reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
b5f = beta_raw.reshape(B, NT, BT, num_heads).permute(0, 3, 1, 2).float()
gcs5 = g5f.cumsum(dim=-2); max_exp = 50.0
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c); gexpn5 = torch.exp(-gcs5_c)
kg_neg5 = k5f * gexpn5; qg5 = q5f * float(scale) * gexp5
Aqk5 = torch.matmul(qg5, kg_neg5.transpose(-1, -2)) * tril_mask_diag_p
g_cumsum_flat = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, head_dim)
Aqk_diag = torch.zeros((B, T, num_heads, BT), device=q.device, dtype=q.dtype)
Akkd = torch.zeros((B, T, num_heads, BC), device=q.device, dtype=torch.float32)
chunk_kda_fwd_intra_token_parallel(q=q, k=k, gk=g_cumsum_flat, beta=beta_raw, Aqk=Aqk_diag, Akk=Akkd, scale=scale, chunk_size=BT, sub_chunk_size=BC)
Akk_out = torch.zeros((B, T, num_heads, BT), device=q.device, dtype=torch.float32)
chunk_kda_fwd_inter_solve_fused_npu(q=q, k=k, g=g_cumsum_flat, beta=beta_raw, Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale, chunk_size=BT, sub_chunk_size=BC)
Akk_inv = Akk_out.view(B, NT, BT, num_heads, BT).permute(0, 3, 1, 2, 4).contiguous().float()
w = _recompute_w(k, beta_raw, Akk_inv, g_cumsum_log2, BT, max_exp)
u = _recompute_u(v, beta_raw, Akk_inv, BT)
cache = chunk_kda_state_fwd_cache_optimized(q=q, k=k, g=g_cumsum_log2, w=w, u=u, scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp, use_exp2=True)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v")
h_states = cache["S_all"].permute(0, 2, 1, 3, 4)
do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300
dv_intra, dAqk_5d = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale, BT)
dAqk_5d_scaled = dAqk_5d * scale
dAqk = dAqk_5d_scaled.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, BT)
dh, dh0, dv_total = chunk_kda_state_bwd_dhu(q=q, k=k, w=w, gk=g_cumsum_log2, do=do, dv=dv_intra, h0=None, dht=None, scale=scale, chunk_size=BT, max_exp_arg=max_exp, use_exp2=True)
A_flat = Akk_inv.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, BT)
dq5, dk5, dv2_5, db5, dg5, dAkk5 = _v3_mod.chunk_kda_bwd_wy_dqkg_fused_v3(q=q, k=k, v=v, v_new=v_new_bt, g=g_cumsum_log2, beta=beta_raw, A=A_flat, h=h_states, do=do, dh=dh, dv=dv_total, scale=scale, chunk_size=BT)

print("Step 5 all clean. Now running step 6 with instrumentation...\n")

# ---- Instrumented bwd_intra_v2 ----
def _exp2(x):
    return torch.pow(2.0, x)

K = head_dim
q_f, k_f, g_f = q.float(), k.float(), g_cumsum_log2.float()
beta_f = beta_raw.float()
dAqk_f, dAkk_f = dAqk.float(), dAkk5.float()
dq_in, dk_in = dq5.float(), dk5.float()
db_in, dg_in = db5.float(), dg5.float()

q_ch = q_f.view(B, NT, BT, num_heads, K)
k_ch = k_f.view(B, NT, BT, num_heads, K)
g_ch = g_f.view(B, NT, BT, num_heads, K)
beta_ch = beta_f.view(B, NT, BT, num_heads)
dAqk_ch = dAqk_f.view(B, NT, BT, num_heads, BT)
dAkk_ch = dAkk_f.view(B, NT, BT, num_heads, BT)

N = B * NT * num_heads
tril_mask = torch.tril(torch.ones(BC, BC, device=q.device, dtype=torch.float32))
triu_mask = torch.triu(torch.ones(BC, BC, device=q.device, dtype=torch.float32))

# Focus on head 1 (NaN head) — check each sub-chunk iteration
target_head = 1
print(f"=== Detailed trace for head {target_head} ===")
gc_h = g_cumsum_log2[:, :, target_head, :]
print(f"  g_cumsum_log2 range: [{gc_h.min():.2f}, {gc_h.max():.2f}]")

# Check per-chunk g range
gc_ch = gc_h.reshape(B, NT, BT, K)
for c in range(min(3, NT)):
    print(f"  chunk {c}: g range=[{gc_ch[:, c].min():.2f}, {gc_ch[:, c].max():.2f}]")

# Run the loop for all heads but check head 1 at each step
dq2_ch = torch.zeros(B, NT, BT, num_heads, K, device=q.device, dtype=torch.float32)
dk2_ch = torch.zeros(B, NT, BT, num_heads, K, device=q.device, dtype=torch.float32)
db2_ch = torch.zeros(B, NT, BT, num_heads, device=q.device, dtype=torch.float32)
dg2_ch = torch.zeros(B, NT, BT, num_heads, K, device=q.device, dtype=torch.float32)

for i_i in range(NC):
    s, e = i_i * BC, i_i * BC + BC
    g_blk = g_ch[:, :, s:e]
    q_blk = q_ch[:, :, s:e]
    k_blk = k_ch[:, :, s:e]
    beta_blk = beta_ch[:, :, s:e]

    b_dq2 = torch.zeros(B, NT, BC, num_heads, K, device=q.device, dtype=torch.float32)
    b_dk2 = torch.zeros(B, NT, BC, num_heads, K, device=q.device, dtype=torch.float32)

    # Part A inter
    if i_i > 0:
        g_n = g_ch[:, :, s:s+1]
        for i_j in range(i_i):
            js, je = i_j * BC, i_j * BC + BC
            k_j = k_ch[:, :, js:je]
            g_j = g_ch[:, :, js:je]
            g_diff = g_n - g_j  # Should be negative (bounded)
            
            # Check g_diff for head 1
            gd_h = g_diff[:, :, :, target_head, :]
            if gd_h.max() > 0:
                print(f"  WARNING: i_i={i_i}, i_j={i_j}: g_n - g_j has POSITIVE values! max={gd_h.max():.2f}")
            
            kg_j = k_j * _exp2(g_diff)
            
            # Check kg_j for head 1
            kg_h = kg_j[:, :, :, target_head, :]
            if torch.isinf(kg_h).any() or torch.isnan(kg_h).any():
                print(f"  Part A inter i_i={i_i}, i_j={i_j}: kg_j head {target_head} has inf/nan!")
            
            dAqk_blk = dAqk_ch[:, :, s:e, :, js:je]
            dAkk_blk = dAkk_ch[:, :, s:e, :, js:je]
            dAqk_flat = dAqk_blk.permute(0, 1, 3, 2, 4).reshape(N, BC, BC)
            dAkk_flat = dAkk_blk.permute(0, 1, 3, 2, 4).reshape(N, BC, BC)
            kg_flat = kg_j.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
            b_dq2 += torch.bmm(dAqk_flat, kg_flat).reshape(B, NT, num_heads, BC, K).permute(0, 1, 3, 2, 4)
            b_dk2 += torch.bmm(dAkk_flat, kg_flat).reshape(B, NT, num_heads, BC, K).permute(0, 1, 3, 2, 4)
        
        gating = _exp2(g_blk - g_n)
        gating_h = gating[:, :, :, target_head, :]
        if torch.isinf(gating_h).any() or torch.isnan(gating_h).any():
            print(f"  Part A gating i_i={i_i}: head {target_head} has inf/nan! g_blk-g_n range=[{(g_blk-g_n)[:,:,:,target_head,:].min():.2f}, {(g_blk-g_n)[:,:,:,target_head,:].max():.2f}]")
        
        b_dq2 = b_dq2 * gating
        b_dk2 = b_dk2 * gating
        
        # Check after Part A inter
        dq2_h = b_dq2[:, :, :, target_head, :]
        if torch.isinf(dq2_h).any() or torch.isnan(dq2_h).any():
            print(f"  Part A inter i_i={i_i}: b_dq2 head {target_head} has inf/nan after gating!")

    # Part A2 diagonal (already fixed with relative g)
    dAqk_diag = dAqk_ch[:, :, s:e, :, s:e]
    dAkk_diag = dAkk_ch[:, :, s:e, :, s:e]
    g_ref = g_blk[:, :, :1]
    g_from_ref = g_blk - g_ref
    k_negexp = k_blk * _exp2(-g_from_ref)
    dAqk_diag_h = dAqk_diag.permute(0, 1, 3, 2, 4).reshape(N, BC, BC)
    dAkk_diag_h = dAkk_diag.permute(0, 1, 3, 2, 4).reshape(N, BC, BC)
    k_negexp_h = k_negexp.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
    dAqk_tril = dAqk_diag_h * tril_mask.unsqueeze(0)
    dAkk_tril = dAkk_diag_h * tril_mask.unsqueeze(0)
    dq2_diag = torch.bmm(dAqk_tril, k_negexp_h)
    dk2_diag = torch.bmm(dAkk_tril, k_negexp_h)
    exp_g_from_ref = _exp2(g_from_ref)
    exp_g_from_ref_h = exp_g_from_ref.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
    dq2_diag = dq2_diag * exp_g_from_ref_h
    dk2_diag = dk2_diag * exp_g_from_ref_h
    b_dq2 += dq2_diag.reshape(B, NT, num_heads, BC, K).permute(0, 1, 3, 2, 4)
    b_dk2 += dk2_diag.reshape(B, NT, num_heads, BC, K).permute(0, 1, 3, 2, 4)

    # Check after Part A2
    dq2_h = b_dq2[:, :, :, target_head, :]
    if torch.isinf(dq2_h).any() or torch.isnan(dq2_h).any():
        print(f"  After Part A2 i_i={i_i}: b_dq2 head {target_head} has inf/nan!")

    b_db = (b_dk2 * k_blk).sum(-1)
    b_dk2_beta = b_dk2 * beta_blk.unsqueeze(-1)
    b_dg2 = q_blk * b_dq2
    dq2_ch[:, :, s:e] = b_dq2 + dq_in.view(B, NT, BT, num_heads, K)[:, :, s:e]
    db2_ch[:, :, s:e] = b_db

    # Part B inter
    b_dkt = torch.zeros(B, NT, BC, num_heads, K, device=q.device, dtype=torch.float32)
    if i_i < NC - 1:
        g_n_end = g_ch[:, :, min(e, BT)-1:min(e, BT)]
        for i_j in range(i_i + 1, NC):
            js2, je2 = i_j * BC, i_j * BC + BC
            q_j = q_ch[:, :, js2:je2]
            k_j = k_ch[:, :, js2:je2]
            g_j = g_ch[:, :, js2:je2]
            beta_j = beta_ch[:, :, js2:je2]
            
            g_diff_b = g_j - g_n_end  # Should be negative
            gd_h = g_diff_b[:, :, :, target_head, :]
            if gd_h.max() > 0:
                print(f"  WARNING Part B: i_i={i_i}, i_j={i_j}: g_j - g_n_end has POSITIVE! max={gd_h.max():.2f}")
            
            gkn = _exp2(g_diff_b)
            gkn_h = gkn[:, :, :, target_head, :]
            if torch.isinf(gkn_h).any() or torch.isnan(gkn_h).any():
                print(f"  Part B inter i_i={i_i}, i_j={i_j}: gkn head {target_head} has inf/nan!")
            
            qg = q_j * gkn
            kbg = k_j * beta_j.unsqueeze(-1) * gkn
            dAqk_blk = dAqk_ch[:, :, js2:je2, :, s:e]
            dAkk_blk = dAkk_ch[:, :, js2:je2, :, s:e]
            dAqk_flat = dAqk_blk.permute(0, 1, 3, 2, 4).reshape(N, BC, BC)
            dAkk_flat = dAkk_blk.permute(0, 1, 3, 2, 4).reshape(N, BC, BC)
            qg_flat = qg.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
            kbg_flat = kbg.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
            dkt_add = torch.bmm(dAqk_flat.transpose(1, 2), qg_flat) + torch.bmm(dAkk_flat.transpose(1, 2), kbg_flat)
            b_dkt += dkt_add.reshape(B, NT, num_heads, BC, K).permute(0, 1, 3, 2, 4)
        
        # Check b_dkt before final gating
        dkt_h = b_dkt[:, :, :, target_head, :]
        if torch.isinf(dkt_h).any() or torch.isnan(dkt_h).any():
            print(f"  Part B inter i_i={i_i}: b_dkt head {target_head} has inf/nan BEFORE gating!")
        
        g_diff_final = g_n_end - g_blk  # Should be negative (g_n_end is more negative)
        gdf_h = g_diff_final[:, :, :, target_head, :]
        if gdf_h.max() > 0:
            print(f"  Part B final gating i_i={i_i}: g_n_end - g_blk has POSITIVE! max={gdf_h.max():.2f}")
        
        b_dkt = b_dkt * _exp2(g_n_end - g_blk)
        
        dkt_h = b_dkt[:, :, :, target_head, :]
        if torch.isinf(dkt_h).any() or torch.isnan(dkt_h).any():
            print(f"  Part B inter i_i={i_i}: b_dkt head {target_head} has inf/nan AFTER gating!")

    # Part B2 diagonal (already fixed with relative g)
    kb_blk = k_blk * beta_blk.unsqueeze(-1)
    q_expg_rel = q_blk * _exp2(g_from_ref)
    kb_expg_rel = kb_blk * _exp2(g_from_ref)
    q_expg_h = q_expg_rel.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
    kb_expg_h = kb_expg_rel.permute(0, 1, 3, 2, 4).reshape(N, BC, K)
    dAqk_diagT = dAqk_diag_h.transpose(1, 2)
    dAkk_diagT = dAkk_diag_h.transpose(1, 2)
    dAqk_triu = dAqk_diagT * triu_mask.unsqueeze(0)
    dAkk_triu = dAkk_diagT * triu_mask.unsqueeze(0)
    dkt_diag = torch.bmm(dAqk_triu, q_expg_h) + torch.bmm(dAkk_triu, kb_expg_h)
    exp_neg_g_from_ref_h = _exp2(-g_from_ref).permute(0, 1, 3, 2, 4).reshape(N, BC, K)
    dkt_diag = dkt_diag * exp_neg_g_from_ref_h
    b_dkt += dkt_diag.reshape(B, NT, num_heads, BC, K).permute(0, 1, 3, 2, 4)

    # Check after Part B2
    dkt_h = b_dkt[:, :, :, target_head, :]
    if torch.isinf(dkt_h).any() or torch.isnan(dkt_h).any():
        print(f"  After Part B2 i_i={i_i}: b_dkt head {target_head} has inf/nan!")

    dk_in_blk = dk_in.view(B, NT, BT, num_heads, K)[:, :, s:e]
    dk2_ch[:, :, s:e] = dk_in_blk + b_dk2_beta + b_dkt
    dg_in_blk = dg_in.view(B, NT, BT, num_heads, K)[:, :, s:e]
    dg2_ch[:, :, s:e] = b_dg2 + (b_dk2_beta - b_dkt) * k_blk + dg_in_blk

    # Summary for this sub-chunk
    dq_h_final = dq2_ch[:, :, s:e, target_head, :]
    dk_h_final = dk2_ch[:, :, s:e, target_head, :]
    has_nan_dq = torch.isnan(dq_h_final).any().item()
    has_nan_dk = torch.isnan(dk_h_final).any().item()
    if has_nan_dq or has_nan_dk:
        print(f"  sub-chunk i_i={i_i}: dq2 nan={has_nan_dq}, dk2 nan={has_nan_dk}")

print(f"\n=== Final check ===")
dq_out = dq2_ch.view(B, T, num_heads, K)
dk_out = dk2_ch.view(B, T, num_heads, K)
for hh in [0, 1, 3, 5]:
    dq_h = dq_out[:, :, hh, :]
    print(f"  head {hh}: dq nan={torch.isnan(dq_h).any()}, inf={torch.isinf(dq_h).any()}")

print("\nDone.")
