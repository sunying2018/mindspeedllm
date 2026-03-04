"""Hunt for NaN/inf source in pipeline_v2 backward — check Step 5 intermediates per head."""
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

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_BASE = os.path.join(os.path.dirname(__file__), "..", "megatron", "ext", "fla_kda", "ops", "triton_chunk")
_v3_mod = _load_mod("v3", os.path.join(_BASE, "backward", "wy_dqkg_fused_v3.py"))
_intra_mod = _load_mod("intra", os.path.join(_BASE, "backward", "bwd_intra_v2.py"))

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention

hidden_size = 7168
head_dim = 56
num_heads = 128
B, T = 2, 2048
BT = 64
dtype = torch.bfloat16
scale = head_dim ** -0.5
RCP_LN2 = 1.0 / math.log(2.0)
NT = T // BT

torch.manual_seed(42)
layer = KimiDeltaAttention(
    hidden_size=hidden_size, head_dim=head_dim,
    num_heads=num_heads, num_v_heads=num_heads,
    mode='chunk', use_short_conv=True, norm_eps=1e-5, layer_idx=0,
).to("npu").to(dtype)

torch.manual_seed(123)
hs = torch.randn(B, T, hidden_size, device="npu", dtype=dtype) * 0.01

with torch.no_grad():
    q = F.silu(layer.q_proj(hs))
    k = F.silu(layer.k_proj(hs))
    v = F.silu(layer.v_proj(hs))
    g_raw = layer.f_proj_up(layer.f_proj_down(hs))
    beta_raw = layer.b_proj(hs).sigmoid()
    q = rearrange(q, 'b t (h d) -> b t h d', d=head_dim)
    k = rearrange(k, 'b t (h d) -> b t h d', d=head_dim)
    v = rearrange(v, 'b t (h d) -> b t h d', d=head_dim)
    g_raw = rearrange(g_raw, 'b t (h d) -> b t h d', d=head_dim)
    A = layer.A_log.exp().to(g_raw.dtype)
    dt_bias = rearrange(layer.dt_bias.to(g_raw.dtype), '(h d) -> h d', d=head_dim)
    g_raw = g_raw + dt_bias
    g = -A.view(1, 1, -1, 1) * F.softplus(g_raw)
    q = F.normalize(q, p=2, dim=-1)
    k = F.normalize(k, p=2, dim=-1)

from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum
from megatron.ext.fla_kda.ops.triton_chunk.state_fwd_cache_optimized import chunk_kda_state_fwd_cache_optimized
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv
from megatron.ext.fla_kda.ops.triton_chunk.bwd_fla_style_pipeline_v2 import _recompute_w, _recompute_u
from megatron.ext.fla_kda.ops.triton_chunk.optimized import _get_chunk_masks
from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
g_cumsum_log2 = g_cumsum * RCP_LN2

# Compute Aqk5 and Akk_inv
_, _, eye_p, _, tril_mask_diag_p = _get_chunk_masks(BT, q.device)
q5f = q.reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
k5f = k.reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
g5f = g.reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).float()
b5f = beta_raw.reshape(B, NT, BT, num_heads).permute(0, 3, 1, 2).float()

gcs5 = g5f.cumsum(dim=-2)
max_exp = 50.0
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c)
gexpn5 = torch.exp(-gcs5_c)
kg_neg5 = k5f * gexpn5
qg5 = q5f * float(scale) * gexp5
Aqk5 = torch.matmul(qg5, kg_neg5.transpose(-1, -2)) * tril_mask_diag_p

g_cumsum_flat = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, head_dim)
BC = 16
Aqk_diag = torch.zeros((B, T, num_heads, BT), device=q.device, dtype=q.dtype)
Akkd = torch.zeros((B, T, num_heads, BC), device=q.device, dtype=torch.float32)
chunk_kda_fwd_intra_token_parallel(
    q=q, k=k, gk=g_cumsum_flat, beta=beta_raw,
    Aqk=Aqk_diag, Akk=Akkd, scale=scale, chunk_size=BT, sub_chunk_size=BC,
)
Akk_out = torch.zeros((B, T, num_heads, BT), device=q.device, dtype=torch.float32)
chunk_kda_fwd_inter_solve_fused_npu(
    q=q, k=k, g=g_cumsum_flat, beta=beta_raw,
    Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
    chunk_size=BT, sub_chunk_size=BC,
)
Akk_inv = Akk_out.view(B, NT, BT, num_heads, BT).permute(0, 3, 1, 2, 4).contiguous().float()

w = _recompute_w(k, beta_raw, Akk_inv, g_cumsum_log2, BT, max_exp)
u = _recompute_u(v, beta_raw, Akk_inv, BT)

cache = chunk_kda_state_fwd_cache_optimized(
    q=q, k=k, g=g_cumsum_log2, w=w, u=u,
    scale=scale, initial_state=None,
    chunk_size=BT, max_exp_arg=max_exp, use_exp2=True,
)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v")
h_states = cache["S_all"].permute(0, 2, 1, 3, 4)

do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300

dv_intra, dAqk_5d = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale, BT)
dAqk_5d_scaled = dAqk_5d * scale
dAqk = dAqk_5d_scaled.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, BT)

dh, dh0, dv_total = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g_cumsum_log2,
    do=do, dv=dv_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT, max_exp_arg=max_exp, use_exp2=True,
)

print("=== Steps 1-4 all OK (no NaN/inf) ===")
print(f"  h: abs_max={h_states.float().abs().max():.4e}")
print(f"  dh: abs_max={dh.float().abs().max():.4e}")
print(f"  dv_total: abs_max={dv_total.float().abs().max():.4e}")
print(f"  dAqk: abs_max={dAqk.float().abs().max():.4e}")

# Step 5
A_flat = Akk_inv.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, BT)
dq5, dk5, dv2_5, db5, dg5, dAkk5 = _v3_mod.chunk_kda_bwd_wy_dqkg_fused_v3(
    q=q, k=k, v=v, v_new=v_new_bt, g=g_cumsum_log2, beta=beta_raw,
    A=A_flat, h=h_states, do=do, dh=dh, dv=dv_total,
    scale=scale, chunk_size=BT,
)

print(f"\n=== Step 5 outputs ===")
for name, val in [("dq", dq5), ("dk", dk5), ("dv2", dv2_5), ("db", db5), ("dg", dg5), ("dAkk", dAkk5)]:
    has_nan = torch.isnan(val).any().item()
    has_inf = torch.isinf(val).any().item()
    if has_nan or has_inf:
        fin = val[torch.isfinite(val)]
        abs_max = fin.abs().max().item() if fin.numel() > 0 else float('nan')
        nan_frac = torch.isnan(val).float().mean().item()
        print(f"  {name}: nan={has_nan}, inf={has_inf}, abs_max={abs_max:.4e}, nan_frac={nan_frac:.4f}")
    else:
        print(f"  {name}: OK, abs_max={val.float().abs().max():.4e}")

# Per-head step5 dq and dAkk
print("\n  Step5 dq per head (first 15):")
for hh in range(min(15, num_heads)):
    dq_h = dq5[:, :, hh, :]
    has_nan = torch.isnan(dq_h).any().item()
    has_inf = torch.isinf(dq_h).any().item()
    if has_nan or has_inf:
        fin = dq_h[torch.isfinite(dq_h)]
        abs_max = fin.abs().max().item() if fin.numel() > 0 else float('nan')
        print(f"    head {hh}: nan={has_nan}, inf={has_inf}, abs_max={abs_max:.4e}")
    else:
        print(f"    head {hh}: OK, abs_max={dq_h.float().abs().max():.4e}")

print("\n  Step5 dAkk per head (first 15):")
for hh in range(min(15, num_heads)):
    dAkk_h = dAkk5[:, :, hh, :]
    has_nan = torch.isnan(dAkk_h).any().item()
    has_inf = torch.isinf(dAkk_h).any().item()
    if has_nan or has_inf:
        fin = dAkk_h[torch.isfinite(dAkk_h)]
        abs_max = fin.abs().max().item() if fin.numel() > 0 else float('nan')
        print(f"    head {hh}: nan={has_nan}, inf={has_inf}, abs_max={abs_max:.4e}")
    else:
        print(f"    head {hh}: OK, abs_max={dAkk_h.float().abs().max():.4e}")

# Step 6
dq6, dk6, db6, dg6 = _intra_mod.chunk_kda_bwd_intra_v2(
    q=q, k=k, g=g_cumsum_log2, beta=beta_raw,
    dAqk=dAqk, dAkk=dAkk5,
    dq=dq5, dk=dk5, db=db5, dg=dg5,
    chunk_size=BT, sub_chunk_size=16,
)

print(f"\n=== Step 6 outputs ===")
for name, val in [("dq", dq6), ("dk", dk6), ("db", db6), ("dg", dg6)]:
    has_nan = torch.isnan(val).any().item()
    has_inf = torch.isinf(val).any().item()
    if has_nan or has_inf:
        fin = val[torch.isfinite(val)]
        abs_max = fin.abs().max().item() if fin.numel() > 0 else float('nan')
        nan_frac = torch.isnan(val).float().mean().item()
        print(f"  {name}: nan={has_nan}, inf={has_inf}, abs_max={abs_max:.4e}, nan_frac={nan_frac:.4f}")
    else:
        print(f"  {name}: OK, abs_max={val.float().abs().max():.4e}")

print("\n  Step6 dq per head (first 15):")
for hh in range(min(15, num_heads)):
    dq_h = dq6[:, :, hh, :]
    has_nan = torch.isnan(dq_h).any().item()
    has_inf = torch.isinf(dq_h).any().item()
    if has_nan or has_inf:
        fin = dq_h[torch.isfinite(dq_h)]
        abs_max = fin.abs().max().item() if fin.numel() > 0 else float('nan')
        print(f"    head {hh}: nan={has_nan}, inf={has_inf}, abs_max={abs_max:.4e}")
    else:
        print(f"    head {hh}: OK, abs_max={dq_h.float().abs().max():.4e}")

# Check which heads have NaN in step6 but not step5
print("\n=== Heads that get NaN in step6 but not step5 ===")
nan_in_6_not_5 = []
for hh in range(num_heads):
    s5_nan = torch.isnan(dq5[:, :, hh, :]).any().item()
    s6_nan = torch.isnan(dq6[:, :, hh, :]).any().item()
    if s6_nan and not s5_nan:
        nan_in_6_not_5.append(hh)
    elif s6_nan and s5_nan:
        pass  # NaN already in step5
print(f"  Heads with NaN introduced by step6: {nan_in_6_not_5[:20]}")

nan_in_5 = []
for hh in range(num_heads):
    if torch.isnan(dq5[:, :, hh, :]).any().item():
        nan_in_5.append(hh)
print(f"  Heads with NaN already in step5: {nan_in_5[:20]}")

# For a head that gets NaN in step6 but not step5, check g range
if nan_in_6_not_5:
    hh = nan_in_6_not_5[0]
    gc_h = g_cumsum_log2[:, :, hh, :]
    print(f"\n  Example head {hh}: g_cumsum_log2 range=[{gc_h.min():.2f}, {gc_h.max():.2f}]")

print("\nDone.")
