"""Debug: step-by-step execution of wy_dqkg_fused_v3 to find NaN source."""
import os, sys, math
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

hidden_size = 7168
head_dim = 56
num_heads = 128
B, T = 2, 2048
BT = 64
NT = T // BT
dtype = torch.bfloat16
scale = head_dim ** -0.5
RCP_LN2 = 1.0 / math.log(2.0)
K = V = head_dim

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

# Compute Akk_inv
from megatron.ext.fla_kda.ops.triton_chunk.chunk_parallel_akk import chunk_kda_compute_akk_aqk_fused
from megatron.ext.fla_kda.ops.triton_chunk.intra import chunk_kda_solve_invm

g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
g_cumsum_log2 = g_cumsum * RCP_LN2
g_cumsum_flat = g_cumsum.reshape(B, T, num_heads, head_dim)
Akk_raw, Aqk5 = chunk_kda_compute_akk_aqk_fused(q=q, k=k, g=g_cumsum_flat, beta=beta_raw, scale=scale, chunk_size=BT)
Akk_inv = chunk_kda_solve_invm(Akk_raw, beta_raw, T).float()

# Steps 1-2
w = _recompute_w(k, beta_raw, Akk_inv, g_cumsum_log2, BT, 50.0)
u = _recompute_u(v, beta_raw, Akk_inv, BT)
cache = chunk_kda_state_fwd_cache_optimized(
    q=q, k=k, g=g_cumsum_log2, w=w, u=u,
    scale=scale, initial_state=None,
    chunk_size=BT, max_exp_arg=50.0, use_exp2=True,
)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v")
h = cache["S_all"].permute(0, 2, 1, 3, 4)

do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300

# Step 3
dv_intra, dAqk_5d = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale, BT)
dAqk_5d_scaled = dAqk_5d * scale
dAqk = dAqk_5d_scaled.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, BT)

# Step 4
dh, dh0, dv_total = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g_cumsum_log2,
    do=do, dv=dv_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT, max_exp_arg=50.0, use_exp2=True,
)

print(f"dh: nan={torch.isnan(dh).any()}, inf={torch.isinf(dh).any()}, abs_max={dh.float().abs().max():.4e}")
print(f"dv_total: nan={torch.isnan(dv_total).any()}, abs_max={dv_total.float().abs().max():.4e}")

# Step 5: Manual execution of wy_dqkg_fused_v3
print("\n=== Step 5: wy_dqkg_fused_v3 manual ===")

def _exp2(x):
    return torch.pow(2.0, x)

def to_chunks(x, last_dim):
    return x.view(B, NT, BT, num_heads, last_dim).permute(0, 3, 1, 2, 4).reshape(B*num_heads*NT, BT, last_dim)

def to_chunks_3d(x):
    return x.view(B, NT, BT, num_heads).permute(0, 3, 1, 2).reshape(B*num_heads*NT, BT)

def to_chunks_A(x):
    return x.view(B, NT, BT, num_heads, BT).permute(0, 3, 1, 2, 4).reshape(B*num_heads*NT, BT, BT)

A_flat = Akk_inv.permute(0, 2, 3, 1, 4).reshape(B, T, num_heads, BT)

q_c = to_chunks(q.float(), K)
k_c = to_chunks(k.float(), K)
v_c = to_chunks(v.float(), V)
vn_c = to_chunks(v_new_bt.float(), V)
g_c = to_chunks(g_cumsum_log2.float(), K)
beta_c = to_chunks_3d(beta_raw.float())
A_c = to_chunks_A(A_flat.float())
do_c = to_chunks(do.float(), V)
dv_c = to_chunks(dv_total.float(), V)

N = B * num_heads * NT
h_c = h.float().permute(0, 2, 1, 3, 4).reshape(N, K, V)
dh_c = dh.float().permute(0, 2, 1, 3, 4).reshape(N, K, V)

g_last = g_c[:, -1:, :]

def check(name, t):
    has_nan = torch.isnan(t).any().item()
    has_inf = torch.isinf(t).any().item()
    nan_frac = torch.isnan(t).float().mean().item() if has_nan else 0
    abs_max = t[torch.isfinite(t)].abs().max().item() if torch.isfinite(t).any() else float('nan')
    status = "NaN!" if has_nan else ("Inf!" if has_inf else "OK")
    print(f"  {name}: {status}, nan_frac={nan_frac:.4f}, abs_max={abs_max:.4e}")

# dq = do @ h^T * exp2(g) * scale
b_dq = torch.bmm(do_c, h_c.transpose(1, 2)) * _exp2(g_c) * scale
check("b_dq", b_dq)

# dk = v_new @ dh^T * exp2(g_last - g)
exp2_diff = _exp2(g_last - g_c)
check("exp2(g_last-g)", exp2_diff)
b_dk = torch.bmm(vn_c, dh_c.transpose(1, 2)) * exp2_diff
check("b_dk", b_dk)

# dw = dv @ h^T
b_dw = torch.bmm(dv_c, h_c.transpose(1, 2))
check("b_dw", b_dw)

# dgk = sum(h * dh, dim=V) * exp2(g_last)
exp2_glast = _exp2(g_last.squeeze(1))
check("exp2(g_last)", exp2_glast)
b_dgk = (h_c * dh_c).sum(-1) * exp2_glast
check("b_dgk", b_dgk)

# kg = k * exp2(g)
kg_c = k_c * _exp2(g_c)
check("kg_c", kg_c)

# dA = -dw @ kg^T + dv @ v^T
b_dw_neg = -b_dw
b_dA = torch.bmm(b_dw_neg, kg_c.transpose(1, 2)) + torch.bmm(dv_c, v_c.transpose(1, 2))
check("b_dA", b_dA)

# dkgb = A @ (-dw)
b_dkgb = torch.bmm(A_c, b_dw_neg)
check("b_dkgb", b_dkgb)

# dvb = A @ dv
b_dvb = torch.bmm(A_c, dv_c)
check("b_dvb", b_dvb)

# db = sum(dkgb * kg, -1) + sum(dvb * v, -1)
b_db = (b_dkgb * kg_c).sum(-1) + (b_dvb * v_c).sum(-1)
check("b_db", b_db)

# dv2 = dvb * beta
b_dv2 = b_dvb * beta_c.unsqueeze(-1)
check("b_dv2", b_dv2)

# dg
kdk = k_c * b_dk
check("kdk", kdk)
b_dgk2 = b_dgk + kdk.sum(1)
check("b_dgk2", b_dgk2)
last_mask = torch.zeros(N, BT, 1, device=q.device)
last_mask[:, -1, :] = 1.0
b_dg = q_c * b_dq - kdk + last_mask * b_dgk2.unsqueeze(1) + kg_c * b_dkgb * beta_c.unsqueeze(-1)
check("b_dg", b_dg)

# dk total
b_dk_total = b_dk + b_dkgb * (_exp2(g_c) * beta_c.unsqueeze(-1))
check("b_dk_total", b_dk_total)

# dAkk solve chain
m_sl = torch.arange(BT, device=q.device).unsqueeze(1) > torch.arange(BT, device=q.device).unsqueeze(0)
dA_beta = b_dA * beta_c.unsqueeze(1)
dA_beta = torch.where(m_sl, dA_beta, torch.zeros_like(dA_beta))
dA_solve = torch.bmm(dA_beta, A_c)
check("dA_solve_1", dA_solve)
dA_solve = torch.bmm(A_c, dA_solve)
check("dA_solve_2", dA_solve)
dA_solve = torch.where(m_sl, -dA_solve, torch.zeros_like(dA_solve))
check("dAkk", dA_solve)
