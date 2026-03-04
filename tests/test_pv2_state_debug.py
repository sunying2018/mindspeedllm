"""Debug: check if state h has inf/NaN in pipeline_v2 backward."""
import os, sys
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
os.environ["FLA_KDA_PIPELINE_V2_DEBUG"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F, math
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention
from megatron.ext.fla_kda.ops.triton_chunk.bwd_fla_style_pipeline_v2 import (
    chunk_kda_bwd_fla_pipeline_v2, _recompute_w, _recompute_u
)
from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum
from megatron.ext.fla_kda.ops.triton_chunk.state_fwd_cache_optimized import chunk_kda_state_fwd_cache_optimized

hidden_size = 7168
head_dim = 56
num_heads = 128
B, T = 2, 2048
BT = 64
dtype = torch.bfloat16
scale = head_dim ** -0.5
RCP_LN2 = 1.0 / math.log(2.0)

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

# Compute Aqk and Akk_inv (same as pipeline_v2 branch)
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized, _chunk_kda_fwd_python_loop
o_fwd, _ = _chunk_kda_fwd_python_loop(q, k, v, g, beta_raw, scale=scale, chunk_size=BT)

# Now manually run the backward pipeline steps
NT = T // BT
g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
g_cumsum_log2 = g_cumsum * RCP_LN2

print(f"g_cumsum_log2: range=[{g_cumsum_log2.min():.2f}, {g_cumsum_log2.max():.2f}]")

# Get Akk_inv from the pipeline_v2 branch
from megatron.ext.fla_kda.ops.triton_chunk.optimized import _get_chunk_masks
from megatron.ext.fla_kda.ops.triton_chunk.chunk_parallel_akk import chunk_kda_compute_akk_aqk_fused
from megatron.ext.fla_kda.ops.triton_chunk.intra import chunk_kda_solve_invm

g_cumsum_flat = g_cumsum.reshape(B, T, num_heads, head_dim)
Akk_raw, Aqk5 = chunk_kda_compute_akk_aqk_fused(q=q, k=k, g=g_cumsum_flat, beta=beta_raw, scale=scale, chunk_size=BT)
Akk_inv = chunk_kda_solve_invm(Akk_raw, beta_raw, T).float()

# Step 1: Recompute w, u
w = _recompute_w(k, beta_raw, Akk_inv, g_cumsum_log2, BT, 50.0)
u = _recompute_u(v, beta_raw, Akk_inv, BT)
print(f"w: nan={torch.isnan(w).any()}, inf={torch.isinf(w).any()}, abs_max={w.float().abs().max():.4e}")
print(f"u: nan={torch.isnan(u).any()}, inf={torch.isinf(u).any()}, abs_max={u.float().abs().max():.4e}")

# Step 2: Forward state recurrence
cache = chunk_kda_state_fwd_cache_optimized(
    q=q, k=k, g=g_cumsum_log2, w=w, u=u,
    scale=scale, initial_state=None,
    chunk_size=BT, max_exp_arg=50.0,
    use_exp2=True,
)
h = cache["S_all"].permute(0, 2, 1, 3, 4)  # [B, NT, H, K, V]
print(f"\nh (state): shape={h.shape}")
print(f"  nan={torch.isnan(h).any()}, inf={torch.isinf(h).any()}")
print(f"  abs_max={h.float().abs().max():.4e}")

# Check per-chunk state
for c in range(min(5, NT)):
    h_c = h[:, c]
    has_nan = torch.isnan(h_c).any().item()
    has_inf = torch.isinf(h_c).any().item()
    abs_max = h_c.float().abs().max().item() if not has_nan and not has_inf else float('nan')
    print(f"  chunk {c}: nan={has_nan}, inf={has_inf}, abs_max={abs_max:.4e}")

# Check exp2(g_c) values
g_c_log2 = g_cumsum_log2.float().view(B, NT, BT, num_heads, head_dim)
exp2_g = torch.pow(2.0, g_c_log2)
print(f"\nexp2(g_cumsum_log2):")
print(f"  nan={torch.isnan(exp2_g).any()}, inf={torch.isinf(exp2_g).any()}")
print(f"  min={exp2_g.min():.4e}, max={exp2_g.max():.4e}")
print(f"  zero_frac={(exp2_g == 0).float().mean():.4f}")

# Check h * exp2(g) product (this is what dq computation does)
# dq = do @ h^T * exp2(g) * scale
# If h has large values and exp2(g) has zeros, the product might be 0*inf=NaN
do_fake = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300
do_c = do_fake.float().view(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4).reshape(B*num_heads*NT, BT, head_dim)
h_c_flat = h.float().permute(0, 2, 1, 3, 4).reshape(B*num_heads*NT, head_dim, head_dim)

# do @ h^T
doh = torch.bmm(do_c, h_c_flat.transpose(1, 2))
print(f"\ndo @ h^T:")
print(f"  nan={torch.isnan(doh).any()}, inf={torch.isinf(doh).any()}")
print(f"  abs_max={doh[torch.isfinite(doh)].abs().max():.4e}" if torch.isfinite(doh).any() else "  all bad")

# do @ h^T * exp2(g)
g_c_flat = g_c_log2.permute(0, 3, 1, 2, 4).reshape(B*num_heads*NT, BT, head_dim)
exp2_g_flat = torch.pow(2.0, g_c_flat)
dq_inter = doh * exp2_g_flat * scale
print(f"\ndo @ h^T * exp2(g) * scale:")
print(f"  nan={torch.isnan(dq_inter).any()}, inf={torch.isinf(dq_inter).any()}")
nan_frac = torch.isnan(dq_inter).float().mean().item()
print(f"  nan_frac={nan_frac:.4f}")

# Check where NaN comes from: inf * 0 pattern
inf_mask = torch.isinf(doh)
zero_mask = (exp2_g_flat == 0)
inf_times_zero = (inf_mask & zero_mask)
print(f"\n  inf in do@h^T: {inf_mask.sum().item()}")
print(f"  zero in exp2(g): {zero_mask.sum().item()}")
print(f"  inf * 0 pattern: {inf_times_zero.sum().item()}")
