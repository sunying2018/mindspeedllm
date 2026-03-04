"""Check if clamping g_cumsum_log2 in backward improves accuracy."""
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention

hidden_size = 7168; head_dim = 56; num_heads = 128; B = 2; T = 2048; BT = 64
dtype = torch.bfloat16; scale = head_dim ** -0.5; RCP_LN2 = 1.0 / math.log(2.0)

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

# Check: what does the forward actually use?
from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum
g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
g_cumsum_log2 = g_cumsum * RCP_LN2

# The forward uses natural-log base with clamp ±50
max_exp = 50.0
NT = T // BT
g5f = g.float().reshape(B, NT, BT, num_heads, head_dim).permute(0, 3, 1, 2, 4)
gcs5 = g5f.cumsum(dim=-2)
gcs5_clamped = torch.clamp(gcs5, min=-max_exp, max=max_exp)

# Check how much clamping affects the values
frac_clamped = ((gcs5.abs() > max_exp).float().mean().item())
print(f"Fraction of g_cumsum values clamped: {frac_clamped:.4f}")
print(f"g_cumsum range: [{gcs5.min():.2f}, {gcs5.max():.2f}]")
print(f"g_cumsum_clamped range: [{gcs5_clamped.min():.2f}, {gcs5_clamped.max():.2f}]")

# The forward uses exp(clamped_g), which means for g < -50, exp(g) = exp(-50) ≈ 0
# The autograd backward differentiates through this clamp, giving dg = 0 for clamped values
# But pipeline_v2 backward uses unclamped g_cumsum_log2

# Check: for the forward Aqk computation, how many values are effectively zero?
gexp = torch.exp(gcs5_clamped)
gexpn = torch.exp(-gcs5_clamped)
print(f"\nexp(g_clamped): min={gexp.min():.4e}, max={gexp.max():.4e}")
print(f"exp(-g_clamped): min={gexpn.min():.4e}, max={gexpn.max():.4e}")
print(f"Fraction of exp(g) < 1e-20: {(gexp < 1e-20).float().mean():.4f}")

# The key insight: for heads with g_cumsum << -50, the forward Aqk is effectively 0
# because exp(clamp(g, -50, 50)) = exp(-50) ≈ 1.93e-22
# The autograd backward correctly gives dq ≈ 0 for these heads
# But pipeline_v2 backward computes non-zero dq because it uses unclamped g

# Let's check: does the autograd backward give near-zero dq for extreme-g heads?
from importlib import reload
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod

do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300

os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
reload(opt_mod)
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_fn

q_t = q.clone().requires_grad_(True)
k_t = k.clone().requires_grad_(True)
v_t = v.clone().requires_grad_(True)
g_t = g.clone().requires_grad_(True)
b_t = beta_raw.clone().requires_grad_(True)
o, _ = kda_fn(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
o.backward(do)

print("\n=== Autograd dq per head (first 15) ===")
for hh in range(min(15, num_heads)):
    dq_h = q_t.grad[:, :, hh, :]
    gc_h = g_cumsum[:, :, hh, :]
    print(f"  head {hh}: dq_max={dq_h.float().abs().max():.4e}, g_cs range=[{gc_h.min():.1f}, {gc_h.max():.1f}]")

print("\nDone.")
