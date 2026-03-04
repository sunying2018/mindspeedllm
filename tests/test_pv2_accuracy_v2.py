"""Accurate comparison: run autograd and pipeline_v2 in separate processes."""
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

mode = sys.argv[1] if len(sys.argv) > 1 else "both"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode if mode != "both" else "autograd"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention

hidden_size = 7168; head_dim = 56; num_heads = 128; B = 2; T = 2048; BT = 64
dtype = torch.bfloat16; scale = head_dim ** -0.5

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

do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

def run_mode(bwd_mode):
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = bwd_mode
    # Need fresh import to pick up env var
    import importlib
    import megatron.ext.fla_kda.ops.triton_chunk.optimized as m
    importlib.reload(m)
    
    q_t = q.clone().requires_grad_(True)
    k_t = k.clone().requires_grad_(True)
    v_t = v.clone().requires_grad_(True)
    g_t = g.clone().requires_grad_(True)
    b_t = beta_raw.clone().requires_grad_(True)
    
    o, _ = m.chunk_kda_optimized(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
    o.backward(do)
    return {
        "o": o.detach().float(),
        "dq": q_t.grad.float(), "dk": k_t.grad.float(), "dv": v_t.grad.float(),
        "dg": g_t.grad.float(), "dbeta": b_t.grad.float(),
    }

r_auto = run_mode("autograd")
r_pv2 = run_mode("pipeline_v2")

print("=== Accuracy: pipeline_v2 vs autograd (realistic KDA layer) ===")
for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
    a = r_auto[name]
    p = r_pv2[name]
    has_nan_a = torch.isnan(a).any().item()
    has_nan_p = torch.isnan(p).any().item()
    if has_nan_a or has_nan_p:
        print(f"  {name}: autograd_nan={has_nan_a}, pv2_nan={has_nan_p}")
        continue
    cos = F.cosine_similarity(a.flatten().unsqueeze(0), p.flatten().unsqueeze(0)).item()
    max_diff = (a - p).abs().max().item()
    ratio = (p.abs().max() / a.abs().max()).item() if a.abs().max() > 0 else float('nan')
    print(f"  {name}: cos={cos:.6f}, max_diff={max_diff:.4e}, ratio={ratio:.4f}, "
          f"a_max={a.abs().max():.4e}, p_max={p.abs().max():.4e}")

# Check if the issue is the g_cumsum base (natural log vs log2)
# The forward uses natural log with clamp ±50
# The backward pipeline uses log2 base
# Let's check: does the forward Aqk use clamped or unclamped g?
from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum
g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
RCP_LN2 = 1.0 / math.log(2.0)
g_cumsum_log2 = g_cumsum * RCP_LN2

# Forward uses: gcs5_c = clamp(gcs5, -50, 50), then exp(gcs5_c)
# Backward uses: g_cumsum_log2 (unclamped), then exp2(g_cumsum_log2)
# For g_cumsum < -50: forward exp(clamp(-500, -50, 50)) = exp(-50) ≈ 1.9e-22
# Backward exp2(-500 * RCP_LN2) = exp2(-721) = 0 (exact underflow)
# So the backward treats these as exactly 0, while forward treats them as ~1.9e-22
# This difference matters when multiplied by large values

print(f"\ng_cumsum range: [{g_cumsum.min():.2f}, {g_cumsum.max():.2f}]")
print(f"Fraction |g_cumsum| > 50: {(g_cumsum.abs() > 50).float().mean():.4f}")

print("\nDone.")
