"""Debug: test pipeline_v2 with EXACT realistic inputs from KimiDeltaAttention layer."""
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention

hidden_size = 7168
head_dim = 56
num_heads = 128
B, T = 2, 2048
dtype = torch.bfloat16
scale = head_dim ** -0.5

torch.manual_seed(42)
layer = KimiDeltaAttention(
    hidden_size=hidden_size, head_dim=head_dim,
    num_heads=num_heads, num_v_heads=num_heads,
    mode='chunk', use_short_conv=True, norm_eps=1e-5, layer_idx=0,
).to("npu").to(dtype)

torch.manual_seed(123)
hs = torch.randn(B, T, hidden_size, device="npu", dtype=dtype) * 0.01

# Extract exact inputs from layer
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

BT = 64
g_cs = g.float().reshape(B, T//BT, BT, num_heads, head_dim).cumsum(dim=2)
print(f"Realistic inputs from layer:")
print(f"  q: L2-norm, range=[{q.float().min():.4f}, {q.float().max():.4f}]")
print(f"  k: L2-norm, range=[{k.float().min():.4f}, {k.float().max():.4f}]")
print(f"  v: abs_max={v.float().abs().max():.4e}")
print(f"  g: range=[{g.float().min():.4f}, {g.float().max():.4f}]")
print(f"  g_cumsum: range=[{g_cs.min():.4f}, {g_cs.max():.4f}]")
print(f"  beta: range=[{beta_raw.float().min():.4f}, {beta_raw.float().max():.4f}]")

# Use realistic grad_output magnitude
do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300

from importlib import reload
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod

for mode in ["autograd", "pipeline_v2"]:
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
    reload(opt_mod)
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_fn

    q_t = q.clone().requires_grad_(True)
    k_t = k.clone().requires_grad_(True)
    v_t = v.clone().requires_grad_(True)
    g_t = g.clone().requires_grad_(True)
    b_t = beta_raw.clone().requires_grad_(True)

    o, _ = kda_fn(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
    o_nan = torch.isnan(o).any().item()
    print(f"\n{mode}: fwd nan={o_nan}")
    
    if not o_nan:
        o.backward(do)
        for name, grad in [("dq", q_t.grad), ("dk", k_t.grad), ("dv", v_t.grad),
                            ("dg", g_t.grad), ("dbeta", b_t.grad)]:
            if grad is not None:
                has_nan = torch.isnan(grad).any().item()
                nan_frac = torch.isnan(grad).float().mean().item() if has_nan else 0
                abs_max = grad[torch.isfinite(grad)].abs().max().item() if torch.isfinite(grad).any() else float('nan')
                print(f"  {name}: nan={has_nan}, nan_frac={nan_frac:.4f}, abs_max={abs_max:.4e}")

# Now check per-head NaN pattern
print("\n\n=== Per-head NaN analysis (pipeline_v2) ===")
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
reload(opt_mod)
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_fn3

q_t = q.clone().requires_grad_(True)
k_t = k.clone().requires_grad_(True)
v_t = v.clone().requires_grad_(True)
g_t = g.clone().requires_grad_(True)
b_t = beta_raw.clone().requires_grad_(True)

o, _ = kda_fn3(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
o.backward(do)

dq = q_t.grad
# Check which heads have NaN
for h in range(min(10, num_heads)):
    dq_h = dq[:, :, h, :]
    has_nan = torch.isnan(dq_h).any().item()
    if has_nan:
        nan_frac = torch.isnan(dq_h).float().mean().item()
        # Check per-chunk
        dq_h5 = dq_h.reshape(B, T//BT, BT, head_dim)
        first_nan_chunk = -1
        for c in range(T//BT):
            if torch.isnan(dq_h5[:, c]).any():
                first_nan_chunk = c
                break
        print(f"  head {h}: nan_frac={nan_frac:.4f}, first_nan_chunk={first_nan_chunk}")
    else:
        print(f"  head {h}: OK")

# Check g range per head
print("\n  g_cumsum per head (first 10):")
for h in range(min(10, num_heads)):
    g_h = g[:, :, h, :].float()
    g_cs_h = g_h.reshape(B, T//BT, BT, head_dim).cumsum(dim=2)
    print(f"  head {h}: g_cs range=[{g_cs_h.min():.2f}, {g_cs_h.max():.2f}]")
