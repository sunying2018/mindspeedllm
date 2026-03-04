"""Debug: locate exactly where NaN appears in pipeline_v2 backward through KDA layer."""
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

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

print("=== Debug: Step-by-step forward + backward ===")

# Step-by-step forward (replicate KimiDeltaAttention.forward)
import torch.nn.functional as F
from einops import rearrange

hs_in = hs.clone().requires_grad_(True)

# Projections
q = F.silu(layer.q_proj(hs_in))
k = F.silu(layer.k_proj(hs_in))
v = F.silu(layer.v_proj(hs_in))
g_raw = layer.f_proj_up(layer.f_proj_down(hs_in))
beta_raw = layer.b_proj(hs_in).sigmoid()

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

print(f"q: nan={torch.isnan(q).any()}, abs_max={q.float().abs().max():.4e}")
print(f"k: nan={torch.isnan(k).any()}, abs_max={k.float().abs().max():.4e}")
print(f"v: nan={torch.isnan(v).any()}, abs_max={v.float().abs().max():.4e}")
print(f"g: nan={torch.isnan(g).any()}, range=[{g.float().min():.4f}, {g.float().max():.4f}]")
print(f"beta: nan={torch.isnan(beta_raw).any()}, range=[{beta_raw.float().min():.4f}, {beta_raw.float().max():.4f}]")

# KDA forward
o_kda, _ = chunk_kda_optimized(q, k, v, g, beta_raw, scale=scale, chunk_size=64)
print(f"\no_kda: nan={torch.isnan(o_kda).any()}, abs_max={o_kda.float().abs().max():.4e}")
print(f"o_kda requires_grad={o_kda.requires_grad}, grad_fn={o_kda.grad_fn}")

# Gate + RMSNorm
gate = rearrange(
    layer.g_proj_up(layer.g_proj_down(hs_in)), 'b t (h d) -> b t h d', d=head_dim
)
print(f"gate: nan={torch.isnan(gate).any()}, abs_max={gate.float().abs().max():.4e}")

o_normed = layer.o_norm(o_kda, gate)
print(f"o_normed: nan={torch.isnan(o_normed).any()}, abs_max={o_normed.float().abs().max():.4e}")

o_flat = rearrange(o_normed, 'b t h d -> b t (h d)')
o_out = layer.o_proj(o_flat)
print(f"o_out: nan={torch.isnan(o_out).any()}, abs_max={o_out.float().abs().max():.4e}")

# Backward
print("\n--- Backward ---")
loss = o_out.sum()
print(f"loss: {loss.item():.4e}")

# Register hooks to track gradient flow
def make_hook(name):
    def hook(grad):
        has_nan = torch.isnan(grad).any().item()
        nan_frac = torch.isnan(grad).float().mean().item() if has_nan else 0
        print(f"  grad@{name}: nan={has_nan}, nan_frac={nan_frac:.4f}, "
              f"abs_max={grad[torch.isfinite(grad)].abs().max().item() if torch.isfinite(grad).any() else 'all_bad':.4e}, "
              f"shape={list(grad.shape)}")
    return hook

o_out.register_hook(make_hook("o_out"))
o_normed.register_hook(make_hook("o_normed"))
o_kda.register_hook(make_hook("o_kda"))
gate.register_hook(make_hook("gate"))
q.register_hook(make_hook("q"))
k.register_hook(make_hook("k"))
v.register_hook(make_hook("v"))
g.register_hook(make_hook("g"))
beta_raw.register_hook(make_hook("beta"))

loss.backward()

print(f"\nhs_in.grad nan={torch.isnan(hs_in.grad).any().item() if hs_in.grad is not None else 'None'}")
