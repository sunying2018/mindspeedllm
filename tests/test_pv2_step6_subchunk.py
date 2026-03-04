"""Check g_from_ref within sub-chunks for head 1."""
import os, sys, math
os.environ["FLA_KDA_MODE"] = "triton_chunk"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention
from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum

hidden_size = 7168; head_dim = 56; num_heads = 128; B = 2; T = 2048; BT = 64; BC = 16; NC = BT // BC
dtype = torch.bfloat16; RCP_LN2 = 1.0 / math.log(2.0); NT = T // BT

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

# Check sub-chunk g ranges for head 1
target_head = 1
g_ch = g_cumsum_log2[:, :, target_head, :].reshape(B, NT, BT, head_dim)

print(f"=== Sub-chunk g_cumsum_log2 ranges for head {target_head} ===")
for c in range(min(3, NT)):
    print(f"\n  Chunk {c}:")
    for sc in range(NC):
        s, e = sc * BC, sc * BC + BC
        g_sc = g_ch[:, c, s:e, :]
        g_ref = g_sc[:, :1, :]  # first position
        g_from_ref = g_sc - g_ref
        print(f"    sub-chunk {sc} (pos {s}-{e-1}): g range=[{g_sc.min():.2f}, {g_sc.max():.2f}], "
              f"g_from_ref range=[{g_from_ref.min():.2f}, {g_from_ref.max():.2f}], "
              f"exp2(g_from_ref) max={torch.pow(2.0, g_from_ref).max():.4e}, "
              f"exp2(-g_from_ref) max={torch.pow(2.0, -g_from_ref).max():.4e}")

# Also check: what's the per-position g step?
g_per_pos = g[:, :, target_head, :].float()  # raw g (not cumsum)
print(f"\n=== Raw g per position for head {target_head} ===")
print(f"  g range: [{g_per_pos.min():.4f}, {g_per_pos.max():.4f}]")
print(f"  g mean: {g_per_pos.mean():.4f}")
print(f"  g * RCP_LN2 range: [{(g_per_pos * RCP_LN2).min():.4f}, {(g_per_pos * RCP_LN2).max():.4f}]")

# Within a sub-chunk of 16 positions, the cumsum difference is sum of 15 g values
# If each g is about -0.5 (log2 base: -0.72), then 15 * -0.72 = -10.8
# But if g is about -11 (log2 base: -15.87), then 15 * -15.87 = -238
# exp2(238) = inf!
g_log2 = g_per_pos * RCP_LN2
print(f"\n  g_log2 (per position) range: [{g_log2.min():.4f}, {g_log2.max():.4f}]")
print(f"  g_log2 abs max: {g_log2.abs().max():.4f}")
print(f"  15 * g_log2.abs().max() = {15 * g_log2.abs().max():.4f}")

print("\nDone.")
