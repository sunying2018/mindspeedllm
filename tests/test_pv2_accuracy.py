"""Verify pipeline_v2 gradient accuracy vs autograd baseline with realistic inputs."""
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
from importlib import reload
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

import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod

results = {}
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
    o.backward(do)
    results[mode] = {
        "o": o.detach().float(),
        "dq": q_t.grad.float(), "dk": k_t.grad.float(), "dv": v_t.grad.float(),
        "dg": g_t.grad.float(), "dbeta": b_t.grad.float(),
    }

print("=== Accuracy: pipeline_v2 vs autograd ===")
for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
    a = results["autograd"][name]
    p = results["pipeline_v2"][name]
    
    # Cosine similarity
    cos = F.cosine_similarity(a.flatten().unsqueeze(0), p.flatten().unsqueeze(0)).item()
    
    # Relative error (excluding near-zero elements)
    mask = a.abs() > 1e-6
    if mask.any():
        rel_err = ((a[mask] - p[mask]).abs() / a[mask].abs()).mean().item()
    else:
        rel_err = float('nan')
    
    # Max absolute difference
    max_diff = (a - p).abs().max().item()
    
    print(f"  {name}: cos_sim={cos:.6f}, rel_err={rel_err:.4e}, max_diff={max_diff:.4e}, "
          f"autograd_max={a.abs().max():.4e}, pv2_max={p.abs().max():.4e}")

# Per-head cosine similarity for dq
print("\n=== Per-head dq cosine similarity (first 15) ===")
for hh in range(min(15, num_heads)):
    a_h = results["autograd"]["dq"][:, :, hh, :].flatten()
    p_h = results["pipeline_v2"]["dq"][:, :, hh, :].flatten()
    cos = F.cosine_similarity(a_h.unsqueeze(0), p_h.unsqueeze(0)).item()
    print(f"  head {hh}: cos_sim={cos:.6f}, autograd_max={a_h.abs().max():.4e}, pv2_max={p_h.abs().max():.4e}")

print("\nDone.")
