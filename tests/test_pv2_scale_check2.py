"""Check pipeline_v2 accuracy with moderate inputs (no extreme g)."""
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

# Use moderate inputs with K=V=56 to match real config
B, T, H, K = 1, 128, 4, 56
V = K
BT = 64; scale = K ** -0.5
dtype = torch.bfloat16

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
k = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
v = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1
g = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1 - 0.5  # small negative
beta = torch.sigmoid(torch.randn(B, T, H, device="npu", dtype=dtype))
do = torch.randn(B, T, H, V, device="npu", dtype=dtype)

from importlib import reload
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
    b_t = beta.clone().requires_grad_(True)

    o, _ = kda_fn(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
    o.backward(do)
    results[mode] = {
        "o": o.detach().float(),
        "dq": q_t.grad.float(), "dk": k_t.grad.float(), "dv": v_t.grad.float(),
        "dg": g_t.grad.float(), "dbeta": b_t.grad.float(),
    }

print("=== Moderate input accuracy test (K=V=56, small g) ===")
for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
    a = results["autograd"][name]
    p = results["pipeline_v2"][name]
    has_nan_a = torch.isnan(a).any().item()
    has_nan_p = torch.isnan(p).any().item()
    if has_nan_a or has_nan_p:
        print(f"  {name}: autograd_nan={has_nan_a}, pv2_nan={has_nan_p}")
        continue
    cos = F.cosine_similarity(a.flatten().unsqueeze(0), p.flatten().unsqueeze(0)).item()
    max_diff = (a - p).abs().max().item()
    ratio = (p.abs().max() / a.abs().max()).item() if a.abs().max() > 0 else float('nan')
    print(f"  {name}: cos_sim={cos:.6f}, max_diff={max_diff:.4e}, ratio={ratio:.4f}")

# Now test with realistic g range (like the real model)
print("\n=== Realistic g range test ===")
torch.manual_seed(42)
q2 = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
k2 = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
v2 = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1
# Realistic g: per-position g ≈ -5 to -11 (natural log base)
g2 = -(torch.rand(B, T, H, K, device="npu", dtype=dtype) * 6 + 5)  # [-11, -5]
beta2 = torch.sigmoid(torch.randn(B, T, H, device="npu", dtype=dtype))
do2 = torch.randn(B, T, H, V, device="npu", dtype=dtype)

results2 = {}
for mode in ["autograd", "pipeline_v2"]:
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
    reload(opt_mod)
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_fn

    q_t = q2.clone().requires_grad_(True)
    k_t = k2.clone().requires_grad_(True)
    v_t = v2.clone().requires_grad_(True)
    g_t = g2.clone().requires_grad_(True)
    b_t = beta2.clone().requires_grad_(True)

    o, _ = kda_fn(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
    o.backward(do2)
    results2[mode] = {
        "o": o.detach().float(),
        "dq": q_t.grad.float(), "dk": k_t.grad.float(), "dv": v_t.grad.float(),
        "dg": g_t.grad.float(), "dbeta": b_t.grad.float(),
    }

for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
    a = results2["autograd"][name]
    p = results2["pipeline_v2"][name]
    has_nan_a = torch.isnan(a).any().item()
    has_nan_p = torch.isnan(p).any().item()
    if has_nan_a or has_nan_p:
        print(f"  {name}: autograd_nan={has_nan_a}, pv2_nan={has_nan_p}")
        continue
    cos = F.cosine_similarity(a.flatten().unsqueeze(0), p.flatten().unsqueeze(0)).item()
    max_diff = (a - p).abs().max().item()
    ratio = (p.abs().max() / a.abs().max()).item() if a.abs().max() > 0 else float('nan')
    print(f"  {name}: cos_sim={cos:.6f}, max_diff={max_diff:.4e}, ratio={ratio:.4f}")

print("\nDone.")
