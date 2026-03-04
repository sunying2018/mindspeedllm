"""Check if the dAqk scaling is correct in pipeline_v2."""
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

# Use SMALL inputs to avoid numerical issues and focus on scaling
B, T, H, K, V = 1, 128, 2, 8, 8
BT = 64; scale = K ** -0.5
RCP_LN2 = 1.0 / math.log(2.0)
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

print("=== Small input accuracy test ===")
for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
    a = results["autograd"][name]
    p = results["pipeline_v2"][name]
    cos = F.cosine_similarity(a.flatten().unsqueeze(0), p.flatten().unsqueeze(0)).item()
    max_diff = (a - p).abs().max().item()
    ratio = (p.abs().max() / a.abs().max()).item() if a.abs().max() > 0 else float('nan')
    print(f"  {name}: cos_sim={cos:.6f}, max_diff={max_diff:.4e}, "
          f"autograd_max={a.abs().max():.4e}, pv2_max={p.abs().max():.4e}, ratio={ratio:.4f}")

print("\nDone.")
