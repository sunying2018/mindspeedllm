"""Trace NaN source with realistic g range."""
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
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
os.environ["FLA_KDA_PIPELINE_V2_DEBUG"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
torch.npu.set_device(0)

B, T, H, K = 1, 128, 4, 56; V = K; BT = 64; scale = K ** -0.5; dtype = torch.bfloat16

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
k = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
v = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1
g = -(torch.rand(B, T, H, K, device="npu", dtype=dtype) * 6 + 5)
beta = torch.sigmoid(torch.randn(B, T, H, device="npu", dtype=dtype))
do = torch.randn(B, T, H, V, device="npu", dtype=dtype)

from importlib import reload
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod
reload(opt_mod)
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_fn

q_t = q.clone().requires_grad_(True)
k_t = k.clone().requires_grad_(True)
v_t = v.clone().requires_grad_(True)
g_t = g.clone().requires_grad_(True)
b_t = beta.clone().requires_grad_(True)

o, _ = kda_fn(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
print("Forward done, running backward with debug...")
o.backward(do)

for name, grad in [("dq", q_t.grad), ("dk", k_t.grad), ("dv", v_t.grad),
                    ("dg", g_t.grad), ("dbeta", b_t.grad)]:
    if grad is not None:
        has_nan = torch.isnan(grad).any().item()
        print(f"  {name}: nan={has_nan}")

print("\nDone.")
