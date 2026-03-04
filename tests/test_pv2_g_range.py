"""Debug: test pipeline_v2 with different g ranges to find the NaN threshold."""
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
import torch, torch_npu, torch.nn.functional as F
torch.npu.set_device(0)

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

B, T, H, K, V, BT = 2, 2048, 4, 56, 56, 64
scale = K ** -0.5
dtype = torch.bfloat16

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=dtype)
q = F.normalize(q, p=2, dim=-1)  # L2 normalized like real model
k = torch.randn(B, T, H, K, device="npu", dtype=dtype)
k = F.normalize(k, p=2, dim=-1)
v = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.02  # small like real model
beta = torch.full((B, T, H), 0.5, device="npu", dtype=dtype)  # ~0.5 like real model
do = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1

print("=== Test: g range vs NaN ===")
print(f"q: L2-normalized, k: L2-normalized, v: scale=0.02, beta: ~0.5")

for g_scale, label in [
    (0.02, "g*0.02 (integration test)"),
    (0.1, "g*0.1"),
    (0.5, "g*0.5"),
    (1.0, "g*1.0"),
    (2.0, "g*2.0"),
    (5.0, "g*5.0"),
    ("softplus", "g=-A*softplus(g_raw) (real model)"),
]:
    torch.manual_seed(42)
    if g_scale == "softplus":
        g_raw = torch.randn(B, T, H, K, device="npu", dtype=dtype)
        g = -torch.ones(1, device="npu") * F.softplus(g_raw.float()).to(dtype)
    else:
        g = torch.randn(B, T, H, K, device="npu", dtype=dtype) * g_scale
    
    g_cs = g.float().reshape(B, T//BT, BT, H, K).cumsum(dim=2)
    g_range = f"[{g_cs.min():.2f}, {g_cs.max():.2f}]"
    
    q_t = q.clone().requires_grad_(True)
    k_t = k.clone().requires_grad_(True)
    v_t = v.clone().requires_grad_(True)
    g_t = g.clone().requires_grad_(True)
    b_t = beta.clone().requires_grad_(True)
    
    o, _ = chunk_kda_optimized(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
    o_nan = torch.isnan(o).any().item()
    
    if not o_nan:
        o.backward(do)
        dq_nan = torch.isnan(q_t.grad).any().item()
        dk_nan = torch.isnan(k_t.grad).any().item()
        dv_nan = torch.isnan(v_t.grad).any().item()
        dg_nan = torch.isnan(g_t.grad).any().item()
        db_nan = torch.isnan(b_t.grad).any().item()
        any_nan = dq_nan or dk_nan or dv_nan or dg_nan or db_nan
        status = "NaN!" if any_nan else "OK"
        nan_detail = f"dq={dq_nan},dk={dk_nan},dv={dv_nan},dg={dg_nan},db={db_nan}" if any_nan else ""
        print(f"  {label:40s} g_cs={g_range:20s} bwd={status} {nan_detail}")
    else:
        print(f"  {label:40s} g_cs={g_range:20s} FWD NaN!")
    
    del q_t, k_t, v_t, g_t, b_t, o
    torch.npu.empty_cache()
