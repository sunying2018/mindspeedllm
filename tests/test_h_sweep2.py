"""Debug: check if NaN comes from g magnitude causing exp overflow."""
import os, sys
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_ALLOW_FUSED_INTER_SOLVE_TRAINING"] = "1"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_CHUNK_STATE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu
torch.npu.set_device(0)

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

B, T, H, K, BT = 2, 2048, 4, 56, 64
scale = K ** -0.5

# Test 1: Use the same data generation as test_pipeline_v2_integration.py
# which was passing before
for g_scale, label in [(0.1, "g*0.1"), (0.01, "g*0.01"), (0.001, "g*0.001")]:
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16).abs() * g_scale
    g.requires_grad_(True)
    beta = torch.randn(B, T, H, device="npu", dtype=torch.bfloat16).sigmoid()
    beta.requires_grad_(True)

    # Check g cumsum range
    g_cs = g.float().reshape(B, T//BT, BT, H, K).cumsum(dim=2)
    print(f"\n{label}: g_cumsum range=[{g_cs.min():.3f}, {g_cs.max():.3f}], "
          f"exp range=[{torch.exp(g_cs).min():.3e}, {torch.exp(g_cs).max():.3e}]")

    o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    has_nan = torch.isnan(o).any().item()
    nan_frac = torch.isnan(o).float().mean().item()
    print(f"  output: nan={has_nan}, nan_frac={nan_frac:.4f}")
    del q, k, v, g, beta, o
    torch.npu.empty_cache()

# Test 2: Check what the passing integration test uses
print("\n--- Checking integration test data generation ---")
torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
# Try negative g (as in real model: g = -F.softplus(g_raw))
g_raw = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16)
g = -torch.nn.functional.softplus(g_raw.float()).to(torch.bfloat16)
g.requires_grad_(True)
beta = torch.randn(B, T, H, device="npu", dtype=torch.bfloat16).sigmoid()
beta.requires_grad_(True)

g_cs = g.float().reshape(B, T//BT, BT, H, K).cumsum(dim=2)
print(f"softplus g: g_cumsum range=[{g_cs.min():.3f}, {g_cs.max():.3f}], "
      f"exp range=[{torch.exp(g_cs).min():.3e}, {torch.exp(g_cs).max():.3e}]")

o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
has_nan = torch.isnan(o).any().item()
nan_frac = torch.isnan(o).float().mean().item()
print(f"  output: nan={has_nan}, nan_frac={nan_frac:.4f}")
