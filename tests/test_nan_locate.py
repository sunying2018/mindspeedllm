"""Locate exactly where NaN first appears in the forward pass."""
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

B, T, H, K, BT = 2, 2048, 4, 56, 64
scale = K ** -0.5

# Test with small inputs (like integration test) vs large inputs
for input_scale, label in [(0.1, "scale=0.1"), (1.0, "scale=1.0")]:
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * input_scale
    k = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * input_scale
    v = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * input_scale
    g = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * 0.02
    beta = torch.randn(B, T, H, device="npu", dtype=torch.bfloat16) * 0.1

    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized
    o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    has_nan = torch.isnan(o).any().item()
    nan_frac = torch.isnan(o).float().mean().item()
    print(f"{label}: nan={has_nan}, nan_frac={nan_frac:.4f}, "
          f"abs_max={o[torch.isfinite(o)].abs().max().item() if torch.isfinite(o).any() else 'all_bad':.4e}")

    # Check per-chunk NaN
    if has_nan:
        NT = T // BT
        o5 = o.reshape(B, NT, BT, H, K)
        for t in range(NT):
            chunk_nan = torch.isnan(o5[:, t]).any().item()
            if chunk_nan:
                chunk_nan_frac = torch.isnan(o5[:, t]).float().mean().item()
                print(f"  chunk {t}: nan_frac={chunk_nan_frac:.4f}")
            else:
                print(f"  chunk {t}: OK, abs_max={o5[:, t].float().abs().max():.4e}")
    
    del q, k, v, g, beta, o
    torch.npu.empty_cache()

# Now test with _chunk_kda_fwd_python_loop directly to see intermediate values
print("\n--- Direct python loop test ---")
torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * 0.1
k = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * 0.1
v = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * 0.1
g = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16) * 0.02
beta = torch.randn(B, T, H, device="npu", dtype=torch.bfloat16) * 0.1

from megatron.ext.fla_kda.ops.triton_chunk.optimized import _chunk_kda_fwd_python_loop
o2, _ = _chunk_kda_fwd_python_loop(q, k, v, g, beta, scale=scale, chunk_size=BT)
has_nan2 = torch.isnan(o2).any().item()
nan_frac2 = torch.isnan(o2).float().mean().item()
print(f"python_loop: nan={has_nan2}, nan_frac={nan_frac2:.4f}")
