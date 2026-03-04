"""Sweep H values to find where NaN starts appearing in forward."""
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

B, T, K, BT = 2, 2048, 56, 64
scale = K ** -0.5

for H in [1, 2, 4, 8, 16, 32, 64, 128]:
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(B, T, H, K, device="npu", dtype=torch.bfloat16).abs() * 0.1
    g.requires_grad_(True)
    beta = torch.randn(B, T, H, device="npu", dtype=torch.bfloat16).sigmoid()
    beta.requires_grad_(True)

    try:
        o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
        has_nan = torch.isnan(o).any().item()
        abs_max = o.float().abs().max().item() if not has_nan else float('nan')
        nan_frac = torch.isnan(o).float().mean().item()
        print(f"H={H:4d}: nan={has_nan}, nan_frac={nan_frac:.4f}, abs_max={abs_max:.4e}")
    except Exception as e:
        print(f"H={H:4d}: ERROR: {e}")
    
    # Free memory
    del q, k, v, g, beta, o
    torch.npu.empty_cache()

print("\nDone.")
