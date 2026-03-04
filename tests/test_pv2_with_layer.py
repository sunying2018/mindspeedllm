"""Test pipeline_v2 through the full KimiDeltaAttention layer + checkpoint.

Uses torch.utils.checkpoint instead of Megatron's CheckpointFunction
(which requires CUDA RNG state not available on pure NPU).
"""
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
import torch, torch_npu
from torch.utils.checkpoint import checkpoint as torch_checkpoint
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention

hidden_size = 7168
head_dim = 56
num_heads = 128
B, T = 2, 2048
dtype = torch.bfloat16

print(f"=== Full Layer + Checkpoint Test ===")

for mode_name in ["autograd", "pipeline_v2"]:
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode_name
    from importlib import reload
    import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod
    reload(opt_mod)

    print(f"\n--- Mode: {mode_name} ---")
    
    torch.manual_seed(42)
    layer = KimiDeltaAttention(
        hidden_size=hidden_size, head_dim=head_dim,
        num_heads=num_heads, num_v_heads=num_heads,
        mode='chunk', use_short_conv=True, norm_eps=1e-5, layer_idx=0,
    ).to("npu").to(dtype)

    torch.manual_seed(123)
    hs = torch.randn(B, T, hidden_size, device="npu", dtype=dtype) * 0.01

    # Test 1: Direct forward + backward
    print("  [1] Direct forward+backward...")
    hs1 = hs.clone().requires_grad_(True)
    o1, _, _ = layer(hs1)
    nan1 = torch.isnan(o1).any().item()
    print(f"      fwd nan={nan1}, abs_max={o1.float().abs().max():.4e}")
    if not nan1:
        o1.sum().backward()
        gnan1 = torch.isnan(hs1.grad).any().item()
        print(f"      bwd nan={gnan1}, grad_max={hs1.grad.float().abs().max():.4e}")

    # Test 2: Through torch.utils.checkpoint
    print("  [2] Through torch.utils.checkpoint...")
    hs2 = hs.clone().requires_grad_(True)
    
    def run_fn(x):
        o, _, _ = layer(x)
        return o
    
    o2 = torch_checkpoint(run_fn, hs2, use_reentrant=True)
    nan2 = torch.isnan(o2).any().item()
    print(f"      fwd nan={nan2}, abs_max={o2.float().abs().max():.4e}")
    if not nan2:
        o2.sum().backward()
        gnan2 = torch.isnan(hs2.grad).any().item() if hs2.grad is not None else "None"
        gmax2 = hs2.grad.float().abs().max().item() if hs2.grad is not None and hs2.grad is not None and not torch.isnan(hs2.grad).any() else "N/A"
        print(f"      bwd nan={gnan2}, grad_max={gmax2}")

    # Test 3: 3 cascaded layers + checkpoint
    print("  [3] 3 cascaded layers + checkpoint...")
    torch.manual_seed(42)
    layers = [KimiDeltaAttention(
        hidden_size=hidden_size, head_dim=head_dim,
        num_heads=num_heads, num_v_heads=num_heads,
        mode='chunk', use_short_conv=True, norm_eps=1e-5, layer_idx=i,
    ).to("npu").to(dtype) for i in range(3)]
    
    def run_3(x):
        for l in layers:
            o, _, _ = l(x)
            x = x + o
        return x
    
    hs3 = hs.clone().requires_grad_(True)
    o3 = torch_checkpoint(run_3, hs3, use_reentrant=True)
    nan3 = torch.isnan(o3).any().item()
    print(f"      fwd nan={nan3}, abs_max={o3.float().abs().max():.4e}")
    if not nan3:
        o3.sum().backward()
        gnan3 = torch.isnan(hs3.grad).any().item() if hs3.grad is not None else "None"
        gmax3 = hs3.grad.float().abs().max().item() if hs3.grad is not None and not torch.isnan(hs3.grad).any() else "N/A"
        print(f"      bwd nan={gnan3}, grad_max={gmax3}")
    
    del layer, layers
    torch.npu.empty_cache()

print("\nDone.")
