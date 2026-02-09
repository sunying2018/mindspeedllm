#!/sharedata/sy/envs/miniforge3/envs/py310/bin/python
"""Simple test for fused main loop training backward."""

import os
import sys

# Set env vars BEFORE importing torch
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"

import torch
try:
    import torch_npu
except:
    pass

sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized


def test_backward():
    B, T, H, K, V = 2, 1024, 16, 128, 128  # Larger size for testing
    BT = 64
    device = "npu:0"
    dtype = torch.bfloat16
    
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype, requires_grad=True) * 0.5 + 0.5
    scale = K ** -0.5
    
    print(f"Test config: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT}")
    print(f"FUSED_MAIN_LOOP_TRAINING = {os.environ.get('FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING')}")
    
    # Forward
    print("\n1. Running forward...")
    o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
    print(f"   Output shape: {o.shape}")
    print(f"   Output requires_grad: {o.requires_grad}")
    print(f"   Output grad_fn: {o.grad_fn}")
    
    # Backward
    print("\n2. Running backward...")
    grad_output = torch.randn_like(o)
    try:
        o.backward(grad_output)
        print("   Backward succeeded!")
        print(f"   dq shape: {q.grad.shape if q.grad is not None else 'None'}")
        print(f"   dk shape: {k.grad.shape if k.grad is not None else 'None'}")
        print(f"   dv shape: {v.grad.shape if v.grad is not None else 'None'}")
        print(f"   dg shape: {g.grad.shape if g.grad is not None else 'None'}")
        print(f"   dbeta shape: {beta.grad.shape if beta.grad is not None else 'None'}")
    except Exception as e:
        print(f"   Backward failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_backward()
