"""Quick numerical test for the fused backward fix.

Compares our custom backward (FusedMainLoopFunction) against PyTorch autograd
to verify gradient correctness.
"""
import os
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_DEBUG_FUSED"] = "0"

import torch
import torch_npu  # noqa: F401

B, T, H, K, V, BT = 2, 512, 4, 64, 64, 64

device = "npu"
torch.manual_seed(42)
q = (torch.randn(B, T, H, K, device=device) * 0.1).detach().requires_grad_(True)
k = (torch.randn(B, T, H, K, device=device) * 0.1).detach().requires_grad_(True)
v = (torch.randn(B, T, H, V, device=device) * 0.1).detach().requires_grad_(True)
g = (torch.randn(B, T, H, K, device=device) * 0.05).detach().requires_grad_(True)
beta = (torch.rand(B, T, H, device=device) * 0.3).detach().requires_grad_(True)
scale = K ** -0.5

print("=" * 60)
print("Step 1: Run STANDARD forward+backward (autograd ground truth)")
print("=" * 60)
from megatron.ext.fla_kda.ops.triton_chunk.optimized import (
    _chunk_kda_fwd_python_loop,
    chunk_kda_fwd_optimized,
)

o_ref, _ = _chunk_kda_fwd_python_loop(
    q=q, k=k, v=v, g=g, beta=beta,
    scale=scale, chunk_size=BT,
)
print(f"o_ref: shape={o_ref.shape}, mean={o_ref.mean():.6f}, "
      f"std={o_ref.std():.6f}, finite={torch.isfinite(o_ref).all()}")

loss_ref = o_ref.sum()
loss_ref.backward()
grads_ref = {
    "dq": q.grad.clone(), "dk": k.grad.clone(), "dv": v.grad.clone(),
    "dg": g.grad.clone(), "dbeta": beta.grad.clone(),
}
for name, grad in grads_ref.items():
    print(f"  {name}: mean={grad.mean():.6e}, std={grad.std():.6e}, "
          f"finite={torch.isfinite(grad).all()}, has_nan={torch.isnan(grad).any()}")

# Zero grads for fused run
q.grad.zero_(); k.grad.zero_(); v.grad.zero_(); g.grad.zero_(); beta.grad.zero_()

print()
print("=" * 60)
print("Step 2: Run FUSED forward+backward (our custom implementation)")
print("=" * 60)

o_fused, _ = chunk_kda_fwd_optimized(
    q=q, k=k, v=v, g=g, beta=beta,
    scale=scale, chunk_size=BT,
)
print(f"o_fused: shape={o_fused.shape}, mean={o_fused.mean():.6f}, "
      f"std={o_fused.std():.6f}, finite={torch.isfinite(o_fused).all()}")

# Compare forward
fwd_diff = (o_ref - o_fused).abs().max().item()
fwd_cos = torch.nn.functional.cosine_similarity(
    o_ref.flatten().unsqueeze(0).float(),
    o_fused.flatten().unsqueeze(0).float(),
).item()
print(f"Forward comparison: max_diff={fwd_diff:.6e}, cos_sim={fwd_cos:.6f}")

loss_fused = o_fused.sum()
loss_fused.backward()
grads_fused = {
    "dq": q.grad.clone(), "dk": k.grad.clone(), "dv": v.grad.clone(),
    "dg": g.grad.clone(), "dbeta": beta.grad.clone(),
}
for name, grad in grads_fused.items():
    print(f"  {name}: mean={grad.mean():.6e}, std={grad.std():.6e}, "
          f"finite={torch.isfinite(grad).all()}, has_nan={torch.isnan(grad).any()}")

print()
print("=" * 60)
print("Step 3: Compare gradients")
print("=" * 60)
all_ok = True
for name in ["dq", "dk", "dv", "dg", "dbeta"]:
    ref_g = grads_ref[name].float()
    fused_g = grads_fused[name].float()
    has_nan = torch.isnan(fused_g).any().item()
    if has_nan:
        print(f"  {name}: *** NaN ***")
        all_ok = False
        continue
    mask = torch.isfinite(ref_g) & torch.isfinite(fused_g)
    if mask.sum() == 0:
        print(f"  {name}: all non-finite")
        all_ok = False
        continue
    max_diff = (ref_g[mask] - fused_g[mask]).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        ref_g[mask].flatten().unsqueeze(0),
        fused_g[mask].flatten().unsqueeze(0),
    ).item()
    status = "PASS" if cos > 0.99 else "FAIL"
    if status == "FAIL":
        all_ok = False
    print(f"  {name}: {status}  cos={cos:.6f}  max_diff={max_diff:.6e}")

print(f"\n{'='*60}")
print("PASS" if all_ok else "FAIL")
