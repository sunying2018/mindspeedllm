#!/usr/bin/env python3
"""Test the inverse chain rule: dM from dA where A = M^{-1}.

Given:
  M = I - L  (L is strictly lower triangular, depends on k, g, beta)
  A = M^{-1}
  w = A @ rhs

We have dA (from dw @ rhs^T). We need dM, then dL = -dM.

Standard formula: dM = -A^T @ dA @ A^T

Let's verify this against autograd.
"""
import torch
torch.npu.set_device(0)

device = 'npu'
BT = 8  # Small for debugging

torch.manual_seed(42)

# Create a simple strictly lower triangular L
L_data = torch.randn(BT, BT, device=device, dtype=torch.float32) * 0.1
tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=-1)
L_data = L_data * tril_strict

# ========== Autograd ==========
L = L_data.clone().requires_grad_(True)
M = torch.eye(BT, device=device) - L * tril_strict  # M = I - tril_strict(L)
A = torch.linalg.inv(M)

# Fake rhs and dw
rhs = torch.randn(BT, 4, device=device) * 0.1
dw = torch.randn(BT, 4, device=device) * 0.1

w = A @ rhs
loss = (w * dw).sum()
loss.backward()

dL_autograd = L.grad.clone()
print(f"Autograd dL: abs_max={dL_autograd.abs().max().item():.6e}")
print(f"dL (tril_strict only): {(dL_autograd * tril_strict).abs().max().item():.6e}")
print(f"dL (diagonal): {torch.diag(dL_autograd).abs().max().item():.6e}")
print(f"dL (upper): {(dL_autograd * torch.triu(torch.ones_like(dL_autograd), diagonal=1)).abs().max().item():.6e}")

# ========== Manual inverse chain rule ==========
with torch.no_grad():
    M_det = torch.eye(BT, device=device) - L_data * tril_strict
    A_det = torch.linalg.inv(M_det)
    AT = A_det.T
    
    # dA = dw @ rhs^T
    dA = dw @ rhs.T
    
    # dM = -A^T @ dA @ A^T
    dM = -AT @ dA @ AT
    
    # dL = -dM (since M = I - L, dM = -dL)
    dL_manual = -dM * tril_strict

print(f"\nManual dL: abs_max={dL_manual.abs().max().item():.6e}")

diff = (dL_autograd - dL_manual).abs()
print(f"\nDiff: abs_max={diff.max().item():.6e}")
print(f"Match: {diff.max().item() < 1e-5}")

# Let's also check: what if we DON'T mask dA?
print("\n--- Checking dA masking ---")
print(f"dA full: abs_max={dA.abs().max().item():.6e}")
print(f"dA tril_strict: abs_max={(dA * tril_strict).abs().max().item():.6e}")
print(f"dA diagonal: abs_max={torch.diag(dA).abs().max().item():.6e}")
print(f"dA upper: abs_max={(dA * torch.triu(torch.ones_like(dA), diagonal=1)).abs().max().item():.6e}")

# Test with masked dA
dM_masked = -AT @ (dA * tril_strict) @ AT
dL_masked = -dM_masked * tril_strict
diff_masked = (dL_autograd - dL_masked).abs()
print(f"\nWith dA masked: diff={diff_masked.max().item():.6e}")
