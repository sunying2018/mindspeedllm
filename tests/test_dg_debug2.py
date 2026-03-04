"""Debug dgk mismatch."""
import torch

def _exp2(x):
    return torch.pow(2.0, x)

B, T, H, K, V, BT = 1, 64, 1, 4, 4, 64
NT = T // BT
torch.manual_seed(42)

g = torch.randn(B, T, H, K) * 0.05
h = torch.randn(B, NT, H, K, V) * 0.1
dh = torch.randn(B, NT, H, K, V) * 0.1

# Loop
g_c = g[0, :BT, 0].float()  # [BT, K]
h_c = h[0, 0, 0].float()    # [K, V]
dh_c = dh[0, 0, 0].float()  # [K, V]
g_last = g_c[-1]             # [K]
dgk_loop = (h_c * dh_c).sum(0) * _exp2(g_last)  # sum over V -> [K]
# Wait, h_c is [K, V], sum(0) sums over K! That's wrong!
# Actually sum(0) on [K, V] sums over dim 0 which is K.
# But we want sum over V (dim 1).
# Let me check FLA kernel:
# b_dgk += tl.sum(b_h * b_dh, axis=0)
# b_h is [BV, BK], so axis=0 sums over BV -> [BK]
# So it's sum over V dimension -> [K]. That's correct.
# But h_c is [K, V], so sum(0) sums over K, not V!

print("h_c shape:", h_c.shape)  # [K, V]
print("sum(0) shape:", (h_c * dh_c).sum(0).shape)  # [V] - wrong!
print("sum(-1) shape:", (h_c * dh_c).sum(-1).shape)  # [K] - correct!

# The loop version has a bug! sum(0) on [K,V] gives [V], not [K]
# FLA kernel: b_h is [BV, BK], sum(axis=0) gives [BK] = [K]
# So in PyTorch: h_c is [K, V], we need sum over V -> sum(-1) or sum(1)
dgk_correct = (h_c * dh_c).sum(-1) * _exp2(g_last)  # [K]
print("\ndgk with sum(0):", (h_c * dh_c).sum(0).shape, "= [V] WRONG")
print("dgk with sum(-1):", (h_c * dh_c).sum(-1).shape, "= [K] CORRECT")
