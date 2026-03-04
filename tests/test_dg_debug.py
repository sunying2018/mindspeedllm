"""Debug dg mismatch between loop and batched versions."""
import torch

def _exp2(x):
    return torch.pow(2.0, x)

B, T, H, K, V, BT = 1, 64, 1, 4, 4, 64
NT = T // BT
torch.manual_seed(42)
device = "cpu"

q = torch.randn(B, T, H, K, device=device) * 0.1
k = torch.randn(B, T, H, K, device=device) * 0.1
g = torch.randn(B, T, H, K, device=device) * 0.05
beta = torch.randn(B, T, H, device=device) * 0.1
do = torch.randn(B, T, H, V, device=device) * 0.1
dv = torch.randn(B, T, H, V, device=device) * 0.1
h = torch.randn(B, NT, H, K, V, device=device) * 0.1
dh = torch.randn(B, NT, H, K, V, device=device) * 0.1
v_new = torch.randn(B, T, H, V, device=device) * 0.1

# Loop version (reference)
b, hh, n = 0, 0, 0
ts, te = 0, BT
q_c = q[b, ts:te, hh].float()
k_c = k[b, ts:te, hh].float()
g_c = g[b, ts:te, hh].float()
beta_c = beta[b, ts:te, hh].float()
do_c = do[b, ts:te, hh].float()
dv_c = dv[b, ts:te, hh].float()
h_c = h[b, n, hh].float()
dh_c = dh[b, n, hh].float()
vn_c = v_new[b, ts:te, hh].float()

g_last = g_c[-1]
scale = K ** -0.5

b_dq = (do_c @ h_c.T) * _exp2(g_c) * scale
b_dk = (vn_c @ dh_c.T) * _exp2(g_last - g_c)
b_dw = dv_c @ h_c.T
b_dgk = (h_c * dh_c).sum(0) * _exp2(g_last)
kg_c = k_c * _exp2(g_c)
b_dw_neg = -b_dw
b_dkgb = torch.zeros(BT, K)  # A is identity for simplicity
kdk = k_c * b_dk
b_dgk_loop = b_dgk + kdk.sum(0)
last_mask = torch.zeros(BT, 1)
last_mask[-1, 0] = 1.0
dg_loop = q_c * b_dq - kdk + last_mask * b_dgk_loop + kg_c * b_dkgb * beta_c.unsqueeze(-1)

# Batched version
N = B * H * NT
q_bc = q.float().view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).reshape(N, BT, K)
k_bc = k.float().view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).reshape(N, BT, K)
g_bc = g.float().view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).reshape(N, BT, K)
beta_bc = beta.float().view(B, NT, BT, H).permute(0, 3, 1, 2).reshape(N, BT)
do_bc = do.float().view(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).reshape(N, BT, V)
dv_bc = dv.float().view(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).reshape(N, BT, V)
h_bc = h.float().permute(0, 2, 1, 3, 4).reshape(N, K, V)
dh_bc = dh.float().permute(0, 2, 1, 3, 4).reshape(N, K, V)
vn_bc = v_new.float().view(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).reshape(N, BT, V)

g_last_b = g_bc[:, -1:, :]
b_dq_b = torch.bmm(do_bc, h_bc.transpose(1, 2)) * _exp2(g_bc) * scale
b_dk_b = torch.bmm(vn_bc, dh_bc.transpose(1, 2)) * _exp2(g_last_b - g_bc)
b_dw_b = torch.bmm(dv_bc, h_bc.transpose(1, 2))
b_dgk_b = (h_bc * dh_bc).sum(-1) * _exp2(g_last_b.squeeze(1))
kg_bc = k_bc * _exp2(g_bc)
b_dw_neg_b = -b_dw_b
b_dkgb_b = torch.zeros(N, BT, K)
kdk_b = k_bc * b_dk_b
b_dgk_b2 = b_dgk_b + kdk_b.sum(1)
last_mask_b = torch.zeros(N, BT, 1)
last_mask_b[:, -1, :] = 1.0
dg_batch = q_bc * b_dq_b - kdk_b + last_mask_b * b_dgk_b2.unsqueeze(1) + \
           kg_bc * b_dkgb_b * beta_bc.unsqueeze(-1)

print("dg_loop:", dg_loop[0, :5])
print("dg_batch:", dg_batch[0, 0, :5])
print("diff:", (dg_loop - dg_batch[0]).abs().max())

# Check intermediate values
print("\nb_dgk_loop:", b_dgk_loop[:5])
print("b_dgk_batch:", b_dgk_b2[0, :5])
print("b_dq match:", (b_dq - b_dq_b[0]).abs().max())
print("b_dk match:", (b_dk - b_dk_b[0]).abs().max())
print("kdk match:", (kdk - kdk_b[0]).abs().max())
