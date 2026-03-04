"""Quick test: verify forward pass produces correct output."""
import torch

def _exp2(x):
    return torch.pow(2.0, x)

def fwd_chunk_kda(q, k, v, g, beta, Aqk, Akk, scale, chunk_size=64):
    """Forward pass for chunk KDA."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT

    outputs = []
    h_state = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)

    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        q_c = q[:, ts:te].float()
        k_c = k[:, ts:te].float()
        v_c = v[:, ts:te].float()
        g_c = g[:, ts:te].float()
        beta_c = beta[:, ts:te].float()
        Aqk_c = Aqk[:, ts:te, :, :BT].float()  # [B, BT, H, BT]
        Akk_c = Akk[:, ts:te, :, :BT].float()  # [B, BT, H, BT]

        g_last = g_c[:, -1:, :, :]  # [B, 1, H, K]

        # w = Akk @ (k * beta * exp2(g))
        kb = k_c * beta_c.unsqueeze(-1) * _exp2(g_c)
        # Akk_c[b, i, h, j] * kb[b, j, h, k] -> w[b, i, h, k]
        w = torch.einsum('bihj,bjhk->bihk', Akk_c, kb)

        # u = Akk @ (v * beta)
        vb = v_c * beta_c.unsqueeze(-1)
        u = torch.einsum('bihj,bjhv->bihv', Akk_c, vb)

        # kg = k * exp2(g_last - g)
        kg = k_c * _exp2(g_last - g_c)

        # v_new = u + kg @ h
        v_new = u + torch.einsum('bthk,bhkv->bthv', kg, h_state)

        # o = qg @ h + Aqk @ v_new
        qg = q_c * _exp2(g_c) * scale
        o_inter = torch.einsum('bthk,bhkv->bthv', qg, h_state)
        o_intra = torch.einsum('bihj,bjhv->bihv', Aqk_c, v_new)
        o = o_inter + o_intra

        outputs.append(o)

        # State update: h = h * exp2(g_last) + kg^T @ u
        h_state = h_state * _exp2(g_last.squeeze(1)).unsqueeze(-1) + \
                  torch.einsum('bthk,bthv->bhkv', kg, u)

    return torch.cat(outputs, dim=1)


# Test: single chunk, no state, just Aqk @ v_new
B, T, H, K, V, BT = 1, 64, 1, 4, 4, 64
torch.manual_seed(0)
q = torch.randn(B, T, H, K) * 0.1
k = torch.randn(B, T, H, K) * 0.1
v = torch.randn(B, T, H, V) * 0.1
g = torch.zeros(B, T, H, K)  # no gating
beta = torch.ones(B, T, H) * 0.1
scale = K ** -0.5

# Identity Akk (no solve), simple Aqk
Akk = torch.zeros(B, T, H, BT)
for i in range(BT):
    Akk[:, i, :, i] = 1.0  # identity

# Simple lower triangular Aqk
Aqk = torch.zeros(B, T, H, BT)
for i in range(BT):
    for j in range(i+1):
        Aqk[:, i, :, j] = 0.01

# With identity Akk and zero g:
# w = Akk @ (k * beta * 1) = k * beta
# u = Akk @ (v * beta) = v * beta
# kg = k * 1 = k (since g=0, exp2(0)=1)
# v_new = u + kg @ h = v*beta + k @ 0 = v*beta (first chunk, h=0)
# o = qg @ h + Aqk @ v_new = 0 + Aqk @ (v*beta)

# Manual check
vb = v * beta.unsqueeze(-1)  # [1, 64, 1, 4]
# Aqk @ vb: Aqk[b,i,h,j] * vb[b,j,h,v] -> o[b,i,h,v]
o_manual = torch.einsum('bihj,bjhv->bihv', Aqk.float(), vb.float())

o_fwd = fwd_chunk_kda(q, k, v, g, beta, Aqk, Akk, scale, BT)

print(f"o_manual norm: {o_manual.norm():.6f}")
print(f"o_fwd norm: {o_fwd.norm():.6f}")
print(f"diff: {(o_manual - o_fwd).abs().max():.6f}")

# Now test with autograd
q2 = q.clone().requires_grad_(True)
k2 = k.clone().requires_grad_(True)
v2 = v.clone().requires_grad_(True)
g2 = g.clone().requires_grad_(True)
beta2 = beta.clone().requires_grad_(True)

o2 = fwd_chunk_kda(q2, k2, v2, g2, beta2, Aqk.detach(), Akk.detach(), scale, BT)
do = torch.randn_like(o2)
o2.backward(do)
print(f"\nAutograd works: dq norm={q2.grad.norm():.6f}, dk norm={k2.grad.norm():.6f}")
print(f"dv norm={v2.grad.norm():.6f}, dbeta norm={beta2.grad.norm():.6f}")
print(f"dg norm={g2.grad.norm():.6f}")
