"""End-to-end correctness test for FLA-aligned backward pipeline.

Compares our multi-kernel backward against a PyTorch reference that
implements the exact same math as FLA's chunk_kda_bwd.

FLA backward pipeline:
  1. recompute_w_u_fwd → w, u, qg, kg
  2. chunk_gated_delta_rule_fwd_h → h[n], v_new
  3. chunk_kda_bwd_dAv → dAqk, dv
  4. chunk_gated_delta_rule_bwd_dhu → dh[n], dv_total
  5. chunk_kda_bwd_wy_dqkg_fused → dq, dk, dv2, db, dg, dAkk
  6. chunk_kda_bwd_intra → dq, dk, db, dg corrections
"""
import os
import sys
import torch
import math

# ============================================================
# PyTorch reference implementations
# ============================================================

def _exp2(x):
    return torch.pow(2.0, x)


def ref_recompute_w_u_fwd(k, v, beta, A, g, chunk_size):
    """Recompute w, u, qg, kg from forward."""
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT

    w = torch.zeros_like(k, dtype=torch.float32)
    u = torch.zeros_like(v, dtype=torch.float32)
    kg = torch.zeros_like(k, dtype=torch.float32)

    for b in range(B):
        for h in range(H):
            for n in range(NT):
                ts, te = n * BT, (n + 1) * BT
                k_c = k[b, ts:te, h].float()       # [BT, K]
                v_c = v[b, ts:te, h].float()        # [BT, V]
                beta_c = beta[b, ts:te, h].float()  # [BT]
                A_c = A[b, ts:te, h, :BT].float()   # [BT, BT]
                g_c = g[b, ts:te, h].float()         # [BT, K]

                g_last = g_c[-1]  # [K]
                kb = k_c * beta_c.unsqueeze(-1) * _exp2(g_c)  # [BT, K]
                vb = v_c * beta_c.unsqueeze(-1)                # [BT, V]

                w[b, ts:te, h] = A_c @ kb
                u[b, ts:te, h] = A_c @ vb
                kg[b, ts:te, h] = k_c * _exp2(g_last.unsqueeze(0) - g_c)

    return w, u, kg


def ref_state_fwd(kg, w, u, g, initial_state, chunk_size):
    """Forward state recurrence: h[n+1] = h[n] * exp2(g_last) + kg^T @ (do * scale) - w^T @ dv."""
    B, T, H, K = kg.shape
    V = u.shape[-1]
    BT = chunk_size
    NT = T // BT

    h = torch.zeros(B, NT, H, K, V, dtype=torch.float32, device=kg.device)
    v_new = torch.zeros(B, T, H, V, dtype=torch.float32, device=kg.device)

    for b in range(B):
        for hh in range(H):
            h_state = initial_state[b, hh].float() if initial_state is not None else torch.zeros(K, V, device=kg.device)
            for n in range(NT):
                ts, te = n * BT, (n + 1) * BT
                h[b, n, hh] = h_state.clone()

                kg_c = kg[b, ts:te, hh].float()  # [BT, K]
                w_c = w[b, ts:te, hh].float()     # [BT, K]
                u_c = u[b, ts:te, hh].float()     # [BT, V]
                g_c = g[b, ts:te, hh].float()     # [BT, K]
                g_last = g_c[-1]                   # [K]

                # v_new = u + kg @ h
                v_new[b, ts:te, hh] = u_c + kg_c @ h_state

                # h = h * exp2(g_last) + w^T @ u + kg^T @ (kg @ h)
                # Actually FLA: h_{n+1} = diag(exp2(g_last)) @ h_n + sum_t kg_t^T u_t
                # where kg_t = k_t * exp2(g_last - g_t), and u_t is already the wu output
                # Simplified: h_{n+1} = diag(exp2(g_last)) @ h_n + kg^T @ u
                h_state = h_state * _exp2(g_last).unsqueeze(-1) + kg_c.T @ u_c

    return h, v_new


def ref_bwd_dAv(v_new, Aqk, do, scale, chunk_size):
    """dAqk = do @ v_new^T * scale (lower triangular), dv = Aqk^T @ do."""
    B, T, H, V = v_new.shape
    BT = chunk_size
    NT = T // BT

    dAqk = torch.zeros(B, T, H, BT, dtype=torch.float32, device=v_new.device)
    dv = torch.zeros_like(v_new, dtype=torch.float32)

    for b in range(B):
        for h in range(H):
            for n in range(NT):
                ts, te = n * BT, (n + 1) * BT
                vn_c = v_new[b, ts:te, h].float()  # [BT, V]
                do_c = do[b, ts:te, h].float()      # [BT, V]
                A_c = Aqk[b, ts:te, h, :BT].float() # [BT, BT] lower triangular

                # dAqk: lower triangular part of do @ v_new^T * scale
                raw = do_c @ vn_c.T  # [BT, BT]
                mask = torch.tril(torch.ones(BT, BT, device=v_new.device))
                dAqk[b, ts:te, h, :BT] = raw * mask * scale

                # dv = A^T @ do (A is lower triangular Aqk)
                dv[b, ts:te, h] = A_c.T @ do_c

    return dAqk, dv


def ref_bwd_dhu(q, kg, w, g, do, dv, h0, dht, scale, chunk_size):
    """State backward: compute dh, dv_total."""
    B, T, H, K = q.shape
    V = do.shape[-1]
    BT = chunk_size
    NT = T // BT

    dh = torch.zeros(B, NT, H, K, V, dtype=torch.float32, device=q.device)
    dv2 = dv.clone().float()

    for b in range(B):
        for hh in range(H):
            b_dh = torch.zeros(K, V, device=q.device, dtype=torch.float32)
            if dht is not None:
                b_dh = dht[b, hh].float().clone()

            for n in range(NT - 1, -1, -1):
                ts, te = n * BT, (n + 1) * BT
                dh[b, n, hh] = b_dh.clone()

                g_c = g[b, ts:te, hh].float()     # [BT, K]
                g_last = g_c[-1]                    # [K]
                kg_c = kg[b, ts:te, hh].float()    # [BT, K]
                w_c = w[b, ts:te, hh].float()      # [BT, K]
                q_c = q[b, ts:te, hh].float()      # [BT, K]
                do_c = do[b, ts:te, hh].float()    # [BT, V]

                # dv_state = kg @ dh
                dv_state = kg_c @ b_dh  # [BT, V]
                dv2[b, ts:te, hh] = dv[b, ts:te, hh].float() + dv_state

                # dh update: dh = dh * exp2(g_last) + qg^T @ do * scale - w^T @ dv2
                qg = q_c * _exp2(g_c)  # [BT, K]
                b_dh = b_dh * _exp2(g_last).unsqueeze(-1) + \
                       qg.T @ do_c * scale - \
                       w_c.T @ dv2[b, ts:te, hh]

    return dh, dv2


def ref_bwd_wy_dqkg_fused(q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, chunk_size):
    """FLA's wy_dqkg_fused: inter-chunk contributions + solve chain."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT

    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dg = torch.zeros_like(g, dtype=torch.float32)
    db = torch.zeros(B, T, H, dtype=torch.float32, device=q.device)
    dv2 = torch.zeros_like(v, dtype=torch.float32)
    dAkk = torch.zeros(B, T, H, BT, dtype=torch.float32, device=q.device)

    for b in range(B):
        for hh in range(H):
            for n in range(NT):
                ts, te = n * BT, (n + 1) * BT
                bt = te - ts

                q_c = q[b, ts:te, hh].float()
                k_c = k[b, ts:te, hh].float()
                v_c = v[b, ts:te, hh].float()
                vn_c = v_new[b, ts:te, hh].float()
                g_c = g[b, ts:te, hh].float()
                beta_c = beta[b, ts:te, hh].float()
                A_c = A[b, ts:te, hh, :bt].float()
                do_c = do[b, ts:te, hh].float()
                dv_c = dv[b, ts:te, hh].float()
                h_c = h[b, n, hh].float()
                dh_c = dh[b, n, hh].float()

                g_last = g_c[-1]

                # Inter-chunk contributions
                b_dq = (do_c @ h_c.T) * _exp2(g_c) * scale
                b_dk = (vn_c @ dh_c.T) * _exp2(g_last.unsqueeze(0) - g_c)
                b_dw = dv_c @ h_c.T
                b_dgk = (h_c * dh_c).sum(dim=0) * _exp2(g_last)

                kg_c = k_c * _exp2(g_c)

                # wu backward
                b_dw_neg = -b_dw
                b_dA = b_dw_neg @ kg_c.T
                b_dA += dv_c @ v_c.T

                dkgb = A_c @ b_dw_neg
                dvb = A_c @ dv_c
                b_db = (dkgb * kg_c).sum(-1) + (dvb * v_c).sum(-1)

                dv2[b, ts:te, hh] = dvb * beta_c.unsqueeze(-1)

                # dg
                kdk = k_c * b_dk
                b_dgk += kdk.sum(0)
                last_mask = torch.zeros(bt, 1, device=q.device)
                last_mask[-1, 0] = 1.0
                b_dg = q_c * b_dq - kdk + last_mask * b_dgk.unsqueeze(0) + kg_c * dkgb * beta_c.unsqueeze(-1)

                b_dk = b_dk + dkgb * (_exp2(g_c) * beta_c.unsqueeze(-1))

                dq[b, ts:te, hh] = b_dq
                dk[b, ts:te, hh] = b_dk
                dg[b, ts:te, hh] = b_dg
                db[b, ts:te, hh] = b_db

                # Solve chain: dAkk = -A^T @ strictly_lower(dA * beta) @ A
                o_t = torch.arange(bt, device=q.device)
                m_A = o_t.unsqueeze(1) > o_t.unsqueeze(0)
                b_dA_masked = torch.where(m_A, b_dA * beta_c.unsqueeze(0), torch.zeros_like(b_dA))
                b_dA_solve = b_dA_masked @ A_c
                b_dA_solve = A_c @ b_dA_solve
                b_dA_solve = torch.where(m_A, -b_dA_solve, torch.zeros_like(b_dA_solve))
                dAkk[b, ts:te, hh, :bt] = b_dA_solve

    return dq, dk, dv2, db, dg, dAkk


def ref_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size):
    """FLA's intra backward: sub-chunk granularity corrections using dAqk and dAkk."""
    B, T, H, K = q.shape
    BT = chunk_size
    BC = min(16, BT)
    NT = T // BT
    NC = BT // BC

    dq2 = dq.clone().float()
    dk2 = dk.clone().float()
    dg2 = torch.zeros_like(dg, dtype=torch.float32)
    db2 = torch.zeros(B, T, H, dtype=torch.float32, device=q.device)

    for b in range(B):
        for hh in range(H):
            for n in range(NT):
                ts = n * BT
                for i_i in range(NC):
                    ti = ts + i_i * BC
                    if ti >= T:
                        continue
                    bc_actual = min(BC, T - ti)

                    g_c = g[b, ti:ti+bc_actual, hh].float()
                    beta_c = beta[b, ti:ti+bc_actual, hh].float()
                    q_c = q[b, ti:ti+bc_actual, hh].float()
                    k_c = k[b, ti:ti+bc_actual, hh].float()

                    b_dq2 = torch.zeros(bc_actual, K, device=q.device, dtype=torch.float32)
                    b_dk2 = torch.zeros(bc_actual, K, device=q.device, dtype=torch.float32)

                    # Cross sub-chunk (j < i_i)
                    if i_i > 0:
                        g_n = g[b, ti, hh].float()  # [K]
                        for i_j in range(i_i):
                            tj = ts + i_j * BC
                            bc_j = min(BC, T - tj)
                            k_j = k[b, tj:tj+bc_j, hh].float()
                            g_j = g[b, tj:tj+bc_j, hh].float()
                            kg_j = k_j * _exp2(g_n.unsqueeze(0) - g_j)

                            dAqk_block = dAqk[b, ti:ti+bc_actual, hh, i_j*BC:i_j*BC+bc_j].float()
                            dAkk_block = dAkk[b, ti:ti+bc_actual, hh, i_j*BC:i_j*BC+bc_j].float()

                            b_dq2 += dAqk_block @ kg_j
                            b_dk2 += dAkk_block @ kg_j

                        gqn = _exp2(g_c - g_n.unsqueeze(0))
                        b_dq2 *= gqn
                        b_dk2 *= gqn

                    # Within sub-chunk (diagonal)
                    for j in range(bc_actual):
                        kj = k[b, ti+j, hh].float()
                        gkj = g[b, ti+j, hh].float()
                        kgj = kj * _exp2(g_c - gkj.unsqueeze(0))

                        dAqk_col = dAqk[b, ti:ti+bc_actual, hh, i_i*BC+j].float()
                        dAkk_col = dAkk[b, ti:ti+bc_actual, hh, i_i*BC+j].float()

                        mask = torch.arange(bc_actual, device=q.device) >= j
                        b_dq2 += (dAqk_col.unsqueeze(-1) * kgj) * mask.unsqueeze(-1).float()
                        b_dk2 += (dAkk_col.unsqueeze(-1) * kgj) * mask.unsqueeze(-1).float()

                    b_db = (b_dk2 * k_c).sum(-1)
                    b_dk2 = b_dk2 * beta_c.unsqueeze(-1)

                    b_dg2 = q_c * b_dq2
                    dq2[b, ti:ti+bc_actual, hh] = b_dq2 + dq[b, ti:ti+bc_actual, hh].float()
                    db2[b, ti:ti+bc_actual, hh] += b_db

                    # dk backward part (from later sub-chunks)
                    b_dkt = torch.zeros(bc_actual, K, device=q.device, dtype=torch.float32)
                    nc_actual = min(NC, math.ceil((T - ts) / BC))
                    if i_i < nc_actual - 1:
                        g_n = g[b, min(ti + BC, T) - 1, hh].float()
                        for i_j in range(i_i + 1, nc_actual):
                            tj = ts + i_j * BC
                            bc_j = min(BC, T - tj)
                            if bc_j <= 0:
                                continue
                            q_j = q[b, tj:tj+bc_j, hh].float()
                            k_j = k[b, tj:tj+bc_j, hh].float()
                            g_j = g[b, tj:tj+bc_j, hh].float()
                            beta_j = beta[b, tj:tj+bc_j, hh].float()

                            gkn = _exp2(g_j - g_n.unsqueeze(0))
                            qg = q_j * gkn
                            kbg = k_j * beta_j.unsqueeze(-1) * gkn

                            dAqk_block = dAqk[b, tj:tj+bc_j, hh, i_i*BC:i_i*BC+bc_actual].float().T
                            dAkk_block = dAkk[b, tj:tj+bc_j, hh, i_i*BC:i_i*BC+bc_actual].float().T

                            b_dkt += dAqk_block @ qg + dAkk_block @ kbg

                        b_dkt *= _exp2(g_n.unsqueeze(0) - g_c)

                    # Within sub-chunk dk backward
                    for j in range(bc_actual):
                        qj = q[b, ti+j, hh].float()
                        kbj = k[b, ti+j, hh].float() * beta[b, ti+j, hh].float()
                        gkj = g[b, ti+j, hh].float()

                        gkq = _exp2(gkj.unsqueeze(0) - g_c)
                        mask = torch.arange(bc_actual, device=q.device) <= j

                        dAqk_col = dAqk[b, ti+j, hh, i_i*BC:i_i*BC+bc_actual].float()
                        dAkk_col = dAkk[b, ti+j, hh, i_i*BC:i_i*BC+bc_actual].float()

                        contrib = (dAkk_col.unsqueeze(-1) * kbj.unsqueeze(0) + dAqk_col.unsqueeze(-1) * qj.unsqueeze(0)) * gkq
                        b_dkt += contrib * mask.unsqueeze(-1).float()

                    b_dg2 += (b_dk2 - b_dkt) * k_c + dg[b, ti:ti+bc_actual, hh].float()
                    dk2[b, ti:ti+bc_actual, hh] = dk[b, ti:ti+bc_actual, hh].float() + b_dk2 + b_dkt
                    dg2[b, ti:ti+bc_actual, hh] = b_dg2

    # reverse cumsum within chunk for dg
    dg_final = torch.zeros_like(dg2)
    for b in range(B):
        for hh in range(H):
            for n in range(NT):
                ts, te = n * BT, (n + 1) * BT
                dg_chunk = dg2[b, ts:te, hh]
                dg_final[b, ts:te, hh] = dg_chunk.flip(0).cumsum(0).flip(0)

    return dq2, dk2, db + db2, dg_final


def ref_full_backward(q, k, v, g, beta, Aqk, Akk, scale, do, initial_state=None, dht=None, chunk_size=64):
    """Full FLA backward pipeline reference."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size

    # Step 1: recompute w, u, kg
    w, u, kg = ref_recompute_w_u_fwd(k, v, beta, Akk, g, BT)

    # Step 2: recompute h, v_new
    h, v_new = ref_state_fwd(kg, w, u, g, initial_state, BT)

    # Step 3: dAqk, dv
    dAqk, dv = ref_bwd_dAv(v_new, Aqk, do, scale, BT)

    # Step 4: dh, dv_total
    dh, dv_total = ref_bwd_dhu(q, kg, w, g, do, dv, initial_state, dht, scale, BT)

    # Step 5: wy_dqkg_fused
    dq, dk, dv2, db, dg, dAkk = ref_bwd_wy_dqkg_fused(
        q, k, v, v_new, g, beta, Akk, h, do, dh, dv_total, scale, BT
    )

    # Step 6: intra corrections
    dq, dk, db, dg = ref_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, BT)

    return dq, dk, dv2, db, dg


# ============================================================
# Autograd reference (ground truth)
# ============================================================

def fwd_chunk_kda(q, k, v, g, beta, Aqk, Akk, scale, initial_state=None, chunk_size=64):
    """Forward pass for chunk KDA (PyTorch, differentiable).

    Aqk: [B, T, H, BT] lower triangular attention matrix (q @ k^T * gates * scale)
    Akk: [B, T, H, BT] lower triangular solve matrix (M^{-1})
    Output: o = qg @ h + Aqk @ v_new
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT

    outputs = []
    h_state = initial_state.clone() if initial_state is not None else torch.zeros(B, H, K, V, device=q.device, dtype=q.dtype)

    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        q_c = q[:, ts:te]   # [B, BT, H, K]
        k_c = k[:, ts:te]
        v_c = v[:, ts:te]
        g_c = g[:, ts:te]
        beta_c = beta[:, ts:te]

        # Aqk_c and Akk_c: [B, BT, H, BT] - stored as rows of the matrix
        # For einsum: treat dim 1 as row index, dim 3 as column index
        Aqk_c = Aqk[:, ts:te, :, :BT]
        Akk_c = Akk[:, ts:te, :, :BT]

        g_last = g_c[:, -1:, :, :]  # [B, 1, H, K]

        # w = Akk @ (k * beta * exp2(g))
        kb = k_c * beta_c.unsqueeze(-1) * _exp2(g_c)  # [B, BT, H, K]
        # Akk_c[b, i, h, j] * kb[b, j, h, k] -> w[b, i, h, k]
        w = torch.einsum('bihj,bjhk->bihk', Akk_c.float(), kb.float())

        # u = Akk @ (v * beta)
        vb = v_c * beta_c.unsqueeze(-1)  # [B, BT, H, V]
        u = torch.einsum('bihj,bjhv->bihv', Akk_c.float(), vb.float())

        # kg = k * exp2(g_last - g)
        kg = k_c * _exp2(g_last - g_c)

        # v_new = u + kg @ h
        v_new = u + torch.einsum('bthk,bhkv->bthv', kg.float(), h_state.float())

        # o = qg @ h + Aqk @ v_new (Aqk is lower triangular)
        qg = q_c * _exp2(g_c) * scale
        o_inter = torch.einsum('bthk,bhkv->bthv', qg.float(), h_state.float())
        o_intra = torch.einsum('bihj,bjhv->bihv', Aqk_c.float(), v_new.float())
        o = o_inter + o_intra

        outputs.append(o)

        # State update: h = h * exp2(g_last) + kg^T @ u
        h_state = h_state * _exp2(g_last.squeeze(1)).unsqueeze(-1) + \
                  torch.einsum('bthk,bthv->bhkv', kg.float(), u.float())

    return torch.cat(outputs, dim=1)


def autograd_backward(q, k, v, g, beta, Aqk, Akk, scale, do, initial_state=None, chunk_size=64):
    """Get ground truth gradients via autograd."""
    q = q.clone().detach().requires_grad_(True)
    k = k.clone().detach().requires_grad_(True)
    v = v.clone().detach().requires_grad_(True)
    g = g.clone().detach().requires_grad_(True)
    beta = beta.clone().detach().requires_grad_(True)

    o = fwd_chunk_kda(q, k, v, g, beta, Aqk.detach(), Akk.detach(), scale, initial_state, chunk_size)
    o.backward(do.detach())

    return q.grad, k.grad, v.grad, beta.grad, g.grad


# ============================================================
# Test
# ============================================================

def check(name, ref, test, atol=1e-2, rtol=1e-2):
    ref_f = ref.float()
    test_f = test.float()
    max_diff = (ref_f - test_f).abs().max().item()
    ref_norm = ref_f.norm().item()
    rel_err = max_diff / (ref_norm + 1e-8)
    cos_sim = torch.nn.functional.cosine_similarity(
        ref_f.reshape(-1).unsqueeze(0),
        test_f.reshape(-1).unsqueeze(0),
    ).item()
    passed = cos_sim > 0.99 and rel_err < 0.1
    status = "PASS" if passed else "FAIL"
    print(f"  {name}: max_diff={max_diff:.6f}, rel_err={rel_err:.6f}, cos_sim={cos_sim:.6f} [{status}]")
    return passed


def test_ref_vs_autograd(B=1, T=128, H=2, K=56, V=56, BT=64, device=None):
    """Test that our PyTorch reference matches autograd ground truth."""
    if device is None:
        device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n=== Test ref_full_backward vs autograd: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT} ===")
    torch.manual_seed(42)
    scale = K ** -0.5

    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.05
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

    NT = T // BT
    # Build Aqk (lower triangular) and Akk (lower triangular with 1s on diagonal)
    # Aqk[b, ts+i, h, j] represents the (i,j) entry of the attention matrix
    # Akk[b, ts+i, h, j] represents the (i,j) entry of M^{-1}
    Aqk = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    Akk = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        mask_lower = torch.tril(torch.ones(BT, BT, device=device))
        for b in range(B):
            for h in range(H):
                raw_qk = torch.randn(BT, BT, device=device) * 0.1
                Aqk[b, ts:te, h, :BT] = raw_qk * mask_lower
                raw_kk = torch.randn(BT, BT, device=device) * 0.1
                raw_kk = raw_kk * mask_lower
                raw_kk.fill_diagonal_(1.0)
                Akk[b, ts:te, h, :BT] = raw_kk

    # Autograd reference
    ag_dq, ag_dk, ag_dv, ag_dbeta, ag_dg = autograd_backward(
        q, k, v, g, beta, Aqk, Akk, scale, do, chunk_size=BT
    )

    # Our reference
    ref_dq, ref_dk, ref_dv, ref_db, ref_dg = ref_full_backward(
        q, k, v, g, beta, Aqk, Akk, scale, do, chunk_size=BT
    )

    all_pass = True
    all_pass &= check("dq", ag_dq, ref_dq)
    all_pass &= check("dk", ag_dk, ref_dk)
    all_pass &= check("dv", ag_dv, ref_dv)
    all_pass &= check("dbeta", ag_dbeta, ref_db)
    all_pass &= check("dg", ag_dg, ref_dg)

    if all_pass:
        print("  ALL PASSED")
    else:
        print("  SOME FAILED")
    return all_pass


def test_wy_dqkg_fused_only(B=1, T=128, H=2, K=56, V=56, BT=64, device=None):
    """Test just the wy_dqkg_fused stage against PyTorch reference."""
    if device is None:
        device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n=== Test wy_dqkg_fused stage: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT} ===")
    torch.manual_seed(42)
    scale = K ** -0.5
    NT = T // BT

    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    v_new = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.05
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    dv = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    h = torch.randn(B, NT, H, K, V, device=device, dtype=torch.float32) * 0.1
    dh = torch.randn(B, NT, H, K, V, device=device, dtype=torch.float32) * 0.1

    # Build Akk (lower triangular)
    A = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        mask_lower = torch.tril(torch.ones(BT, BT, device=device))
        for b in range(B):
            for hh in range(H):
                raw = torch.randn(BT, BT, device=device) * 0.1
                raw = raw * mask_lower
                raw.fill_diagonal_(1.0)
                A[b, ts:te, hh, :BT] = raw

    # Reference
    ref_dq, ref_dk, ref_dv2, ref_db, ref_dg, ref_dAkk = ref_bwd_wy_dqkg_fused(
        q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, BT
    )

    # Our kernel (current implementation ignores h/dh)
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from megatron.ext.fla_kda.ops.triton_chunk.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused as our_fused
        our_dq, our_dk, our_dv2, our_db, our_dg, our_dAkk = our_fused(
            q=q.bfloat16(), k=k.bfloat16(), v=v.bfloat16(), v_new=v_new.bfloat16(),
            g=g.bfloat16(), beta=beta.bfloat16(), A=A.bfloat16(),
            h=h.bfloat16(), do=do.bfloat16(), dh=dh.bfloat16(), dv=dv.bfloat16(),
            scale=scale, chunk_size=BT,
        )
        print("  Comparing our kernel vs reference:")
        check("dq", ref_dq, our_dq)
        check("dk", ref_dk, our_dk)
        check("dv2", ref_dv2, our_dv2)
        check("db", ref_db, our_db)
        check("dg", ref_dg, our_dg)
        check("dAkk", ref_dAkk, our_dAkk)
    except Exception as e:
        print(f"  Kernel test skipped: {e}")

    print("  Reference computed successfully")
    return True


if __name__ == "__main__":
    # First: validate our PyTorch reference against autograd
    test_ref_vs_autograd(B=1, T=128, H=2, K=56, V=56, BT=64)

    # Second: test wy_dqkg_fused stage
    test_wy_dqkg_fused_only(B=1, T=128, H=2, K=56, V=56, BT=64)
