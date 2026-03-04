"""Test wy_dqkg_fused_v3 against PyTorch reference matching FLA's kernel."""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _exp2(x):
    return torch.pow(2.0, x)


def ref_wy_dqkg_fused(q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, chunk_size):
    """PyTorch reference matching FLA's chunk_kda_bwd_kernel_wy_dqkg_fused exactly."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT

    q, k, v, v_new = q.float(), k.float(), v.float(), v_new.float()
    g, beta, A = g.float(), beta.float(), A.float()
    do, dv, h, dh = do.float(), dv.float(), h.float(), dh.float()

    dq_out = torch.zeros_like(q)
    dk_out = torch.zeros_like(k)
    dg_out = torch.zeros_like(g)
    db_out = torch.zeros(B, T, H, device=q.device, dtype=torch.float32)
    dv2_out = torch.zeros_like(v)
    dA_out = torch.zeros(B, T, H, BT, device=q.device, dtype=torch.float32)

    for b in range(B):
        for hh in range(H):
            for t_idx in range(NT):
                ts, te = t_idx * BT, (t_idx + 1) * BT

                q_c = q[b, ts:te, hh]
                k_c = k[b, ts:te, hh]
                v_c = v[b, ts:te, hh]
                vn_c = v_new[b, ts:te, hh]
                g_c = g[b, ts:te, hh]
                beta_c = beta[b, ts:te, hh]
                A_c = A[b, ts:te, hh, :BT]
                do_c = do[b, ts:te, hh]
                dv_c = dv[b, ts:te, hh]
                h_c = h[b, t_idx, hh]
                dh_c = dh[b, t_idx, hh]

                g_last = g_c[-1]

                # Inter-chunk
                dq_c = (do_c @ h_c.T) * _exp2(g_c) * scale
                dk_c = (vn_c @ dh_c.T) * _exp2(g_last.unsqueeze(0) - g_c)
                dw_c = dv_c @ h_c.T
                dgk = (h_c * dh_c).sum(-1) * _exp2(g_last)  # sum over V -> [K]

                kg_c = k_c * _exp2(g_c)

                # wu backward
                dw_neg = -dw_c
                b_dA = dw_neg @ kg_c.T + dv_c @ v_c.T

                dkgb = A_c @ dw_neg
                dvb = A_c @ dv_c
                db_c = (dkgb * kg_c).sum(-1) + (dvb * v_c).sum(-1)
                dv2_c = dvb * beta_c.unsqueeze(-1)

                # dg
                kdk = k_c * dk_c
                dgk = dgk + kdk.sum(0)
                last_mask = torch.zeros_like(k_c[:, :1])
                last_mask[-1] = 1.0
                dg_c = q_c * dq_c - kdk + last_mask * dgk.unsqueeze(0) + \
                       kg_c * dkgb * beta_c.unsqueeze(-1)

                dk_c = dk_c + dkgb * (_exp2(g_c) * beta_c.unsqueeze(-1))

                # Solve chain
                o_t = torch.arange(BT, device=q.device)
                m_A = o_t.unsqueeze(1) > o_t.unsqueeze(0)
                b_dA_masked = torch.where(m_A, b_dA * beta_c.unsqueeze(0), torch.zeros_like(b_dA))
                b_dA_solve = b_dA_masked @ A_c
                b_dA_solve = A_c @ b_dA_solve
                b_dA_solve = torch.where(m_A, -b_dA_solve, torch.zeros_like(b_dA_solve))

                dq_out[b, ts:te, hh] = dq_c
                dk_out[b, ts:te, hh] = dk_c
                dg_out[b, ts:te, hh] = dg_c
                db_out[b, ts:te, hh] = db_c
                dv2_out[b, ts:te, hh] = dv2_c
                dA_out[b, ts:te, hh, :BT] = b_dA_solve

    return dq_out, dk_out, dv2_out, db_out, dg_out, dA_out


def check(name, ref, test, atol=1e-2, rtol=1e-2):
    ref_f, test_f = ref.float(), test.float()
    max_diff = (ref_f - test_f).abs().max().item()
    ref_norm = ref_f.norm().item()
    rel_err = max_diff / (ref_norm + 1e-8)
    cos_sim = torch.nn.functional.cosine_similarity(
        ref_f.reshape(-1).unsqueeze(0),
        test_f.reshape(-1).unsqueeze(0),
    ).item()
    passed = cos_sim > 0.999 and rel_err < 0.01
    status = "PASS" if passed else "FAIL"
    print(f"  {name}: max_diff={max_diff:.8f}, rel_err={rel_err:.8f}, cos_sim={cos_sim:.8f} [{status}]")
    return passed


def test(B=2, T=128, H=4, K=56, V=56, BT=64, device=None):
    if device is None:
        device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nTest wy_dqkg_fused_v3: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT}, device={device}")
    torch.manual_seed(42)
    scale = K ** -0.5
    NT = T // BT

    q = torch.randn(B, T, H, K, device=device) * 0.1
    k = torch.randn(B, T, H, K, device=device) * 0.1
    v = torch.randn(B, T, H, V, device=device) * 0.1
    v_new = torch.randn(B, T, H, V, device=device) * 0.1
    g = torch.randn(B, T, H, K, device=device) * 0.05
    beta = torch.randn(B, T, H, device=device) * 0.1
    do = torch.randn(B, T, H, V, device=device) * 0.1
    dv = torch.randn(B, T, H, V, device=device) * 0.1
    h = torch.randn(B, NT, H, K, V, device=device) * 0.1
    dh = torch.randn(B, NT, H, K, V, device=device) * 0.1

    # Build lower triangular A with 1s on diagonal
    A = torch.zeros(B, T, H, BT, device=device)
    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        mask = torch.tril(torch.ones(BT, BT, device=device))
        for b in range(B):
            for hh in range(H):
                raw = torch.randn(BT, BT, device=device) * 0.1
                raw = raw * mask
                raw.fill_diagonal_(1.0)
                A[b, ts:te, hh, :] = raw

    # Reference
    ref_dq, ref_dk, ref_dv2, ref_db, ref_dg, ref_dA = ref_wy_dqkg_fused(
        q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, BT
    )

    # Our implementation
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "wy_dqkg_fused_v3",
        os.path.join(os.path.dirname(__file__), '..', 'megatron', 'ext', 'fla_kda',
                     'ops', 'triton_chunk', 'backward', 'wy_dqkg_fused_v3.py'),
    )
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    chunk_kda_bwd_wy_dqkg_fused_v3 = _mod.chunk_kda_bwd_wy_dqkg_fused_v3

    our_dq, our_dk, our_dv2, our_db, our_dg, our_dA = chunk_kda_bwd_wy_dqkg_fused_v3(
        q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A,
        h=h, do=do, dh=dh, dv=dv, scale=scale, chunk_size=BT,
    )

    all_pass = True
    all_pass &= check("dq", ref_dq, our_dq)
    all_pass &= check("dk", ref_dk, our_dk)
    all_pass &= check("dv2", ref_dv2, our_dv2)
    all_pass &= check("db", ref_db, our_db)
    all_pass &= check("dg", ref_dg, our_dg)
    all_pass &= check("dAkk", ref_dA, our_dA)

    if all_pass:
        print("  ALL PASSED")
    else:
        print("  SOME FAILED")
    return all_pass


if __name__ == "__main__":
    test(B=2, T=128, H=4, K=56, V=56, BT=64)
    test(B=1, T=64, H=2, K=64, V=64, BT=64)
    test(B=1, T=256, H=2, K=56, V=56, BT=64)
