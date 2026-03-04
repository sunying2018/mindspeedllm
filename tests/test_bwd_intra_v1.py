"""Test bwd_intra_v1 against PyTorch reference matching FLA's chunk_kda_bwd_kernel_intra."""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _exp2(x):
    return torch.pow(2.0, x)


def ref_bwd_intra(q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, chunk_size=64, sub_chunk_size=16):
    """PyTorch reference matching FLA's chunk_kda_bwd_kernel_intra exactly.

    This is a direct loop-based translation of the Triton kernel.
    """
    B, T, H, K = q.shape
    BT = chunk_size
    BC = sub_chunk_size
    NT = T // BT
    NC = BT // BC

    q, k, g = q.float(), k.float(), g.float()
    beta = beta.float()
    dAqk, dAkk = dAqk.float(), dAkk.float()
    dq_in, dk_in = dq.float(), dk.float()
    db_in, dg_in = db.float(), dg.float()

    dq2 = torch.empty_like(dq_in)
    dk2 = torch.empty_like(dk_in)
    dg2 = torch.empty_like(dg_in)
    # db2: FLA uses NK accumulation buffers, we just accumulate directly
    db2 = torch.zeros_like(db_in)

    for b in range(B):
        for h in range(H):
            for t_idx in range(NT):
                for i_i in range(NC):
                    ti = t_idx * BT + i_i * BC
                    ti_end = min(ti + BC, T)
                    bc = ti_end - ti

                    g_block = g[b, ti:ti_end, h, :]   # [bc, K]
                    beta_block = beta[b, ti:ti_end, h]  # [bc]
                    q_block = q[b, ti:ti_end, h, :]
                    k_block = k[b, ti:ti_end, h, :]

                    b_dq2 = torch.zeros(bc, K, device=q.device, dtype=torch.float32)
                    b_dk2 = torch.zeros(bc, K, device=q.device, dtype=torch.float32)

                    # Phase A: forward from earlier sub-chunks
                    if i_i > 0:
                        g_n = g[b, ti, h, :]  # [K]
                        for i_j in range(i_i):
                            tj = t_idx * BT + i_j * BC
                            tj_end = min(tj + BC, T)
                            bc_j = tj_end - tj

                            k_j = k[b, tj:tj_end, h, :]
                            g_j = g[b, tj:tj_end, h, :]
                            kg_j = k_j * _exp2(g_n.unsqueeze(0) - g_j)

                            dAqk_block = dAqk[b, ti:ti_end, h, i_j*BC:i_j*BC+bc_j]
                            dAkk_block = dAkk[b, ti:ti_end, h, i_j*BC:i_j*BC+bc_j]

                            b_dq2 += dAqk_block @ kg_j
                            b_dk2 += dAkk_block @ kg_j

                        b_dq2 *= _exp2(g_block - g_n.unsqueeze(0))
                        b_dk2 *= _exp2(g_block - g_n.unsqueeze(0))

                    # Phase A2: diagonal block
                    for j in range(min(BC, T - t_idx * BT - i_i * BC)):
                        tj_abs = ti + j
                        dAqk_col = dAqk[b, ti:ti_end, h, i_i * BC + j]
                        dAkk_col = dAkk[b, ti:ti_end, h, i_i * BC + j]
                        k_j = k[b, tj_abs, h, :]
                        g_j = g[b, tj_abs, h, :]
                        kg_j = k_j.unsqueeze(0) * _exp2(g_block - g_j.unsqueeze(0))
                        mask = torch.arange(bc, device=q.device) >= j
                        b_dq2 += torch.where(mask.unsqueeze(-1), dAqk_col.unsqueeze(-1) * kg_j, torch.zeros_like(kg_j))
                        b_dk2 += torch.where(mask.unsqueeze(-1), dAkk_col.unsqueeze(-1) * kg_j, torch.zeros_like(kg_j))

                    # db from dk2 (before beta)
                    b_db = (b_dk2 * k_block).sum(-1)
                    b_dk2_beta = b_dk2 * beta_block.unsqueeze(-1)

                    # Store dq2 = b_dq2 + dq_in
                    dq2[b, ti:ti_end, h, :] = b_dq2 + dq_in[b, ti:ti_end, h, :]
                    db2[b, ti:ti_end, h] = b_db

                    # Phase B: backward from later sub-chunks
                    b_dkt = torch.zeros(bc, K, device=q.device, dtype=torch.float32)

                    NC_actual = min(NC, (T - t_idx * BT + BC - 1) // BC)
                    if i_i < NC_actual - 1:
                        g_n_end = g[b, min(ti_end, T) - 1, h, :]  # [K]
                        for i_j in range(i_i + 1, NC_actual):
                            tj = t_idx * BT + i_j * BC
                            tj_end = min(tj + BC, T)
                            bc_j = tj_end - tj

                            q_j = q[b, tj:tj_end, h, :]
                            k_j = k[b, tj:tj_end, h, :]
                            g_j = g[b, tj:tj_end, h, :]
                            beta_j = beta[b, tj:tj_end, h]

                            gkn = _exp2(g_j - g_n_end.unsqueeze(0))
                            qg = q_j * gkn
                            kbg = k_j * beta_j.unsqueeze(-1) * gkn

                            # Transposed access: dAqk[row=j_tokens, col=i_i_tokens]
                            dAqk_block = dAqk[b, tj:tj_end, h, i_i*BC:i_i*BC+bc]  # [bc_j, bc]
                            dAkk_block = dAkk[b, tj:tj_end, h, i_i*BC:i_i*BC+bc]

                            b_dkt += dAqk_block.T @ qg + dAkk_block.T @ kbg

                        b_dkt *= _exp2(g_n_end.unsqueeze(0) - g_block)

                    # Phase B2: diagonal block backward
                    for j in range(min(BC, T - t_idx * BT - i_i * BC)):
                        tj_abs = ti + j
                        # FLA: o_dA = i_ti * H*BT + i_i * BC + o_i
                        # b_dAqk = tl.load(dAqk + o_dA + j * H*BT)
                        # This is dAqk[row=ti+j, col=i_i*BC+o_i]
                        dAqk_row = dAqk[b, tj_abs, h, i_i*BC:i_i*BC+bc]  # [bc]
                        dAkk_row = dAkk[b, tj_abs, h, i_i*BC:i_i*BC+bc]

                        q_j = q[b, tj_abs, h, :]
                        k_j = k[b, tj_abs, h, :]
                        g_j = g[b, tj_abs, h, :]
                        beta_j = beta[b, tj_abs, h]

                        gkq = _exp2(g_j.unsqueeze(0) - g_block)
                        kb_j = k_j * beta_j

                        mask = torch.arange(bc, device=q.device) <= j
                        contrib = (dAkk_row.unsqueeze(-1) * kb_j.unsqueeze(0) + \
                                   dAqk_row.unsqueeze(-1) * q_j.unsqueeze(0)) * gkq
                        b_dkt += torch.where(mask.unsqueeze(-1), contrib, torch.zeros_like(contrib))

                    # Combine
                    # dg2 = q*dq2 + (dk2_beta - dkt)*k + dg_in
                    b_dg2 = q_block * b_dq2 + (b_dk2_beta - b_dkt) * k_block + dg_in[b, ti:ti_end, h, :]
                    dg2[b, ti:ti_end, h, :] = b_dg2

                    # dk_final = dk_in + dk2_beta + dkt
                    dk2[b, ti:ti_end, h, :] = dk_in[b, ti:ti_end, h, :] + b_dk2_beta + b_dkt

    # db_out = db_in + db2
    db_out = db_in + db2

    # dg_out = reverse_cumsum(dg2, chunk_size)
    dg2_ch = dg2.view(B, NT, BT, H, K)
    dg_out = dg2_ch.flip(2).cumsum(2).flip(2).view(B, T, H, K)

    return dq2, dk2, db_out, dg_out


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


def test(B=2, T=128, H=4, K=56, BT=64, BC=16, device=None):
    if device is None:
        device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nTest bwd_intra_v1: B={B}, T={T}, H={H}, K={K}, BT={BT}, BC={BC}, device={device}")
    torch.manual_seed(42)

    q = torch.randn(B, T, H, K, device=device) * 0.1
    k = torch.randn(B, T, H, K, device=device) * 0.1
    g = torch.randn(B, T, H, K, device=device) * 0.05
    beta = torch.randn(B, T, H, device=device) * 0.1

    # dAqk, dAkk: [B, T, H, BT] — lower triangular within each chunk
    dAqk = torch.zeros(B, T, H, BT, device=device)
    dAkk = torch.zeros(B, T, H, BT, device=device)
    NT = T // BT
    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        mask = torch.tril(torch.ones(BT, BT, device=device))
        for b in range(B):
            for h in range(H):
                dAqk[b, ts:te, h, :BT] = torch.randn(BT, BT, device=device) * 0.1 * mask
                dAkk[b, ts:te, h, :BT] = torch.randn(BT, BT, device=device) * 0.1 * mask

    # Input gradients from wy_dqkg_fused
    dq = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    dk = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    db = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1
    dg = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1

    # Reference
    ref_dq, ref_dk, ref_db, ref_dg = ref_bwd_intra(
        q, k, g, beta, dAqk, dAkk, dq, dk, db, dg,
        chunk_size=BT, sub_chunk_size=BC,
    )

    # Our implementation
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "bwd_intra_v1",
        os.path.join(os.path.dirname(__file__), '..', 'megatron', 'ext', 'fla_kda',
                     'ops', 'triton_chunk', 'backward', 'bwd_intra_v1.py'),
    )
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    chunk_kda_bwd_intra_v1 = _mod.chunk_kda_bwd_intra_v1

    our_dq, our_dk, our_db, our_dg = chunk_kda_bwd_intra_v1(
        q=q, k=k, g=g, beta=beta,
        dAqk=dAqk, dAkk=dAkk,
        dq=dq, dk=dk, db=db, dg=dg,
        chunk_size=BT, sub_chunk_size=BC,
    )

    all_pass = True
    all_pass &= check("dq", ref_dq, our_dq)
    all_pass &= check("dk", ref_dk, our_dk)
    all_pass &= check("db", ref_db, our_db)
    all_pass &= check("dg", ref_dg, our_dg)

    if all_pass:
        print("  ALL PASSED")
    else:
        print("  SOME FAILED")
    return all_pass


if __name__ == "__main__":
    ok = True
    ok &= test(B=2, T=128, H=4, K=56, BT=64, BC=16)
    ok &= test(B=1, T=64, H=2, K=64, BT=64, BC=16)
    ok &= test(B=1, T=256, H=2, K=56, BT=64, BC=16)
    if ok:
        print("\n=== ALL TESTS PASSED ===")
    else:
        print("\n=== SOME TESTS FAILED ===")
