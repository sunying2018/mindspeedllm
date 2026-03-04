"""Correctness test for chunk_kda_bwd_kernel_wy_dqkg_fused_v2.

Compares the fused Triton kernel against a PyTorch reference that
implements the exact same math as FLA's chunk_kda_bwd_kernel_wy_dqkg_fused.
"""
import os
import sys
import torch
import math

# Direct import to avoid __init__.py chain
_bwd_dir = os.path.join(os.path.dirname(__file__), "..",
                        "megatron", "ext", "fla_kda", "ops", "triton_chunk", "backward")
sys.path.insert(0, _bwd_dir)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "bwd_wy_dqkg_fused_v2",
    os.path.join(_bwd_dir, "bwd_wy_dqkg_fused_v2.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
chunk_kda_bwd_wy_dqkg_fused_v2 = _mod.chunk_kda_bwd_wy_dqkg_fused_v2


def _exp2(x: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, x)


def ref_wy_dqkg_fused(
    q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, chunk_size,
):
    """PyTorch reference matching FLA's chunk_kda_bwd_kernel_wy_dqkg_fused exactly."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT

    q = q.float()
    k = k.float()
    v = v.float()
    v_new = v_new.float()
    g = g.float()
    beta = beta.float()
    A = A.float()
    do = do.float()
    dv = dv.float()
    h = h.float()
    dh = dh.float()

    dq_out = torch.zeros_like(q)
    dk_out = torch.zeros_like(k)
    dg_out = torch.zeros_like(g)
    db_out = torch.zeros(B, T, H, device=q.device, dtype=torch.float32)
    dv2_out = torch.zeros_like(v)
    dA_out = torch.zeros(B, T, H, BT, device=q.device, dtype=torch.float32)

    for b_idx in range(B):
        for h_idx in range(H):
            for t_idx in range(NT):
                t_start = t_idx * BT
                t_end = min(t_start + BT, T)
                actual_bt = t_end - t_start

                # Slice this chunk
                q_c = q[b_idx, t_start:t_end, h_idx, :]       # [BT, K]
                k_c = k[b_idx, t_start:t_end, h_idx, :]       # [BT, K]
                v_c = v[b_idx, t_start:t_end, h_idx, :]       # [BT, V]
                vn_c = v_new[b_idx, t_start:t_end, h_idx, :]  # [BT, V]
                g_c = g[b_idx, t_start:t_end, h_idx, :]       # [BT, K]
                beta_c = beta[b_idx, t_start:t_end, h_idx]    # [BT]
                A_c = A[b_idx, t_start:t_end, h_idx, :actual_bt]  # [BT, BT]
                do_c = do[b_idx, t_start:t_end, h_idx, :]     # [BT, V]
                dv_c = dv[b_idx, t_start:t_end, h_idx, :]     # [BT, V]
                h_c = h[b_idx, t_idx, h_idx, :, :]            # [K, V]
                dh_c = dh[b_idx, t_idx, h_idx, :, :]          # [K, V]

                g_last = g_c[-1, :]  # [K]

                # Inter-chunk contributions via h/dh
                # dq = do @ h^T * exp2(g) * scale  [BT, K]
                # dk = v_new @ dh^T * exp2(g_last - g)  [BT, K]
                # dw = dv @ h^T  [BT, K]
                # dgk = sum(h * dh, dim=0)  [K]
                dq_c = (do_c @ h_c.T) * _exp2(g_c) * scale
                dk_c = (vn_c @ dh_c.T) * _exp2(g_last.unsqueeze(0) - g_c)
                dw_c = dv_c @ h_c.T  # [BT, K]
                dgk = (h_c * dh_c).sum(dim=0) * _exp2(g_last)  # [K]

                # kg = k * exp2(g)  [BT, K]
                kg_c = k_c * _exp2(g_c)

                # wu backward
                dw_neg = -dw_c  # [BT, K]
                # dA += dw_neg @ kg^T  [BT, BT]
                b_dA = dw_neg @ kg_c.T
                # dA += dv @ v^T  (from dv2/db path)
                b_dA += dv_c @ v_c.T

                # dkgb = A @ dw_neg  [BT, K]
                dkgb = A_c @ dw_neg
                # db += sum(dkgb * kg, dim=-1) + sum((A @ dv) * v, dim=-1)
                dvb = A_c @ dv_c  # [BT, V]
                db_c = (dkgb * kg_c).sum(dim=-1) + (dvb * v_c).sum(dim=-1)

                # dv2 = (A @ dv) * beta
                dv2_c = dvb * beta_c.unsqueeze(-1)

                # dg
                kdk = k_c * dk_c
                dgk += kdk.sum(dim=0)
                last_mask = torch.zeros(actual_bt, 1, device=q.device)
                last_mask[-1, 0] = 1.0
                dg_c = q_c * dq_c - kdk + last_mask * dgk.unsqueeze(0) + kg_c * dkgb * beta_c.unsqueeze(-1)

                # dk += dkgb * exp2(g) * beta
                dk_c = dk_c + dkgb * (_exp2(g_c) * beta_c.unsqueeze(-1))

                # Store
                dq_out[b_idx, t_start:t_end, h_idx, :] = dq_c
                dk_out[b_idx, t_start:t_end, h_idx, :] = dk_c
                dg_out[b_idx, t_start:t_end, h_idx, :] = dg_c
                db_out[b_idx, t_start:t_end, h_idx] = db_c
                dv2_out[b_idx, t_start:t_end, h_idx, :] = dv2_c

                # Solve-chain: dAkk = -A^T @ strictly_lower(dA * beta) @ A
                o_t = torch.arange(actual_bt, device=q.device)
                m_A = (o_t.unsqueeze(1) > o_t.unsqueeze(0))  # strictly lower
                b_dA_masked = torch.where(m_A, b_dA * beta_c.unsqueeze(0), torch.zeros_like(b_dA))
                b_dA_solve = b_dA_masked @ A_c
                b_dA_solve = A_c @ b_dA_solve
                b_dA_solve = torch.where(m_A, -b_dA_solve, torch.zeros_like(b_dA_solve))
                dA_out[b_idx, t_start:t_end, h_idx, :actual_bt] = b_dA_solve

    return dq_out, dk_out, dv2_out, db_out, dg_out, dA_out


def test_fused_v2(B=2, T=128, H=4, K=56, V=56, BT=64, dtype=torch.bfloat16, device=None):
    if device is None:
        device = "npu" if torch.npu.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Testing wy_dqkg_fused_v2: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT}, dtype={dtype}, device={device}")

    torch.manual_seed(42)
    scale = K ** -0.5
    NT = T // BT

    # Generate inputs
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    v_new = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1  # small gate values
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype)
    dv = torch.randn(B, T, H, V, device=device, dtype=dtype)
    h = torch.randn(B, NT, H, K, V, device=device, dtype=dtype) * 0.1
    dh = torch.randn(B, NT, H, K, V, device=device, dtype=dtype) * 0.1

    # A should be lower triangular (Akk_inv)
    A_raw = torch.randn(B, T, H, BT, device=device, dtype=dtype) * 0.1
    # Make it lower triangular per chunk
    A = A_raw.clone()
    for n in range(NT):
        t_s = n * BT
        t_e = t_s + BT
        mask = torch.tril(torch.ones(BT, BT, device=device))
        for b_idx in range(B):
            for h_idx in range(H):
                A[b_idx, t_s:t_e, h_idx, :] *= mask

    # Reference
    ref_dq, ref_dk, ref_dv2, ref_db, ref_dg, ref_dA = ref_wy_dqkg_fused(
        q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, BT,
    )

    # Triton kernel
    tri_dq, tri_dk, tri_dv2, tri_db, tri_dg, tri_dA = chunk_kda_bwd_wy_dqkg_fused_v2(
        q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A,
        h=h, do=do, dh=dh, dv=dv,
        scale=scale, chunk_size=BT,
    )

    # Compare
    def check(name, ref, tri, atol=1e-2, rtol=1e-2):
        ref_f = ref.float()
        tri_f = tri.float()
        max_diff = (ref_f - tri_f).abs().max().item()
        ref_norm = ref_f.norm().item()
        rel_err = max_diff / (ref_norm + 1e-8)
        cos_sim = torch.nn.functional.cosine_similarity(
            ref_f.reshape(-1).unsqueeze(0),
            tri_f.reshape(-1).unsqueeze(0),
        ).item()
        passed = cos_sim > 0.99 and rel_err < 0.05
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: max_diff={max_diff:.6f}, rel_err={rel_err:.6f}, cos_sim={cos_sim:.6f} [{status}]")
        return passed

    all_pass = True
    all_pass &= check("dq", ref_dq, tri_dq)
    all_pass &= check("dk", ref_dk, tri_dk)
    all_pass &= check("dv2", ref_dv2, tri_dv2)
    all_pass &= check("db", ref_db, tri_db)
    all_pass &= check("dg", ref_dg, tri_dg)
    all_pass &= check("dA", ref_dA, tri_dA)

    if all_pass:
        print("ALL PASSED")
    else:
        print("SOME FAILED")
    return all_pass


if __name__ == "__main__":
    # Test with training-relevant shapes
    test_fused_v2(B=2, T=128, H=4, K=56, V=56, BT=64)
    print()
    # Test with power-of-2 K
    test_fused_v2(B=1, T=64, H=2, K=64, V=64, BT=64)
    print()
    # Test with larger T
    test_fused_v2(B=1, T=256, H=2, K=56, V=56, BT=64)
