"""End-to-end test: FLA-style backward pipeline v2 vs autograd."""
import os
import sys
import math
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def chunk_local_cumsum_ref(g, chunk_size):
    B, T, H, K = g.shape
    BT = chunk_size
    NT = T // BT
    return g.view(B, NT, BT, H, K).cumsum(2).view(B, T, H, K)


def forward_ref(q, k, v, g, beta, scale, chunk_size, initial_state=None):
    """Reference forward using exp() (natural log base), matching state_fwd_cache."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    NT = T // BT
    max_exp = 50.0

    g_cumsum = chunk_local_cumsum_ref(g.float(), BT)

    q_f, k_f, beta_f = q.float(), k.float(), beta.float()

    # Compute Aqk and Akk_inv per chunk
    Aqk_5d = torch.zeros(B, H, NT, BT, BT, device=q.device, dtype=torch.float32)
    Akk_inv_5d = torch.zeros(B, H, NT, BT, BT, device=q.device, dtype=torch.float32)

    for b in range(B):
        for h in range(H):
            for n in range(NT):
                ts, te = n * BT, (n + 1) * BT
                q_c = q_f[b, ts:te, h]
                k_c = k_f[b, ts:te, h]
                g_c = g_cumsum[b, ts:te, h]
                b_c = beta_f[b, ts:te, h]

                # Aqk[i,j] = scale * sum_k(q[i,k]*k[j,k]*exp(g[i,k]-g[j,k])) for j<=i
                for i in range(BT):
                    for j in range(i + 1):
                        diff = torch.clamp(g_c[i] - g_c[j], min=-max_exp, max=max_exp)
                        Aqk_5d[b, h, n, i, j] = scale * (q_c[i] * k_c[j] * torch.exp(diff)).sum()

                # Akk[i,j] = beta[i] * sum_k(k[i,k]*k[j,k]*exp(g[i,k]-g[j,k])) for j<i
                Akk = torch.zeros(BT, BT, device=q.device, dtype=torch.float32)
                for i in range(BT):
                    for j in range(i):
                        diff = torch.clamp(g_c[i] - g_c[j], min=-max_exp, max=max_exp)
                        Akk[i, j] = b_c[i] * (k_c[i] * k_c[j] * torch.exp(diff)).sum()

                I = torch.eye(BT, device=q.device, dtype=torch.float32)
                Akk_inv = torch.linalg.solve_triangular(I - Akk, I, upper=False)
                Akk_inv_5d[b, h, n, :, :] = Akk_inv

    # w, u
    k5 = k_f.view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
    v5 = v.float().view(B, NT, BT, H, V).permute(0, 3, 1, 2, 4)
    b5 = beta_f.view(B, NT, BT, H).permute(0, 3, 1, 2)
    g5 = torch.clamp(g_cumsum.view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4), min=-max_exp, max=max_exp)

    rhs_w = k5 * torch.exp(g5) * b5.unsqueeze(-1)
    rhs_u = v5 * b5.unsqueeze(-1)
    w5 = torch.matmul(Akk_inv_5d, rhs_w)
    u5 = torch.matmul(Akk_inv_5d, rhs_u)

    # State recurrence
    g_last = g5[:, :, :, -1, :]
    gdiff = torch.clamp(g_last.unsqueeze(-2) - g5, min=-max_exp, max=max_exp)
    kg5 = torch.exp(gdiff) * k5

    S = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
    if initial_state is not None:
        S = S + initial_state.float()

    h_all = []
    v_new_all = []
    for n in range(NT):
        h_all.append(S.clone())
        v_new_n = u5[:, :, n] - torch.matmul(w5[:, :, n], S)
        v_new_all.append(v_new_n)
        S = S * torch.exp(g_last[:, :, n]).unsqueeze(-1) + \
            torch.matmul(kg5[:, :, n].transpose(-1, -2), v_new_n)

    v_new_5d = torch.stack(v_new_all, dim=2)
    v_new_bt = v_new_5d.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)

    # Output
    q5 = q_f.view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
    h_stack = torch.stack(h_all, dim=2)
    qg5 = q5 * torch.exp(g5) * scale
    o_inter = torch.matmul(qg5, h_stack)
    o_intra = torch.matmul(Aqk_5d, v_new_5d)
    o = (o_inter + o_intra).permute(0, 2, 3, 1, 4).reshape(B, T, H, V)

    return o, Aqk_5d, Akk_inv_5d, g_cumsum


def check(name, ref, test, threshold=0.99):
    if ref is None and test is None:
        return True
    ref_f, test_f = ref.float().reshape(-1), test.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(ref_f.unsqueeze(0), test_f.unsqueeze(0)).item()
    max_diff = (ref_f - test_f).abs().max().item()
    ref_norm = ref_f.norm().item()
    rel_err = max_diff / (ref_norm + 1e-8)
    passed = cos > threshold
    status = "PASS" if passed else "FAIL"
    print(f"  {name}: cos={cos:.8f}, max_diff={max_diff:.6f}, rel_err={rel_err:.6f} [{status}]")
    return passed


def test(B=1, T=128, H=2, K=56, V=56, BT=64, device=None):
    if device is None:
        device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nTest pipeline v2: B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT}, dev={device}")
    torch.manual_seed(42)
    scale = K ** -0.5

    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

    o, Aqk, Akk_inv, g_cumsum = forward_ref(q, k, v, g, beta, scale, BT)
    loss = (o * do).sum()
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta = torch.autograd.grad(
        loss, [q, k, v, g, beta], retain_graph=True,
    )

    from megatron.ext.fla_kda.ops.triton_chunk.bwd_fla_style_pipeline_v2 import chunk_kda_bwd_fla_pipeline_v2

    with torch.no_grad():
        result = chunk_kda_bwd_fla_pipeline_v2(
            q=q.detach(), k=k.detach(), v=v.detach(),
            g=g.detach(), beta=beta.detach(), do=do,
            Aqk=Aqk.detach(), Akk_inv=Akk_inv.detach(),
            scale=scale, chunk_size=BT,
        )

    all_pass = True
    all_pass &= check("dq", ref_dq, result["dq"], threshold=0.99)
    all_pass &= check("dk", ref_dk, result["dk"], threshold=0.99)
    all_pass &= check("dv", ref_dv, result["dv"], threshold=0.99)
    all_pass &= check("dg", ref_dg, result["dg"], threshold=0.98)
    all_pass &= check("dbeta", ref_dbeta, result["dbeta"], threshold=0.99)

    if all_pass:
        print("  ALL PASSED")
    else:
        print("  SOME FAILED")
    return all_pass


if __name__ == "__main__":
    ok = test(B=1, T=128, H=2, K=56, V=56, BT=64)
    if ok:
        print("\n=== ALL TESTS PASSED ===")
    else:
        print("\n=== SOME TESTS FAILED ===")
