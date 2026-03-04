"""Benchmark autograd backward for comparison with pipeline v2."""
import os, sys, math, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from einops import rearrange


def bench_autograd_bwd(B, T, H, K, V, BT, device, warmup=5, iters=20):
    torch.manual_seed(42)
    scale = K ** -0.5
    max_exp = 50.0
    NT = T // BT

    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32, requires_grad=True) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

    # Pre-compute Aqk and Akk_inv (random, just for timing the backward)
    Aqk_5d = torch.zeros(B, H, NT, BT, BT, device=device, dtype=torch.float32)
    Akk_inv_5d = torch.zeros(B, H, NT, BT, BT, device=device, dtype=torch.float32)
    mask = torch.tril(torch.ones(BT, BT, device=device))
    for b in range(B):
        for h in range(H):
            for n in range(NT):
                Aqk_5d[b, h, n] = torch.randn(BT, BT, device=device) * 0.01 * mask
                raw = torch.randn(BT, BT, device=device) * 0.01 * mask
                raw.fill_diagonal_(1.0)
                Akk_inv_5d[b, h, n] = raw

    def run_once():
        g_cumsum = g.float().view(B, NT, BT, H, K).cumsum(2).view(B, T, H, K)
        k5 = k.float().view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
        v5 = v.float().view(B, NT, BT, H, V).permute(0, 3, 1, 2, 4)
        b5 = beta.float().view(B, NT, BT, H).permute(0, 3, 1, 2)
        g5 = torch.clamp(g_cumsum.view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4), min=-max_exp, max=max_exp)

        rhs_w = k5 * torch.exp(g5) * b5.unsqueeze(-1)
        w5 = torch.matmul(Akk_inv_5d, rhs_w)
        rhs_u = v5 * b5.unsqueeze(-1)
        u5 = torch.matmul(Akk_inv_5d, rhs_u)

        g_last = g5[:, :, :, -1, :]
        gdiff = torch.clamp(g_last.unsqueeze(-2) - g5, min=-max_exp, max=max_exp)
        kg5 = torch.exp(gdiff) * k5

        S = torch.zeros(B, H, K, V, device=device, dtype=torch.float32)
        h_all, v_new_all = [], []
        for n in range(NT):
            h_all.append(S)
            v_new_n = u5[:, :, n] - torch.matmul(w5[:, :, n], S)
            v_new_all.append(v_new_n)
            S = S * torch.exp(g_last[:, :, n]).unsqueeze(-1) + torch.matmul(kg5[:, :, n].transpose(-1, -2), v_new_n)

        v_new_5d = torch.stack(v_new_all, dim=2)
        q5 = q.float().view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
        h_stack = torch.stack(h_all, dim=2)
        qg5 = q5 * torch.exp(g5) * scale
        o = (torch.matmul(qg5, h_stack) + torch.matmul(Aqk_5d, v_new_5d)).permute(0, 2, 3, 1, 4).reshape(B, T, H, V)
        loss = (o * do).sum()
        grads = torch.autograd.grad(loss, [q, k, v, g, beta])
        return grads

    for _ in range(warmup):
        run_once()
    torch.npu.synchronize()

    t0 = time.time()
    for _ in range(iters):
        run_once()
    torch.npu.synchronize()
    elapsed = (time.time() - t0) / iters * 1000
    return elapsed


if __name__ == "__main__":
    device = "npu"
    configs = [
        (2, 2048, 64, 56, 56, 64),
        (2, 1024, 64, 56, 56, 64),
        (1, 2048, 64, 56, 56, 64),
    ]
    for B, T, H, K, V, BT in configs:
        t = bench_autograd_bwd(B, T, H, K, V, BT, device)
        print(f"B={B}, T={T}, H={H}, K={K}, V={V}: autograd_bwd = {t:.2f} ms")
