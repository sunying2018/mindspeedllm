"""Benchmark: FLA-style backward pipeline v2 vs autograd baseline.
Uses random Aqk/Akk_inv to avoid slow triple-loop computation.
"""
import os, sys, math, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def bench_pipeline_v2(B, T, H, K, V, BT, device, warmup=5, iters=20):
    from megatron.ext.fla_kda.ops.triton_chunk.bwd_fla_style_pipeline_v2 import chunk_kda_bwd_fla_pipeline_v2

    torch.manual_seed(42)
    scale = K ** -0.5
    NT = T // BT

    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

    # Random lower triangular Aqk and Akk_inv
    Aqk = torch.zeros(B, H, NT, BT, BT, device=device, dtype=torch.float32)
    Akk_inv = torch.zeros(B, H, NT, BT, BT, device=device, dtype=torch.float32)
    mask = torch.tril(torch.ones(BT, BT, device=device))
    for b in range(B):
        for h in range(H):
            for n in range(NT):
                Aqk[b, h, n] = torch.randn(BT, BT, device=device) * 0.01 * mask
                raw = torch.randn(BT, BT, device=device) * 0.01 * mask
                raw.fill_diagonal_(1.0)
                Akk_inv[b, h, n] = raw

    def run_once():
        with torch.no_grad():
            return chunk_kda_bwd_fla_pipeline_v2(
                q=q, k=k, v=v, g=g, beta=beta, do=do,
                Aqk=Aqk, Akk_inv=Akk_inv,
                scale=scale, chunk_size=BT,
            )

    # Warmup
    for _ in range(warmup):
        run_once()
    torch.npu.synchronize()

    # Benchmark
    t0 = time.time()
    for _ in range(iters):
        run_once()
    torch.npu.synchronize()
    elapsed = (time.time() - t0) / iters * 1000
    return elapsed


if __name__ == "__main__":
    device = "npu"
    # Training shape: B=2 (MBS), T=2048 (SEQ_LEN), H=64 (heads per GPU), K=V=56
    configs = [
        (2, 2048, 64, 56, 56, 64),
        (2, 1024, 64, 56, 56, 64),
        (1, 2048, 64, 56, 56, 64),
    ]
    for B, T, H, K, V, BT in configs:
        t = bench_pipeline_v2(B, T, H, K, V, BT, device)
        print(f"B={B}, T={T}, H={H}, K={K}, V={V}: pipeline_v2 = {t:.2f} ms")
