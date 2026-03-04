"""Integration test: pipeline_v2 backward vs autograd backward.

Verifies:
1. Accuracy: pipeline_v2 gradients match autograd gradients (same forward path)
2. Performance: pipeline_v2 fwd+bwd vs autograd fwd+bwd timing
"""
import os
import sys
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Force the optimized forward path settings used in training
os.environ.setdefault("FLA_KDA_PRECOMPUTE_WU", "1")
os.environ.setdefault("FLA_KDA_OPT_USE_TRITON_AKK", "1")
os.environ.setdefault("FLA_KDA_USE_FUSED_INTER_SOLVE", "1")
os.environ.setdefault("FLA_KDA_OINTRA_FULL", "1")
os.environ.setdefault("FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING", "0")
os.environ.setdefault("FLA_KDA_AKK_SOLVE_SEMANTICS", "minus")


def check(name, ref, test, threshold=0.98):
    if ref is None and test is None:
        return True
    ref_f = ref.float().reshape(-1)
    test_f = test.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(ref_f.unsqueeze(0), test_f.unsqueeze(0)).item()
    max_diff = (ref_f - test_f).abs().max().item()
    ref_norm = ref_f.norm().item()
    rel_err = max_diff / (ref_norm + 1e-8)
    passed = cos > threshold
    status = "PASS" if passed else "FAIL"
    print(f"  {name}: cos={cos:.6f}, max_diff={max_diff:.6e}, rel_err={rel_err:.6e} [{status}]")
    return passed


def test_accuracy(B=2, T=2048, H=64, K=56, V=56, BT=64, dtype=torch.bfloat16):
    device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== Accuracy Test: B={B}, T={T}, H={H}, K={K}, BT={BT}, dtype={dtype}, dev={device} ===")

    torch.manual_seed(42)
    scale = K ** -0.5

    # Create inputs
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1

    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

    # --- Autograd baseline ---
    print("\n[1] Running autograd baseline...")
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    q1 = q.clone().requires_grad_(True)
    k1 = k.clone().requires_grad_(True)
    v1 = v.clone().requires_grad_(True)
    g1 = g.clone().requires_grad_(True)
    b1 = beta.clone().requires_grad_(True)

    o1, _ = chunk_kda_optimized(q1, k1, v1, g1, b1, scale=scale, chunk_size=BT)
    loss1 = (o1 * do).sum()
    loss1.backward()

    ref_dq = q1.grad.clone()
    ref_dk = k1.grad.clone()
    ref_dv = v1.grad.clone()
    ref_dg = g1.grad.clone()
    ref_db = b1.grad.clone()
    print(f"  autograd output norm: {o1.float().norm().item():.4f}")

    # --- Pipeline v2 ---
    print("\n[2] Running pipeline_v2...")
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
    q2 = q.clone().requires_grad_(True)
    k2 = k.clone().requires_grad_(True)
    v2 = v.clone().requires_grad_(True)
    g2 = g.clone().requires_grad_(True)
    b2 = beta.clone().requires_grad_(True)

    o2, _ = chunk_kda_optimized(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
    loss2 = (o2 * do).sum()
    loss2.backward()

    test_dq = q2.grad.clone()
    test_dk = k2.grad.clone()
    test_dv = v2.grad.clone()
    test_dg = g2.grad.clone()
    test_db = b2.grad.clone()
    print(f"  pipeline_v2 output norm: {o2.float().norm().item():.4f}")

    # --- Compare ---
    print("\n[3] Comparing outputs and gradients:")
    all_pass = True
    all_pass &= check("output", o1, o2, threshold=0.999)
    all_pass &= check("dq", ref_dq, test_dq, threshold=0.98)
    all_pass &= check("dk", ref_dk, test_dk, threshold=0.98)
    all_pass &= check("dv", ref_dv, test_dv, threshold=0.98)
    all_pass &= check("dg", ref_dg, test_dg, threshold=0.95)
    all_pass &= check("dbeta", ref_db, test_db, threshold=0.98)

    if all_pass:
        print("\n  ALL ACCURACY TESTS PASSED")
    else:
        print("\n  SOME ACCURACY TESTS FAILED")
    return all_pass


def test_performance(B=2, T=2048, H=64, K=56, V=56, BT=64, dtype=torch.bfloat16, warmup=3, repeat=5):
    device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== Performance Test: B={B}, T={T}, H={H}, K={K}, BT={BT}, dtype={dtype}, dev={device} ===")

    torch.manual_seed(42)
    scale = K ** -0.5

    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1

    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

    def sync():
        if hasattr(torch, 'npu') and torch.npu.is_available():
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

    def bench_mode(mode_name, env_val):
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = env_val
        fwd_times = []
        bwd_times = []
        total_times = []

        for i in range(warmup + repeat):
            qi = q.clone().requires_grad_(True)
            ki = k.clone().requires_grad_(True)
            vi = v.clone().requires_grad_(True)
            gi = g.clone().requires_grad_(True)
            bi = beta.clone().requires_grad_(True)

            sync()
            t0 = time.perf_counter()
            o, _ = chunk_kda_optimized(qi, ki, vi, gi, bi, scale=scale, chunk_size=BT)
            sync()
            t1 = time.perf_counter()
            loss = (o * do).sum()
            loss.backward()
            sync()
            t2 = time.perf_counter()

            if i >= warmup:
                fwd_ms = (t1 - t0) * 1000
                bwd_ms = (t2 - t1) * 1000
                fwd_times.append(fwd_ms)
                bwd_times.append(bwd_ms)
                total_times.append(fwd_ms + bwd_ms)

        avg_fwd = sum(fwd_times) / len(fwd_times)
        avg_bwd = sum(bwd_times) / len(bwd_times)
        avg_total = sum(total_times) / len(total_times)
        print(f"  {mode_name}: fwd={avg_fwd:.1f}ms, bwd={avg_bwd:.1f}ms, total={avg_total:.1f}ms")
        return avg_fwd, avg_bwd, avg_total

    fwd_ag, bwd_ag, total_ag = bench_mode("autograd", "autograd")
    fwd_pv, bwd_pv, total_pv = bench_mode("pipeline_v2", "pipeline_v2")

    print(f"\n  Speedup (pipeline_v2 vs autograd):")
    print(f"    backward: {bwd_ag / bwd_pv:.1f}x")
    print(f"    total:    {total_ag / total_pv:.1f}x")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy-only", action="store_true")
    parser.add_argument("--perf-only", action="store_true")
    parser.add_argument("--small", action="store_true", help="Use small shapes for quick test")
    args = parser.parse_args()

    if args.small:
        B, T, H, K, V = 1, 128, 2, 56, 56
    else:
        B, T, H, K, V = 2, 2048, 64, 56, 56

    if not args.perf_only:
        test_accuracy(B=B, T=T, H=H, K=K, V=V)
    if not args.accuracy_only:
        test_performance(B=B, T=T, H=H, K=K, V=V)
