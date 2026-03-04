#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end benchmark: state backward at K=128.

Compares:
  A) Current path: Python reference loop (_chunk_kda_state_bwd_ref_impl)
     - This is what K=128 actually uses today (K>64 can't use optimized_v2)
  B) New path: FLA Triton kernel (dh/dv2) + batched PyTorch gradients
     - Same structure as optimized_v2 but with FLA kernel supporting K=128

Also verifies correctness (fp32 and bf16) before benchmarking.

Usage:
    python tests/bench_state_bwd_k128.py
"""

import sys, os, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import (
    _chunk_kda_state_bwd_ref_impl,
    chunk_kda_state_fwd_cache_ref,
)
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import (
    chunk_kda_state_bwd_dhu,
)
from megatron.ext.fla_kda.ops.triton_chunk.state_fwd_cache_optimized import (
    chunk_kda_state_fwd_cache_optimized,
)


def new_path_k128(*, q, k, g, w, u, do, dv_new_intra, scale, initial_state,
                   chunk_size=64, max_exp_arg=50.0):
    """New path: FLA Triton kernel + batched PyTorch gradients (same as optimized_v2 but K=128)."""
    B, T, H, K = q.shape
    V = u.shape[-1]
    BT = chunk_size
    NT = T // BT

    # Step 1: FLA Triton kernel for dh and dv2
    dh, dh0, dv2 = chunk_kda_state_bwd_dhu(
        q=q, k=k, w=w, gk=g,
        do=do, dv=dv_new_intra,
        h0=initial_state, dht=None,
        scale=scale, chunk_size=BT,
        max_exp_arg=max_exp_arg,
    )

    # Step 2: Optimized forward cache
    cache = chunk_kda_state_fwd_cache_optimized(
        q=q, k=k, g=g, w=w, u=u,
        scale=scale, initial_state=initial_state,
        chunk_size=BT, max_exp_arg=max_exp_arg,
    )
    S_all = cache["S_all"]
    vnew_all = cache["v_new"]
    kg_all = cache["kg"]
    gh_c = cache["gh_c"]
    gexp = cache["gexp"]

    # Step 3: Batched gradient computation
    def _bhntc(x, last):
        return x.float().view(B, NT, BT, H, last).permute(0, 3, 1, 2, 4).contiguous()

    doh = _bhntc(do, V)
    dv2h = _bhntc(dv2, V)
    qh = _bhntc(q, K) * float(scale)
    dh_reshaped = dh.permute(0, 2, 1, 3, 4).contiguous().float()

    dqg = torch.matmul(doh, S_all.transpose(-1, -2))
    dkg = torch.matmul(vnew_all, dh_reshaped.transpose(-1, -2))
    g_last = gh_c[:, :, :, -1, :]
    exp_glast = torch.exp(g_last)
    dg_last = torch.sum(dh_reshaped * (S_all * exp_glast.unsqueeze(-1)), dim=-1)
    tmp = dkg * kg_all
    g_diff = torch.clamp(g_last.unsqueeze(-2) - gh_c, min=-max_exp_arg, max=max_exp_arg)
    dk_add = dkg * torch.exp(g_diff)
    dg_add = -tmp.clone()
    dg_last = dg_last + torch.sum(tmp, dim=-2)
    dg_add[:, :, :, -1, :] += dg_last
    du = dv2h.clone()
    dw = -torch.matmul(dv2h, S_all.transpose(-1, -2))
    dq_add = dqg * gexp * float(scale)
    dg_add = dg_add + dqg * qh * gexp

    def _bt_flat(x5):
        return x5.permute(0, 2, 3, 1, 4).contiguous().view(B, T, H, x5.shape[-1])

    return {
        "dq_add": _bt_flat(dq_add),
        "dk_add": _bt_flat(dk_add),
        "dg_add": _bt_flat(dg_add),
        "dw": _bt_flat(dw),
        "du": _bt_flat(du),
        "dv_new_total": dv2,
        "dS0": (dh0 if initial_state is not None else None),
    }


def make_inputs(B, T, H, K, V, dtype, device='npu', with_h0=True, val_scale=1.0):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * val_scale
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * val_scale
    w = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1 * val_scale
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.5
    u = torch.randn(B, T, H, V, device=device, dtype=dtype) * val_scale
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * val_scale
    dv_intra = torch.randn(B, T, H, V, device=device, dtype=dtype) * val_scale
    h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.01 if with_h0 else None
    scale = K ** -0.5
    return q, k, w, g, u, do, dv_intra, h0, scale


# ============================================================
# Correctness verification
# ============================================================
def verify_correctness(B, T, H, K, V, dtype, label):
    device = 'npu'
    val_scale = 0.1 if dtype == torch.float32 else 1.0
    q, k, w, g, u, do, dv_intra, h0, scale = make_inputs(B, T, H, K, V, dtype, device, True, val_scale)

    ref = _chunk_kda_state_bwd_ref_impl(
        q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
        scale=scale, initial_state=h0, chunk_size=64, max_exp_arg=50.0,
        use_triton_mm=False, fuse_do_dv=False, fuse_do_dv_triton=False, reuse_buf=False,
    )
    new = new_path_k128(
        q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
        scale=scale, initial_state=h0, chunk_size=64, max_exp_arg=50.0,
    )

    print(f"\n[{label}] B={B} T={T} H={H} K={K} V={V} dtype={dtype}")
    all_ok = True
    for name in ["dv_new_total", "dq_add", "dk_add", "dg_add", "dw", "du"]:
        r = ref[name].float()
        n = new[name].float()
        d = (r - n).abs()
        rng = r.abs().max().item()
        max_d = d.max().item()
        mean_d = d.mean().item()
        # Relative to value range
        rel_max = max_d / max(rng, 1e-8)
        ok = rel_max < 0.01 if dtype == torch.float32 else rel_max < 0.05
        all_ok = all_ok and ok
        status = "OK" if ok else "FAIL"
        print(f"  {name:15s}: max_abs={max_d:.4e} mean_abs={mean_d:.4e} "
              f"range={rng:.4f} rel_max={rel_max:.4e} [{status}]")

    if ref["dS0"] is not None and new["dS0"] is not None:
        d = (ref["dS0"].float() - new["dS0"].float()).abs()
        rng = ref["dS0"].float().abs().max().item()
        rel = d.max().item() / max(rng, 1e-8)
        ok = rel < 0.01 if dtype == torch.float32 else rel < 0.05
        all_ok = all_ok and ok
        print(f"  {'dS0':15s}: max_abs={d.max().item():.4e} range={rng:.4f} rel={rel:.4e} [{'OK' if ok else 'FAIL'}]")

    print(f"  => {'ALL PASS' if all_ok else 'SOME FAILED'}")
    return all_ok


# ============================================================
# Performance benchmark
# ============================================================
def benchmark(B, T, H, K, V, n_warmup=10, n_iter=50):
    device = 'npu'
    dtype = torch.bfloat16
    q, k, w, g, u, do, dv_intra, h0, scale = make_inputs(B, T, H, K, V, dtype, device, True)

    print(f"\n{'='*70}")
    print(f"Benchmark: B={B} T={T} H={H} K={K} V={V} (bf16)")
    print(f"{'='*70}")

    # --- Path A: Current (Python reference loop) ---
    for _ in range(n_warmup):
        _chunk_kda_state_bwd_ref_impl(
            q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
            scale=scale, initial_state=h0, chunk_size=64, max_exp_arg=50.0,
            use_triton_mm=False, fuse_do_dv=False, fuse_do_dv_triton=False, reuse_buf=False,
        )
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _chunk_kda_state_bwd_ref_impl(
            q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
            scale=scale, initial_state=h0, chunk_size=64, max_exp_arg=50.0,
            use_triton_mm=False, fuse_do_dv=False, fuse_do_dv_triton=False, reuse_buf=False,
        )
    torch.npu.synchronize()
    ref_ms = (time.perf_counter() - t0) / n_iter * 1000

    # --- Path B: New (FLA Triton + batched) ---
    for _ in range(n_warmup):
        new_path_k128(
            q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
            scale=scale, initial_state=h0, chunk_size=64, max_exp_arg=50.0,
        )
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        new_path_k128(
            q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
            scale=scale, initial_state=h0, chunk_size=64, max_exp_arg=50.0,
        )
    torch.npu.synchronize()
    new_ms = (time.perf_counter() - t0) / n_iter * 1000

    speedup = ref_ms / new_ms if new_ms > 0 else float('inf')
    print(f"  Current (Python ref loop): {ref_ms:.2f} ms")
    print(f"  New (FLA Triton+batched):  {new_ms:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x")
    return ref_ms, new_ms


if __name__ == "__main__":
    torch.npu.set_device(0)

    print("=" * 70)
    print("Step 1: Correctness Verification")
    print("=" * 70)

    # FP32 - logic correctness
    ok1 = verify_correctness(2, 128, 2, 128, 128, torch.float32, "fp32-small")
    ok2 = verify_correctness(2, 256, 4, 128, 128, torch.float32, "fp32-medium")
    ok3 = verify_correctness(2, 512, 4, 128, 128, torch.float32, "fp32-large")

    # BF16 - practical precision
    ok4 = verify_correctness(2, 128, 2, 128, 128, torch.bfloat16, "bf16-small")
    ok5 = verify_correctness(2, 256, 4, 128, 128, torch.bfloat16, "bf16-medium")

    all_correct = ok1 and ok2 and ok3 and ok4 and ok5
    print(f"\n{'='*70}")
    print(f"Correctness: {'ALL PASS' if all_correct else 'SOME FAILED'}")
    print(f"{'='*70}")

    if not all_correct:
        print("Aborting benchmark due to correctness failures.")
        sys.exit(1)

    print(f"\n{'='*70}")
    print("Step 2: Performance Benchmark")
    print("=" * 70)

    # Small
    benchmark(2, 256, 4, 128, 128)
    # Medium (closer to real training)
    benchmark(2, 2048, 8, 128, 128)
    # Real config shape (per-GPU after TP/PP split)
    benchmark(2, 2048, 4, 128, 128)
