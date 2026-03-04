#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Correctness test for FLA-style state backward Triton kernel.

Compares chunk_kda_state_bwd_dhu (Triton, K=128) against
the Python reference implementation (state_bwd_ref).

Usage:
    python tests/test_state_bwd_triton_fla.py
"""

import sys
import os
import time

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import (
    _chunk_kda_state_bwd_ref_impl,
    chunk_kda_state_fwd_cache_ref,
)
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import (
    chunk_kda_state_bwd_dhu,
)


def make_inputs(B, T, H, K, V, chunk_size=64, device='npu', dtype=torch.bfloat16, with_h0=True):
    """Create random test inputs."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    w = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.5  # g_cumsum
    u = torch.randn(B, T, H, V, device=device, dtype=dtype)
    do = torch.randn(B, T, H, V, device=device, dtype=dtype)
    dv_intra = torch.randn(B, T, H, V, device=device, dtype=dtype)
    h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.1 if with_h0 else None
    scale = K ** -0.5
    return q, k, w, g, u, do, dv_intra, h0, scale


def test_correctness(B, T, H, K, V, chunk_size=64, with_h0=True):
    """Test Triton kernel correctness against Python reference."""
    device = 'npu'
    dtype = torch.bfloat16

    q, k, w, g, u, do, dv_intra, h0, scale = make_inputs(
        B, T, H, K, V, chunk_size, device, dtype, with_h0
    )

    print(f"\n{'='*60}")
    print(f"Test: B={B}, T={T}, H={H}, K={K}, V={V}, chunk_size={chunk_size}, h0={'yes' if with_h0 else 'no'}")
    print(f"{'='*60}")

    # --- Reference implementation ---
    ref_out = _chunk_kda_state_bwd_ref_impl(
        q=q, k=k, g=g, w=w, u=u,
        do=do, dv_new_intra=dv_intra,
        scale=scale, initial_state=h0,
        chunk_size=chunk_size, max_exp_arg=50.0,
        use_triton_mm=False, fuse_do_dv=False,
        fuse_do_dv_triton=False, reuse_buf=False,
    )

    # --- Triton kernel ---
    dh_triton, dh0_triton, dv2_triton = chunk_kda_state_bwd_dhu(
        q=q, k=k, w=w, gk=g,
        do=do, dv=dv_intra,
        h0=h0, dht=None,
        scale=scale, chunk_size=chunk_size,
        max_exp_arg=50.0,
    )

    # --- Compare dv2 (dv_new_total) ---
    ref_dv = ref_out["dv_new_total"].float()
    tri_dv = dv2_triton.float()
    dv_diff = (ref_dv - tri_dv).abs()
    dv_rel = dv_diff / (ref_dv.abs().clamp(min=1e-6))
    print(f"\ndv2 (dv_new_total):")
    print(f"  max abs diff: {dv_diff.max().item():.6e}")
    print(f"  mean abs diff: {dv_diff.mean().item():.6e}")
    print(f"  max rel diff: {dv_rel.max().item():.6e}")
    print(f"  mean rel diff: {dv_rel.mean().item():.6e}")
    print(f"  ref range: [{ref_dv.min().item():.4f}, {ref_dv.max().item():.4f}]")
    dv_ok = dv_diff.max().item() < 0.1  # bf16 tolerance

    # --- Compare dh (per-chunk state gradients) ---
    # ref doesn't directly output dh in the same format, but we can reconstruct
    # from the reference loop. Instead, compare dS0 if h0 is provided.
    if with_h0 and ref_out["dS0"] is not None:
        ref_dS0 = ref_out["dS0"].float()
        tri_dS0 = dh0_triton.float() if dh0_triton is not None else None
        if tri_dS0 is not None:
            ds0_diff = (ref_dS0 - tri_dS0).abs()
            ds0_rel = ds0_diff / (ref_dS0.abs().clamp(min=1e-6))
            print(f"\ndS0 (initial state gradient):")
            print(f"  max abs diff: {ds0_diff.max().item():.6e}")
            print(f"  mean abs diff: {ds0_diff.mean().item():.6e}")
            print(f"  max rel diff: {ds0_rel.max().item():.6e}")
            ds0_ok = ds0_diff.max().item() < 0.1
        else:
            print(f"\ndS0: Triton returned None")
            ds0_ok = False
    else:
        ds0_ok = True

    # --- Compare downstream gradients (dq, dk, dg, dw, du) ---
    # To compare these, we need to also run the batched gradient computation
    # using the Triton dh output. Let's compute them.
    BT = chunk_size
    NT = T // BT

    cache = chunk_kda_state_fwd_cache_ref(
        q=q, k=k, g=g, w=w, u=u,
        scale=scale, initial_state=h0,
        chunk_size=BT, max_exp_arg=50.0,
    )

    def _bhntc(x, last):
        x = x.float()
        return x.view(B, NT, BT, H, last).permute(0, 3, 1, 2, 4).contiguous()

    S_all = torch.stack(cache["S_list"], dim=2)  # [B, H, NT, K, V]
    gh_c = cache["gh_c"]
    gexp = cache["gexp"]
    kg_all = cache["kg"]
    vnew_all = cache["v_new"]

    doh = _bhntc(do, V)
    dv2h = _bhntc(dv2_triton, V)
    qh = _bhntc(q, K) * float(scale)

    dh_reshaped = dh_triton.permute(0, 2, 1, 3, 4).contiguous().float()

    # Batched gradient computation using Triton dh
    dqg = torch.matmul(doh, S_all.transpose(-1, -2))
    dkg = torch.matmul(vnew_all, dh_reshaped.transpose(-1, -2))
    g_last = gh_c[:, :, :, -1, :]
    exp_glast = torch.exp(g_last)
    dg_last = torch.sum(dh_reshaped * (S_all * exp_glast.unsqueeze(-1)), dim=-1)
    tmp = dkg * kg_all
    g_diff = torch.clamp(g_last.unsqueeze(-2) - gh_c, min=-50.0, max=50.0)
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

    tri_grads = {
        "dq_add": _bt_flat(dq_add),
        "dk_add": _bt_flat(dk_add),
        "dg_add": _bt_flat(dg_add),
        "dw": _bt_flat(dw),
        "du": _bt_flat(du),
    }

    all_ok = dv_ok and ds0_ok
    for name in ["dq_add", "dk_add", "dg_add", "dw", "du"]:
        ref_val = ref_out[name].float()
        tri_val = tri_grads[name].float()
        diff = (ref_val - tri_val).abs()
        rel = diff / (ref_val.abs().clamp(min=1e-6))
        ok = diff.max().item() < 0.5  # relaxed for bf16 accumulation
        all_ok = all_ok and ok
        print(f"\n{name}:")
        print(f"  max abs diff: {diff.max().item():.6e}")
        print(f"  mean abs diff: {diff.mean().item():.6e}")
        print(f"  max rel diff: {rel.max().item():.6e}")
        print(f"  {'PASS' if ok else 'FAIL'}")

    print(f"\n{'='*60}")
    print(f"Overall: {'PASS' if all_ok else 'FAIL'}")
    print(f"{'='*60}")
    return all_ok


def test_performance(B, T, H, K, V, chunk_size=64, n_warmup=5, n_iter=20):
    """Benchmark Triton kernel vs reference."""
    device = 'npu'
    dtype = torch.bfloat16

    q, k, w, g, u, do, dv_intra, h0, scale = make_inputs(
        B, T, H, K, V, chunk_size, device, dtype, True
    )

    print(f"\n{'='*60}")
    print(f"Perf: B={B}, T={T}, H={H}, K={K}, V={V}")
    print(f"{'='*60}")

    # Warmup + benchmark Triton
    for _ in range(n_warmup):
        chunk_kda_state_bwd_dhu(
            q=q, k=k, w=w, gk=g, do=do, dv=dv_intra,
            h0=h0, dht=None, scale=scale, chunk_size=chunk_size,
        )
    torch.npu.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iter):
        chunk_kda_state_bwd_dhu(
            q=q, k=k, w=w, gk=g, do=do, dv=dv_intra,
            h0=h0, dht=None, scale=scale, chunk_size=chunk_size,
        )
    torch.npu.synchronize()
    triton_ms = (time.perf_counter() - t0) / n_iter * 1000

    # Warmup + benchmark reference
    for _ in range(n_warmup):
        _chunk_kda_state_bwd_ref_impl(
            q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
            scale=scale, initial_state=h0, chunk_size=chunk_size,
            max_exp_arg=50.0, use_triton_mm=False, fuse_do_dv=False,
            fuse_do_dv_triton=False, reuse_buf=False,
        )
    torch.npu.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iter):
        _chunk_kda_state_bwd_ref_impl(
            q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
            scale=scale, initial_state=h0, chunk_size=chunk_size,
            max_exp_arg=50.0, use_triton_mm=False, fuse_do_dv=False,
            fuse_do_dv_triton=False, reuse_buf=False,
        )
    torch.npu.synchronize()
    ref_ms = (time.perf_counter() - t0) / n_iter * 1000

    speedup = ref_ms / triton_ms if triton_ms > 0 else float('inf')
    print(f"  Triton FLA-style: {triton_ms:.2f} ms")
    print(f"  Python reference: {ref_ms:.2f} ms")
    print(f"  Speedup: {speedup:.2f}x")

    return triton_ms, ref_ms


if __name__ == "__main__":
    torch.npu.set_device(0)

    print("=" * 60)
    print("State Backward Triton FLA-style Kernel Test")
    print("=" * 60)

    # Test 1: K=64 (should match v2 kernel capability)
    test_correctness(B=2, T=128, H=2, K=64, V=64, chunk_size=64, with_h0=True)

    # Test 2: K=128 (the main target - our actual config)
    test_correctness(B=2, T=128, H=2, K=128, V=128, chunk_size=64, with_h0=True)

    # Test 3: K=128, no initial state
    test_correctness(B=2, T=128, H=2, K=128, V=128, chunk_size=64, with_h0=False)

    # Test 4: Larger batch/seq (closer to real config)
    test_correctness(B=2, T=256, H=4, K=128, V=128, chunk_size=64, with_h0=True)

    # Performance benchmarks
    print("\n\n" + "=" * 60)
    print("Performance Benchmarks")
    print("=" * 60)

    # K=64 comparison
    test_performance(B=2, T=256, H=4, K=64, V=64, chunk_size=64)

    # K=128 (our target)
    test_performance(B=2, T=256, H=4, K=128, V=128, chunk_size=64)

    # Realistic config (scaled down for single GPU)
    test_performance(B=2, T=2048, H=8, K=128, V=128, chunk_size=64)
