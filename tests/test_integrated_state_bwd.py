#!/usr/bin/env python3
"""Quick integration test: verify chunk_kda_state_bwd_ref with FLA_KDA_STATE_BWD_OPTIMIZED=1 at K=128."""
import sys, os, time
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import (
    _chunk_kda_state_bwd_ref_impl,
    chunk_kda_state_bwd_ref,
)

torch.npu.set_device(0)
torch.manual_seed(42)

B, T, H, K, V = 2, 256, 4, 128, 128
BT = 64
device = 'npu'

for dtype, label, tol in [(torch.float32, "fp32", 1e-5), (torch.bfloat16, "bf16", 0.01)]:
    scale_val = 0.1 if dtype == torch.float32 else 1.0
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * scale_val
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * scale_val
    w = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.01
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.5
    u = torch.randn(B, T, H, V, device=device, dtype=dtype) * scale_val
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * scale_val
    dv_intra = torch.randn(B, T, H, V, device=device, dtype=dtype) * scale_val
    h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.01
    scale = K ** -0.5

    # Reference (pure Python loop, no optimization)
    ref = _chunk_kda_state_bwd_ref_impl(
        q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
        scale=scale, initial_state=h0, chunk_size=BT, max_exp_arg=50.0,
        use_triton_mm=False, fuse_do_dv=False, fuse_do_dv_triton=False, reuse_buf=False,
    )

    # Optimized path (goes through chunk_kda_state_bwd_ref -> optimized_v2 -> FLA kernel)
    opt = chunk_kda_state_bwd_ref(
        q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
        scale=scale, initial_state=h0, chunk_size=BT, max_exp_arg=50.0,
    )

    print(f"\n[{label}] K={K} via chunk_kda_state_bwd_ref (FLA_KDA_STATE_BWD_OPTIMIZED=1):")
    all_ok = True
    for name in ["dv_new_total", "dq_add", "dk_add", "dg_add", "dw", "du", "dS0"]:
        r = ref[name]
        o = opt[name]
        if r is None or o is None:
            continue
        d = (r.float() - o.float()).abs()
        rng = r.float().abs().max().item()
        rel = d.max().item() / max(rng, 1e-8)
        ok = rel < tol
        all_ok = all_ok and ok
        print(f"  {name:15s}: rel_max={rel:.4e} [{'OK' if ok else 'FAIL'}]")
    print(f"  => {'ALL PASS' if all_ok else 'SOME FAILED'}")

# Performance comparison
print("\n--- Performance (K=128, T=2048, H=4, bf16) ---")
q = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16)
k = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16)
w = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16) * 0.01
g = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16) * 0.5
u = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16)
do_t = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16)
dv_t = torch.randn(2, 2048, 4, 128, device='npu', dtype=torch.bfloat16)
h0 = torch.randn(2, 4, 128, 128, device='npu', dtype=torch.float32) * 0.01
scale = 128 ** -0.5

for _ in range(5):
    chunk_kda_state_bwd_ref(q=q, k=k, g=g, w=w, u=u, do=do_t, dv_new_intra=dv_t,
                            scale=scale, initial_state=h0, chunk_size=64)
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(20):
    chunk_kda_state_bwd_ref(q=q, k=k, g=g, w=w, u=u, do=do_t, dv_new_intra=dv_t,
                            scale=scale, initial_state=h0, chunk_size=64)
torch.npu.synchronize()
opt_ms = (time.perf_counter() - t0) / 20 * 1000

os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "0"
for _ in range(5):
    chunk_kda_state_bwd_ref(q=q, k=k, g=g, w=w, u=u, do=do_t, dv_new_intra=dv_t,
                            scale=scale, initial_state=h0, chunk_size=64)
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(20):
    chunk_kda_state_bwd_ref(q=q, k=k, g=g, w=w, u=u, do=do_t, dv_new_intra=dv_t,
                            scale=scale, initial_state=h0, chunk_size=64)
torch.npu.synchronize()
ref_ms = (time.perf_counter() - t0) / 20 * 1000

print(f"  Optimized (FLA Triton+batched): {opt_ms:.2f} ms")
print(f"  Reference (Python loop):        {ref_ms:.2f} ms")
print(f"  Speedup: {ref_ms/opt_ms:.2f}x")
