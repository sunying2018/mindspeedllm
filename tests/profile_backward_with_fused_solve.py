#!/usr/bin/env python3
"""Profile backward step breakdown with fused solve-chain.

Compares original backward (with solve_triangular bottleneck) vs
backward with fused solve-chain (matmul via Akk_inv).
"""
import sys, os, time
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from einops import rearrange
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import (
    chunk_kda_state_bwd_ref, chunk_kda_state_fwd_cache_ref,
)
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv, chunk_kda_bwd_dqkg_dg
from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused

torch.npu.set_device(0)

B, T, H, K, V = 2, 2048, 64, 56, 56
BT = 64
NT = T // BT
dtype = torch.bfloat16
device = 'npu'
scale = K ** -0.5
max_exp = 50.0

print(f"Config: B={B} T={T} H={H} K={K} V={V} BT={BT} NT={NT}")

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=dtype)
k = torch.randn(B, T, H, K, device=device, dtype=dtype)
v = torch.randn(B, T, H, V, device=device, dtype=dtype)
g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.5
beta = torch.randn(B, T, H, device=device, dtype=dtype).sigmoid()
do = torch.randn(B, T, H, V, device=device, dtype=dtype)

# Precompute
g5 = g.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5_local = g5.cumsum(dim=-2)
g_cumsum = gcs5_local.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

w = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
u = torch.randn(B, T, H, V, device=device, dtype=dtype)
Aqk5 = torch.randn(B, H, NT, BT, BT, device=device, dtype=dtype) * 0.1

# Compute Akk_inv for fused path
gh = rearrange(g_cumsum, "b (n c) h k -> b h n c k", c=BT).float()
kh = rearrange(k, "b (n c) h k -> b h n c k", c=BT).float()
beta_h = rearrange(beta, "b (n c) h -> b h n c", c=BT).float()
gh_c = torch.clamp(gh, min=-max_exp, max=max_exp)
gexp = torch.exp(gh_c)
eng = torch.exp(-gh_c)
kg_pos = kh * gexp
kg_neg = kh * eng
Akk_raw = torch.matmul(kg_pos, kg_neg.transpose(-1, -2))
Akk_raw = Akk_raw * beta_h[..., None]
tril_strict = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=-1)
L_h = Akk_raw * tril_strict
eye = torch.eye(BT, device=device, dtype=torch.float32)
M_h = eye + L_h
M_flat = M_h.reshape(-1, BT, BT)
eye_flat = eye.unsqueeze(0).expand(M_flat.shape[0], -1, -1)
Akk_inv_flat = torch.linalg.solve_triangular(M_flat, eye_flat, upper=False, unitriangular=True)
Akk_inv = Akk_inv_flat.reshape(B, H, NT, BT, BT)

# Warmup
for _ in range(3):
    cache = chunk_kda_state_fwd_cache_ref(
        q=q, k=k, g=g_cumsum, w=w, u=u, scale=scale, initial_state=None,
        chunk_size=BT, max_exp_arg=max_exp,
    )
    v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v").to(v.dtype)
    dv_new_intra, dAqk = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale=scale, chunk_size=BT)
    dq, dk, dg = chunk_kda_bwd_dqkg_dg(q=q, k=k, g=g_cumsum, dAqk=dAqk, scale=scale, chunk_size=BT)
    state_grads = chunk_kda_state_bwd_ref(
        q=q, k=k, g=g_cumsum, w=w, u=u, do=do, dv_new_intra=dv_new_intra,
        scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
    )
    solve_chain_bwd_fused(
        k=k, v=v, g_cumsum=g_cumsum, beta=beta,
        dw=state_grads["dw"], du=state_grads["du"], Akk_inv=Akk_inv,
        chunk_size=BT, max_exp_arg=max_exp,
    )
torch.npu.synchronize()

N = 10
timings = {}

def timed(name, fn):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        result = fn()
    torch.npu.synchronize()
    ms = (time.perf_counter() - t0) / N * 1000
    timings[name] = ms
    return result

# Step 1: Recompute forward state cache
cache = timed("Step1_fwd_cache", lambda: chunk_kda_state_fwd_cache_ref(
    q=q, k=k, g=g_cumsum, w=w, u=u, scale=scale, initial_state=None,
    chunk_size=BT, max_exp_arg=max_exp,
))
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v").to(v.dtype)

# Step 2: dv_new_intra, dAqk
result2 = timed("Step2_dAv", lambda: chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale=scale, chunk_size=BT))
dv_new_intra, dAqk = result2

# Step 3: dq/dk/dg from Aqk path
result3 = timed("Step3_dqkg", lambda: chunk_kda_bwd_dqkg_dg(q=q, k=k, g=g_cumsum, dAqk=dAqk, scale=scale, chunk_size=BT))

# Step 4: State recurrence backward
state_grads = timed("Step4_state_bwd", lambda: chunk_kda_state_bwd_ref(
    q=q, k=k, g=g_cumsum, w=w, u=u, do=do, dv_new_intra=dv_new_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
))

# Step 5-6 FUSED: solve-chain via matmul
timed("Step5-6_fused_solve", lambda: solve_chain_bwd_fused(
    k=k, v=v, g_cumsum=g_cumsum, beta=beta,
    dw=state_grads["dw"], du=state_grads["du"], Akk_inv=Akk_inv,
    chunk_size=BT, max_exp_arg=max_exp,
))

# Step 7: reverse cumsum
def reverse_cumsum():
    dg_raw = state_grads["dg_add"].float()
    dg5 = rearrange(dg_raw, "b (n c) h k -> b h n c k", c=BT)
    dg5 = torch.flip(torch.cumsum(torch.flip(dg5, dims=(3,)), dim=3), dims=(3,))
    return dg5

timed("Step7_reverse_cumsum", reverse_cumsum)

# Print results
total = sum(timings.values())
print(f"\n{'='*60}")
print(f"Backward Step Breakdown WITH FUSED SOLVE-CHAIN")
print(f"(K={K}, H={H}, T={T}, avg of {N} runs)")
print(f"{'='*60}")
for name, ms in timings.items():
    pct = ms / total * 100
    print(f"  {name:25s}: {ms:8.2f} ms  ({pct:5.1f}%)")
print(f"  {'TOTAL':25s}: {total:8.2f} ms")
print(f"{'='*60}")

# Compare with original
print(f"\nComparison with original backward:")
orig_total = 8.09 + 1.08 + 1.56 + 12.88 + 764.18 + 1.98  # from context
print(f"  Original total:  ~{orig_total:.0f} ms (solve-chain was 764ms)")
print(f"  New total:        {total:.1f} ms")
print(f"  Overall speedup:  {orig_total / total:.1f}x")
print(f"  Solve-chain:      764ms -> {timings['Step5-6_fused_solve']:.1f}ms = {764/timings['Step5-6_fused_solve']:.0f}x speedup")
