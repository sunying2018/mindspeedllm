#!/usr/bin/env python3
"""Profile individual GEMM shapes used in KDA to identify optimization opportunities.

This benchmarks every matmul shape in the KDA forward+backward path at the
actual training dimensions: B=2, H=64, K=V=56, BT=64, NT=32.

Goal: understand which GEMMs dominate and whether NPU-specific tuning
(format, precision, npu_bmmV2) can help.
"""
import os, sys, time
import torch
import torch_npu

torch.npu.set_device(0)

# Training dimensions
B, H = 2, 64       # batch, heads per GPU
K, V = 56, 56      # head dim
BT = 64             # chunk size
NT = 32             # num chunks (T=2048/BT=64)
BH = B * H          # 128

dtype = torch.bfloat16
device = 'npu'

def bench(name, fn, warmup=5, iters=20):
    """Benchmark a function, return avg time in us."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    elapsed = (time.time() - t0) / iters * 1e6  # us
    return elapsed

print("=" * 80)
print("KDA GEMM Shape Profiling")
print(f"B={B}, H={H}, K={K}, V={V}, BT={BT}, NT={NT}, BH={BH}")
print(f"dtype={dtype}")
print("=" * 80)

results = []

# ============================================================================
# 1. PRECOMPUTE PHASE (outside main loop, runs once per forward)
# ============================================================================
print("\n--- PRECOMPUTE PHASE (runs once per forward) ---")

# 1a. Akk computation: kg_pos @ kg_neg^T -> [B,H,NT,BT,BT]
# Actually done via token-parallel Triton kernel, but the equivalent matmul is:
a = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
b = torch.randn(B, H, NT, K, BT, device=device, dtype=dtype)
t = bench("Akk: [B,H,NT,BT,K]@[B,H,NT,K,BT]", lambda: torch.matmul(a, b))
results.append(("Akk (precompute)", f"[{B},{H},{NT},{BT},{K}]@[{B},{H},{NT},{K},{BT}]", t))
print(f"  Akk: {t:.0f} us")

# 1b. invM @ rhs_kg -> w5: [B,H,NT,BT,BT] @ [B,H,NT,BT,K] -> [B,H,NT,BT,K]
invM = torch.randn(B, H, NT, BT, BT, device=device, dtype=dtype)
rhs = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
t = bench("w5=invM@rhs: [B,H,NT,BT,BT]@[B,H,NT,BT,K]", lambda: torch.matmul(invM, rhs))
results.append(("w5 solve (precompute)", f"[{B},{H},{NT},{BT},{BT}]@[{B},{H},{NT},{BT},{K}]", t))
print(f"  w5=invM@rhs: {t:.0f} us")

# 1c. Aqk5 = qg5 @ kg_neg5^T: [B,H,NT,BT,K] @ [B,H,NT,K,BT] -> [B,H,NT,BT,BT]
t = bench("Aqk5: [B,H,NT,BT,K]@[B,H,NT,K,BT]", lambda: torch.matmul(a, b))
results.append(("Aqk5 (precompute)", f"same as Akk", t))
print(f"  Aqk5: {t:.0f} us")

# 1d. o_intra_u5 = Aqk5 @ u5: [B,H,NT,BT,BT] @ [B,H,NT,BT,V]
u5 = torch.randn(B, H, NT, BT, V, device=device, dtype=dtype)
t = bench("o_intra_u5: [B,H,NT,BT,BT]@[B,H,NT,BT,V]", lambda: torch.matmul(invM, u5))
results.append(("o_intra_u5 (precompute)", f"[{B},{H},{NT},{BT},{BT}]@[{B},{H},{NT},{BT},{V}]", t))
print(f"  o_intra_u5: {t:.0f} us")

# 1e. Aqk_w5 = Aqk5 @ w5: [B,H,NT,BT,BT] @ [B,H,NT,BT,K]
t = bench("Aqk_w5: [B,H,NT,BT,BT]@[B,H,NT,BT,K]", lambda: torch.matmul(invM, rhs))
results.append(("Aqk_w5 (precompute)", f"same as w5 solve", t))
print(f"  Aqk_w5: {t:.0f} us")

del a, b, invM, rhs, u5

# ============================================================================
# 2. MAIN LOOP (runs NT=32 times per forward)
# ============================================================================
print("\n--- MAIN LOOP (runs NT=32 times, showing per-iteration cost) ---")

# 2a. ULTRA_FUSE: wqa @ S: [B,H,3*BT,K] @ [B,H,K,V] -> [B,H,3*BT,V]
# This is THE critical matmul - runs 32 times
wqa = torch.randn(B, H, 3*BT, K, device=device, dtype=dtype)
S = torch.randn(B, H, K, V, device=device, dtype=torch.float32)  # state is fp32
t = bench("wqa@S: [B,H,3*BT,K]@[B,H,K,V]", lambda: torch.matmul(wqa, S))
results.append(("wqa@S (loop x32)", f"[{B},{H},{3*BT},{K}]@[{B},{H},{K},{V}]", t))
print(f"  wqa@S: {t:.0f} us  (x32 = {t*32/1000:.1f} ms)")

# 2a-alt. What if we use bf16 for S too?
S_bf16 = S.to(dtype)
t_bf16 = bench("wqa@S(bf16): [B,H,3*BT,K]@[B,H,K,V]", lambda: torch.matmul(wqa, S_bf16))
results.append(("wqa@S bf16 (loop x32)", f"same shape, bf16 state", t_bf16))
print(f"  wqa@S(bf16): {t_bf16:.0f} us  (x32 = {t_bf16*32/1000:.1f} ms)")

# 2b. State update: kg_T @ v_new: [B,H,K,BT] @ [B,H,BT,V] -> [B,H,K,V]
kg_T = torch.randn(B, H, K, BT, device=device, dtype=torch.float32)
v_new = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
t = bench("kg_T@v_new: [B,H,K,BT]@[B,H,BT,V]", lambda: torch.matmul(kg_T, v_new))
results.append(("state update matmul (loop x32)", f"[{B},{H},{K},{BT}]@[{B},{H},{BT},{V}]", t))
print(f"  kg_T@v_new: {t:.0f} us  (x32 = {t*32/1000:.1f} ms)")

# 2b-alt. State update with baddbmm (fused S*exp_g + kg_T@v_new)
exp_g = torch.randn(BH, K, 1, device=device, dtype=torch.float32)
S_flat = torch.randn(BH, K, V, device=device, dtype=torch.float32)
kg_T_flat = kg_T.view(BH, K, BT)
v_new_flat = v_new.view(BH, BT, V)
def state_update_separate():
    S_flat.mul_(exp_g)
    torch.baddbmm(S_flat, kg_T_flat, v_new_flat, beta=1.0, alpha=1.0, out=S_flat)
t_baddbmm = bench("baddbmm state update", state_update_separate)
results.append(("state update baddbmm (loop x32)", f"[{BH},{K},{V}] fused", t_baddbmm))
print(f"  baddbmm state: {t_baddbmm:.0f} us  (x32 = {t_baddbmm*32/1000:.1f} ms)")

# 2b-alt2. State update standard (autograd-safe, what training actually uses)
S2 = torch.randn(B, H, K, V, device=device, dtype=torch.float32, requires_grad=True)
exp_g2 = torch.randn(B, H, K, 1, device=device, dtype=torch.float32)
kg_T2 = torch.randn(B, H, K, BT, device=device, dtype=torch.float32)
v_new2 = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
t_std = bench("S*exp_g+matmul (autograd)", lambda: S2 * exp_g2 + torch.matmul(kg_T2, v_new2))
results.append(("state update autograd (loop x32)", f"[{B},{H},{K},{V}] standard", t_std))
print(f"  S*exp_g+matmul: {t_std:.0f} us  (x32 = {t_std*32/1000:.1f} ms)")

del wqa, S, S_bf16, kg_T, v_new, exp_g, S_flat, kg_T_flat, v_new_flat

# ============================================================================
# 3. npu_bmmV2 vs torch.matmul comparison
# ============================================================================
print("\n--- npu_bmmV2 vs torch.matmul ---")

# Test on the critical wqa@S shape
wqa = torch.randn(B, H, 3*BT, K, device=device, dtype=dtype)
S = torch.randn(B, H, K, V, device=device, dtype=dtype)

t_matmul = bench("torch.matmul", lambda: torch.matmul(wqa, S))
t_bmmv2 = bench("npu_bmmV2", lambda: torch_npu.npu_bmmV2(wqa, S, []))
print(f"  wqa@S [{B},{H},{3*BT},{K}]@[{B},{H},{K},{V}]:")
print(f"    torch.matmul: {t_matmul:.0f} us")
print(f"    npu_bmmV2:    {t_bmmv2:.0f} us")
print(f"    speedup:      {t_matmul/t_bmmv2:.2f}x")

# Test on state update shape
kg_T = torch.randn(B, H, K, BT, device=device, dtype=dtype)
v_new = torch.randn(B, H, BT, V, device=device, dtype=dtype)
t_matmul2 = bench("torch.matmul", lambda: torch.matmul(kg_T, v_new))
t_bmmv2_2 = bench("npu_bmmV2", lambda: torch_npu.npu_bmmV2(kg_T, v_new, []))
print(f"  kg_T@v_new [{B},{H},{K},{BT}]@[{B},{H},{BT},{V}]:")
print(f"    torch.matmul: {t_matmul2:.0f} us")
print(f"    npu_bmmV2:    {t_bmmv2_2:.0f} us")
print(f"    speedup:      {t_matmul2/t_bmmv2_2:.2f}x")

# Test on precompute shape (large batch matmul)
a = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
b = torch.randn(B, H, NT, K, BT, device=device, dtype=dtype)
t_matmul3 = bench("torch.matmul", lambda: torch.matmul(a, b))
t_bmmv2_3 = bench("npu_bmmV2", lambda: torch_npu.npu_bmmV2(a, b, []))
print(f"  precompute [{B},{H},{NT},{BT},{K}]@[{B},{H},{NT},{K},{BT}]:")
print(f"    torch.matmul: {t_matmul3:.0f} us")
print(f"    npu_bmmV2:    {t_bmmv2_3:.0f} us")
print(f"    speedup:      {t_matmul3/t_bmmv2_3:.2f}x")

del wqa, S, kg_T, v_new, a, b

# ============================================================================
# 4. FRACTAL_NZ format vs ND format for matmul
# ============================================================================
print("\n--- Format: ND vs FRACTAL_NZ ---")

# The key question: does FRACTAL_NZ format help for our small GEMM shapes?
# K=V=56 is NOT aligned to 16 (56 = 3.5 * 16), which may cause padding overhead
# BT=64 IS aligned to 16

# Test with K=56 (not 16-aligned) vs K=64 (16-aligned)
for k_test in [56, 64]:
    wqa = torch.randn(BH, 3*BT, k_test, device=device, dtype=dtype)
    S = torch.randn(BH, k_test, V, device=device, dtype=dtype)
    t = bench(f"K={k_test}", lambda: torch.matmul(wqa, S))
    print(f"  wqa@S with K={k_test}: {t:.0f} us  (K%16={k_test%16})")
    del wqa, S

# ============================================================================
# 5. Element-wise ops in the loop
# ============================================================================
print("\n--- Element-wise ops (per iteration) ---")

un = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
w_S = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
o_inter = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
o_intra_u = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
Aqk_w_S = torch.randn(B, H, BT, V, device=device, dtype=torch.float32)
exp_g = torch.randn(B, H, K, 1, device=device, dtype=torch.float32)
S = torch.randn(B, H, K, V, device=device, dtype=torch.float32)

t_sub = bench("v_new = un - w_S", lambda: un - w_S)
t_add3 = bench("o = o_inter + o_intra_u - Aqk_w_S", lambda: o_inter + o_intra_u - Aqk_w_S)
t_mul = bench("S * exp_g", lambda: S * exp_g)

print(f"  v_new = un - w_S:                    {t_sub:.0f} us  (x32 = {t_sub*32/1000:.1f} ms)")
print(f"  o = o_inter + o_intra_u - Aqk_w_S:   {t_add3:.0f} us  (x32 = {t_add3*32/1000:.1f} ms)")
print(f"  S * exp_g:                            {t_mul:.0f} us  (x32 = {t_mul*32/1000:.1f} ms)")

# ============================================================================
# 6. torch.cat and torch.unbind overhead
# ============================================================================
print("\n--- torch.cat / unbind overhead ---")

w5 = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
qg5 = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)
Aqk_w5 = torch.randn(B, H, NT, BT, K, device=device, dtype=dtype)

t_cat = bench("cat([w5,qg5,Aqk_w5], dim=3)", lambda: torch.cat([w5, qg5, Aqk_w5], dim=3))
print(f"  cat 3 tensors [B,H,NT,BT,K] -> [B,H,NT,3*BT,K]: {t_cat:.0f} us")

wqa5 = torch.cat([w5, qg5, Aqk_w5], dim=3)
t_unbind = bench("unbind(wqa5, dim=2)", lambda: torch.unbind(wqa5, dim=2))
print(f"  unbind [B,H,NT,3*BT,K] along dim=2: {t_unbind:.0f} us")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY: Estimated forward time breakdown")
print("=" * 80)

total_precompute = 0
total_loop = 0
for name, shape, t in results:
    if "precompute" in name:
        total_precompute += t
        print(f"  {name:40s}: {t:8.0f} us")
    elif "loop" in name:
        total_loop += t * 32
        print(f"  {name:40s}: {t:8.0f} us x32 = {t*32/1000:.1f} ms")

print(f"\n  Total precompute GEMMs: {total_precompute/1000:.1f} ms")
print(f"  Total loop GEMMs (x32): {total_loop/1000:.1f} ms")
print(f"  Grand total GEMM time:  {(total_precompute + total_loop)/1000:.1f} ms")
print(f"  (Actual measured fwd: ~21.2 ms, so GEMM fraction = {(total_precompute + total_loop)/1000/21.2*100:.0f}%)")
