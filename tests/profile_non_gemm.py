#!/usr/bin/env python3
"""Profile non-GEMM overhead in KDA forward to understand the 76% non-GEMM time.

GEMM profiling showed only 5.1ms out of 21.2ms forward is GEMM.
This script profiles the other components:
- Triton kernel launches (token-parallel, fused_inter_solve)
- Python loop overhead (32 iterations)
- Memory allocation / tensor creation
- cumsum, exp, clamp operations
- reshape/permute/contiguous operations
"""
import os, sys, time

os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_FUSE_WQ_MATMUL"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_USE_MUL_MASK"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_USE_UNBIND"] = "1"
os.environ["FLA_KDA_USE_BADDBMM"] = "1"

import torch
import torch_npu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 2, 2048, 64, 56, 56
BT = 64
NT = T // BT
scale = K ** -0.5
device = 'npu'
dtype = torch.bfloat16

torch.manual_seed(42)

def bench(name, fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.time() - t0) / iters * 1e6  # us

print("=" * 70)
print("Non-GEMM Overhead Profiling")
print(f"B={B}, T={T}, H={H}, K={K}, V={V}, BT={BT}, NT={NT}")
print("=" * 70)

# ============================================================================
# 1. Reshape/permute operations (precompute phase)
# ============================================================================
print("\n--- Reshape/Permute (precompute, runs once) ---")

q = torch.randn(B, T, H, K, device=device, dtype=dtype)
t = bench("q.reshape.permute", lambda: q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4))
print(f"  q.reshape(B,NT,BT,H,K).permute(0,3,1,2,4): {t:.0f} us")

q5 = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
t = bench("q5.float()", lambda: q5.float())
print(f"  q5.float() [B,H,NT,BT,K]: {t:.0f} us")

# ============================================================================
# 2. cumsum + exp (precompute phase)
# ============================================================================
print("\n--- cumsum + exp (precompute, runs once) ---")

g5f = torch.randn(B, H, NT, BT, K, device=device, dtype=torch.float32)
t_cumsum = bench("g5f.cumsum(dim=-2)", lambda: g5f.cumsum(dim=-2))
print(f"  g5f.cumsum(dim=-2) [B,H,NT,BT,K]: {t_cumsum:.0f} us")

gcs5 = g5f.cumsum(dim=-2)
t_clamp = bench("torch.clamp(gcs5)", lambda: torch.clamp(gcs5, min=-50.0, max=50.0))
print(f"  torch.clamp(gcs5): {t_clamp:.0f} us")

gcs5_c = torch.clamp(gcs5, min=-50.0, max=50.0)
t_exp = bench("torch.exp(gcs5_c)", lambda: torch.exp(gcs5_c))
print(f"  torch.exp(gcs5_c): {t_exp:.0f} us")

# ============================================================================
# 3. Triton kernel launches (token-parallel + fused_inter_solve)
# ============================================================================
print("\n--- Triton Kernels (precompute, runs once) ---")

from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K).contiguous()
beta = torch.randn(B, T, H, device=device, dtype=dtype).sigmoid()
BC = 16

# Token-parallel kernel
Aqk_diag = torch.zeros((B, T, H, BT), device=device, dtype=dtype)
Akkd = torch.zeros((B, T, H, BC), device=device, dtype=torch.float32)

# Warmup
for _ in range(3):
    chunk_kda_fwd_intra_token_parallel(
        q=q, k=q, gk=g_cumsum, beta=beta,
        Aqk=Aqk_diag, Akk=Akkd,
        scale=scale, chunk_size=BT, sub_chunk_size=BC,
    )
torch.npu.synchronize()

t_tp = bench("token_parallel", lambda: chunk_kda_fwd_intra_token_parallel(
    q=q, k=q, gk=g_cumsum, beta=beta,
    Aqk=Aqk_diag, Akk=Akkd,
    scale=scale, chunk_size=BT, sub_chunk_size=BC,
), warmup=3, iters=10)
print(f"  token_parallel kernel: {t_tp:.0f} us ({t_tp/1000:.1f} ms)")

# Fused inter+solve kernel
Akk_out = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)

for _ in range(3):
    chunk_kda_fwd_inter_solve_fused_npu(
        q=q, k=q, g=g_cumsum, beta=beta,
        Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
        chunk_size=BT, sub_chunk_size=BC,
    )
torch.npu.synchronize()

t_fis = bench("fused_inter_solve", lambda: chunk_kda_fwd_inter_solve_fused_npu(
    q=q, k=q, g=g_cumsum, beta=beta,
    Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
    chunk_size=BT, sub_chunk_size=BC,
), warmup=3, iters=10)
print(f"  fused_inter_solve kernel: {t_fis:.0f} us ({t_fis/1000:.1f} ms)")

# ============================================================================
# 4. invM reshape + matmul (w5/u5 computation)
# ============================================================================
print("\n--- invM reshape + w5/u5 matmul (precompute, runs once) ---")

Akk_inv_raw = Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous()
t_reshape = bench("Akk reshape+permute+contiguous", 
    lambda: Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous())
print(f"  Akk reshape+permute+contiguous: {t_reshape:.0f} us")

invM = Akk_inv_raw.float()
k5f = torch.randn(B, H, NT, BT, K, device=device, dtype=torch.float32)
b5f = torch.randn(B, H, NT, BT, device=device, dtype=torch.float32)
gexp5 = torch.randn(B, H, NT, BT, K, device=device, dtype=torch.float32)
rhs_kg5 = k5f * gexp5 * b5f.unsqueeze(-1)

t_w5 = bench("w5 = invM @ rhs_kg5", lambda: torch.matmul(invM, rhs_kg5))
print(f"  w5 = invM @ rhs_kg5: {t_w5:.0f} us")

# ============================================================================
# 5. Python loop overhead (empty loop vs with ops)
# ============================================================================
print("\n--- Python Loop Overhead ---")

# Empty Python loop
def empty_loop():
    for n in range(NT):
        pass

t_empty = bench("empty loop (32 iters)", empty_loop)
print(f"  Empty Python loop (32 iters): {t_empty:.0f} us")

# Loop with just tensor indexing (unbind access)
wqa5 = torch.randn(B, H, NT, 3*BT, K, device=device, dtype=dtype)
wqa_list = torch.unbind(wqa5, dim=2)
S = torch.randn(B, H, K, V, device=device, dtype=torch.float32)

def loop_with_matmul():
    s = S.clone()
    for n in range(NT):
        wqa = wqa_list[n]
        wqa_S = torch.matmul(wqa, s)
    return wqa_S

t_loop_matmul = bench("loop: 32x matmul only", loop_with_matmul, warmup=3, iters=10)
print(f"  Loop with 32x matmul: {t_loop_matmul:.0f} us ({t_loop_matmul/1000:.1f} ms)")

# Loop with matmul + state update (the actual hot path)
kg_T_list = [torch.randn(B, H, K, BT, device=device, dtype=torch.float32) for _ in range(NT)]
v_new_list = [torch.randn(B, H, BT, V, device=device, dtype=torch.float32) for _ in range(NT)]
exp_g_list = [torch.randn(B, H, K, 1, device=device, dtype=torch.float32) for _ in range(NT)]
o_intra_u_list = [torch.randn(B, H, BT, V, device=device, dtype=torch.float32) for _ in range(NT)]
un_list = [torch.randn(B, H, BT, V, device=device, dtype=torch.float32) for _ in range(NT)]

def loop_full():
    s = S.clone()
    chunks = []
    for n in range(NT):
        wqa = wqa_list[n]
        wqa_S = torch.matmul(wqa, s)
        w_S = wqa_S[:, :, :BT]
        o_inter = wqa_S[:, :, BT:2*BT]
        Aqk_w_S = wqa_S[:, :, 2*BT:]
        v_new = un_list[n] - w_S
        o_chunk = o_inter + o_intra_u_list[n] - Aqk_w_S
        chunks.append(o_chunk)
        s = s * exp_g_list[n] + torch.matmul(kg_T_list[n], v_new)
    return torch.stack(chunks, dim=2)

t_loop_full = bench("loop: full (matmul+state+elemwise)", loop_full, warmup=3, iters=10)
print(f"  Loop full (matmul+state+elemwise): {t_loop_full:.0f} us ({t_loop_full/1000:.1f} ms)")

# ============================================================================
# 6. Final reshape (output)
# ============================================================================
print("\n--- Output reshape ---")

o_stacked = torch.randn(B, H, NT, BT, V, device=device, dtype=torch.float32)
t_out = bench("permute+reshape+to(bf16)", 
    lambda: o_stacked.permute(0, 2, 3, 1, 4).reshape(B, T, H, V).to(dtype))
print(f"  output permute+reshape+cast: {t_out:.0f} us")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("ESTIMATED FORWARD BREAKDOWN (total ~21.2ms)")
print("=" * 70)

# Precompute phase
precompute_total = t_tp + t_fis + t_reshape + t_w5 * 2  # w5 and u5
print(f"  Triton token_parallel:     {t_tp/1000:6.1f} ms")
print(f"  Triton fused_inter_solve:  {t_fis/1000:6.1f} ms")
print(f"  Akk reshape:               {t_reshape/1000:6.1f} ms")
print(f"  w5/u5 matmul (x2):         {t_w5*2/1000:6.1f} ms")
print(f"  cumsum+clamp+exp:          {(t_cumsum+t_clamp+t_exp)/1000:6.1f} ms")
print(f"  Precompute subtotal:       {precompute_total/1000:6.1f} ms")
print(f"")
print(f"  Main loop (32 iters):      {t_loop_full/1000:6.1f} ms")
print(f"  Output reshape:            {t_out/1000:6.1f} ms")
print(f"  ---")
total_est = precompute_total + (t_cumsum+t_clamp+t_exp) + t_loop_full + t_out
print(f"  Estimated total:           {total_est/1000:6.1f} ms")
print(f"  Actual measured:           ~21.2 ms")
print(f"  Unaccounted:               {(21200 - total_est)/1000:6.1f} ms (Python overhead, autograd graph, etc.)")
