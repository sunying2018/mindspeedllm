#!/usr/bin/env python3
"""Profile autograd backward to understand where time is spent.

This profiles the ACTUAL autograd backward path used in training (34.8 TFLOP/s config).
Goal: understand if manual backward has any hope of being faster.
"""
import sys, os, time
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
os.environ["FLA_KDA_USE_FUSED_CHUNK_STATE"] = "1"
os.environ["FLA_KDA_FUSE_WQ_MATMUL"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_USE_MUL_MASK"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_USE_UNBIND"] = "1"
os.environ["FLA_KDA_USE_BADDBMM"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED_V2"] = "1"
os.environ["FLA_KDA_BWD_DAV_BATCHED"] = "1"
os.environ["FLA_KDA_BWD_DBETA_BATCHED"] = "1"

import torch
import torch_npu
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

# Training-scale sizes: B=MBS*num_microbatches_per_pp_stage, but per-layer is MBS=2
# Per GPU: H=64 (128/TP=2), K=V=56, T=2048, B=2
B, T, H, K, V = 2, 2048, 64, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.1
beta = torch.randn(B, T, H, device=device, dtype=torch.bfloat16).sigmoid().requires_grad_(True)

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

# Warmup
for _ in range(3):
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    b2 = beta.detach().clone().requires_grad_(True)
    o, _ = chunk_kda_optimized(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
    loss = o.sum()
    loss.backward()
    torch.npu.synchronize()

# Profile autograd forward+backward
print("=" * 60)
print("Profiling AUTOGRAD mode (current best: 34.8 TFLOP/s)")
print("=" * 60)

os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
timings = []
for i in range(5):
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    b2 = beta.detach().clone().requires_grad_(True)
    torch.npu.synchronize()
    
    t0 = time.time()
    o, _ = chunk_kda_optimized(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
    torch.npu.synchronize()
    t_fwd = time.time() - t0
    
    t1 = time.time()
    o.sum().backward()
    torch.npu.synchronize()
    t_bwd = time.time() - t1
    
    t_total = t_fwd + t_bwd
    timings.append((t_fwd, t_bwd, t_total))
    print(f"  iter {i}: fwd={t_fwd*1000:.1f}ms, bwd={t_bwd*1000:.1f}ms, total={t_total*1000:.1f}ms")

avg_fwd = sum(t[0] for t in timings) / len(timings)
avg_bwd = sum(t[1] for t in timings) / len(timings)
avg_total = sum(t[2] for t in timings) / len(timings)
print(f"\n  AVG: fwd={avg_fwd*1000:.1f}ms, bwd={avg_bwd*1000:.1f}ms, total={avg_total*1000:.1f}ms")
print(f"  bwd/fwd ratio: {avg_bwd/avg_fwd:.2f}x")
print(f"  bwd fraction: {avg_bwd/avg_total*100:.1f}%")

# Check grad norms
gn_q = q2.grad.float().norm().item()
gn_k = k2.grad.float().norm().item()
gn_v = v2.grad.float().norm().item()
gn_g = g2.grad.float().norm().item()
gn_b = b2.grad.float().norm().item()
print(f"\n  Grad norms: q={gn_q:.2f}, k={gn_k:.2f}, v={gn_v:.2f}, g={gn_g:.2f}, beta={gn_b:.2f}")

# Now profile manual mode for comparison
print("\n" + "=" * 60)
print("Profiling MANUAL mode (current: 29.9 TFLOP/s, grad_norm explosion)")
print("=" * 60)

os.environ["FLA_KDA_OPTIMIZED_BWD"] = "manual"
timings_m = []
for i in range(5):
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    b2 = beta.detach().clone().requires_grad_(True)
    torch.npu.synchronize()
    
    t0 = time.time()
    o, _ = chunk_kda_optimized(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
    torch.npu.synchronize()
    t_fwd = time.time() - t0
    
    t1 = time.time()
    o.sum().backward()
    torch.npu.synchronize()
    t_bwd = time.time() - t1
    
    t_total = t_fwd + t_bwd
    timings_m.append((t_fwd, t_bwd, t_total))
    print(f"  iter {i}: fwd={t_fwd*1000:.1f}ms, bwd={t_bwd*1000:.1f}ms, total={t_total*1000:.1f}ms")

avg_fwd_m = sum(t[0] for t in timings_m) / len(timings_m)
avg_bwd_m = sum(t[1] for t in timings_m) / len(timings_m)
avg_total_m = sum(t[2] for t in timings_m) / len(timings_m)
print(f"\n  AVG: fwd={avg_fwd_m*1000:.1f}ms, bwd={avg_bwd_m*1000:.1f}ms, total={avg_total_m*1000:.1f}ms")
print(f"  bwd/fwd ratio: {avg_bwd_m/avg_fwd_m:.2f}x")
print(f"  bwd fraction: {avg_bwd_m/avg_total_m*100:.1f}%")

# Check grad norms for manual
gn_q_m = q2.grad.float().norm().item()
gn_k_m = k2.grad.float().norm().item()
gn_v_m = v2.grad.float().norm().item()
gn_g_m = g2.grad.float().norm().item()
gn_b_m = b2.grad.float().norm().item()
print(f"\n  Grad norms: q={gn_q_m:.2f}, k={gn_k_m:.2f}, v={gn_v_m:.2f}, g={gn_g_m:.2f}, beta={gn_b_m:.2f}")

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Autograd: fwd={avg_fwd*1000:.1f}ms, bwd={avg_bwd*1000:.1f}ms, total={avg_total*1000:.1f}ms")
print(f"  Manual:   fwd={avg_fwd_m*1000:.1f}ms, bwd={avg_bwd_m*1000:.1f}ms, total={avg_total_m*1000:.1f}ms")
print(f"  Manual overhead: fwd={((avg_fwd_m/avg_fwd)-1)*100:+.1f}%, bwd={((avg_bwd_m/avg_bwd)-1)*100:+.1f}%, total={((avg_total_m/avg_total)-1)*100:+.1f}%")
print(f"  Autograd bwd is {avg_bwd*1000:.1f}ms - this is the target to beat")
print(f"  Manual bwd is {avg_bwd_m*1000:.1f}ms - {avg_bwd_m/avg_bwd:.2f}x of autograd")
if avg_bwd_m > avg_bwd:
    overhead = (avg_bwd_m - avg_bwd) * 1000
    print(f"  Manual bwd overhead: {overhead:.1f}ms (from double forward cache + double forward)")
    print(f"  If we eliminate double forward: potential saving ~{avg_fwd*1000:.1f}ms")
    potential = avg_bwd_m * 1000 - avg_fwd * 1000  # rough estimate
    print(f"  Best-case manual bwd (no double fwd): ~{potential:.1f}ms vs autograd {avg_bwd*1000:.1f}ms")
