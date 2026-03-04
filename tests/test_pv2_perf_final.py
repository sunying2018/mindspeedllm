"""Performance comparison: pipeline_v2 vs autograd with realistic inputs."""
import os, sys, time
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_ALLOW_FUSED_INTER_SOLVE_TRAINING"] = "1"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_CHUNK_STATE"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch_npu, torch.nn.functional as F
from einops import rearrange
torch.npu.set_device(0)

from megatron.ext.fla_kda.layers.kda import KimiDeltaAttention

hidden_size = 7168; head_dim = 56; num_heads = 128; B = 2; T = 2048; BT = 64
dtype = torch.bfloat16; scale = head_dim ** -0.5

torch.manual_seed(42)
layer = KimiDeltaAttention(hidden_size=hidden_size, head_dim=head_dim, num_heads=num_heads,
    num_v_heads=num_heads, mode='chunk', use_short_conv=True, norm_eps=1e-5, layer_idx=0).to("npu").to(dtype)

torch.manual_seed(123)
hs = torch.randn(B, T, hidden_size, device="npu", dtype=dtype) * 0.01

with torch.no_grad():
    q = F.silu(layer.q_proj(hs)); k = F.silu(layer.k_proj(hs)); v = F.silu(layer.v_proj(hs))
    g_raw = layer.f_proj_up(layer.f_proj_down(hs)); beta_raw = layer.b_proj(hs).sigmoid()
    q = rearrange(q, 'b t (h d) -> b t h d', d=head_dim); k = rearrange(k, 'b t (h d) -> b t h d', d=head_dim)
    v = rearrange(v, 'b t (h d) -> b t h d', d=head_dim); g_raw = rearrange(g_raw, 'b t (h d) -> b t h d', d=head_dim)
    A = layer.A_log.exp().to(g_raw.dtype); dt_bias = rearrange(layer.dt_bias.to(g_raw.dtype), '(h d) -> h d', d=head_dim)
    g_raw = g_raw + dt_bias; g = -A.view(1, 1, -1, 1) * F.softplus(g_raw)
    q = F.normalize(q, p=2, dim=-1); k = F.normalize(k, p=2, dim=-1)

do = torch.randn(B, T, num_heads, head_dim, device="npu", dtype=dtype) * 300

import importlib
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod

def bench_mode(mode, warmup=3, iters=10):
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
    importlib.reload(opt_mod)
    
    # Warmup
    for _ in range(warmup):
        q_t = q.clone().requires_grad_(True)
        k_t = k.clone().requires_grad_(True)
        v_t = v.clone().requires_grad_(True)
        g_t = g.clone().requires_grad_(True)
        b_t = beta_raw.clone().requires_grad_(True)
        o, _ = opt_mod.chunk_kda_optimized(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
        o.backward(do)
        torch.npu.synchronize()
    
    # Benchmark
    fwd_times = []
    bwd_times = []
    total_times = []
    for _ in range(iters):
        q_t = q.clone().requires_grad_(True)
        k_t = k.clone().requires_grad_(True)
        v_t = v.clone().requires_grad_(True)
        g_t = g.clone().requires_grad_(True)
        b_t = beta_raw.clone().requires_grad_(True)
        
        torch.npu.synchronize()
        t0 = time.perf_counter()
        o, _ = opt_mod.chunk_kda_optimized(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
        torch.npu.synchronize()
        t1 = time.perf_counter()
        o.backward(do)
        torch.npu.synchronize()
        t2 = time.perf_counter()
        
        fwd_times.append((t1 - t0) * 1000)
        bwd_times.append((t2 - t1) * 1000)
        total_times.append((t2 - t0) * 1000)
    
    fwd_avg = sum(fwd_times) / len(fwd_times)
    bwd_avg = sum(bwd_times) / len(bwd_times)
    total_avg = sum(total_times) / len(total_times)
    return fwd_avg, bwd_avg, total_avg

print("=== Performance: pipeline_v2 vs autograd ===")
for mode in ["autograd", "pipeline_v2"]:
    fwd, bwd, total = bench_mode(mode)
    print(f"  {mode:15s}: fwd={fwd:.1f}ms, bwd={bwd:.1f}ms, total={total:.1f}ms")

# Compute speedup
fwd_a, bwd_a, total_a = bench_mode("autograd")
fwd_p, bwd_p, total_p = bench_mode("pipeline_v2")
print(f"\n  Speedup (pv2/autograd):")
print(f"    fwd: {fwd_a/fwd_p:.2f}x")
print(f"    bwd: {bwd_a/bwd_p:.2f}x")
print(f"    total: {total_a/total_p:.2f}x")

print("\nDone.")
