"""Profile pipeline_v2 vs autograd at H=128 with multiple iterations for stable timing."""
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
import torch, torch_npu
torch.npu.set_device(0)

B, T, H, K, V, BT = 2, 2048, 128, 56, 56, 64
scale = K ** -0.5
dtype = torch.bfloat16
N_ITER = 5

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
k = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
v = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1
g = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.02
beta = torch.randn(B, T, H, device="npu", dtype=dtype) * 0.1
do = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1

from importlib import reload
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod

for mode in ["autograd", "pipeline_v2"]:
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
    reload(opt_mod)
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_fn

    # Warmup (2 iters)
    for _ in range(2):
        qi = q.clone().requires_grad_(True)
        ki = k.clone().requires_grad_(True)
        vi = v.clone().requires_grad_(True)
        gi = g.clone().requires_grad_(True)
        bi = beta.clone().requires_grad_(True)
        oi, _ = kda_fn(qi, ki, vi, gi, bi, scale=scale, chunk_size=BT)
        (oi * do).sum().backward()
        del oi, qi, ki, vi, gi, bi
    torch.npu.synchronize()

    fwd_times = []
    bwd_times = []
    for _ in range(N_ITER):
        qi = q.clone().requires_grad_(True)
        ki = k.clone().requires_grad_(True)
        vi = v.clone().requires_grad_(True)
        gi = g.clone().requires_grad_(True)
        bi = beta.clone().requires_grad_(True)

        torch.npu.synchronize()
        t0 = time.time()
        oi, _ = kda_fn(qi, ki, vi, gi, bi, scale=scale, chunk_size=BT)
        torch.npu.synchronize()
        fwd_times.append(time.time() - t0)

        torch.npu.synchronize()
        t0 = time.time()
        (oi * do).sum().backward()
        torch.npu.synchronize()
        bwd_times.append(time.time() - t0)

        del oi, qi, ki, vi, gi, bi
    torch.npu.empty_cache()

    fwd_avg = sum(fwd_times) / len(fwd_times) * 1000
    bwd_avg = sum(bwd_times) / len(bwd_times) * 1000
    print(f"{mode:15s}: fwd={fwd_avg:.1f}ms, bwd={bwd_avg:.1f}ms, total={fwd_avg+bwd_avg:.1f}ms")

print("\nDone.")
