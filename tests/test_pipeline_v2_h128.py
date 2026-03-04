"""Test pipeline_v2 with H=128 (matching distributed training config).
Uses realistic input scales (matching integration test that passes).
"""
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

def cos_sim(a, b):
    af = a.float().flatten()
    bf = b.float().flatten()
    return torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()

def test_h128():
    B, T, H, K = 2, 2048, 128, 56
    V = K
    BT = 64
    scale = K ** -0.5
    dtype = torch.bfloat16

    print(f"=== H=128 Test: B={B}, T={T}, H={H}, K={K}, BT={BT} ===")
    print(f"Tensor size per input: {B*T*H*K*2/1e6:.1f} MB (bf16)")

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device="npu", dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1

    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

    # --- Autograd baseline ---
    print("\n[1] Autograd baseline...")
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    q1 = q.clone().requires_grad_(True)
    k1 = k.clone().requires_grad_(True)
    v1 = v.clone().requires_grad_(True)
    g1 = g.clone().requires_grad_(True)
    b1 = beta.clone().requires_grad_(True)

    # Warmup
    o_w, _ = chunk_kda_optimized(q1, k1, v1, g1, b1, scale=scale, chunk_size=BT)
    (o_w * do).sum().backward()
    del o_w
    q1.grad, k1.grad, v1.grad, g1.grad, b1.grad = None, None, None, None, None
    torch.npu.synchronize()

    t0 = time.time()
    o1, _ = chunk_kda_optimized(q1, k1, v1, g1, b1, scale=scale, chunk_size=BT)
    torch.npu.synchronize()
    t_fwd_auto = time.time() - t0

    t0 = time.time()
    (o1 * do).sum().backward()
    torch.npu.synchronize()
    t_bwd_auto = time.time() - t0

    ref_grads = {
        "dq": q1.grad.clone(), "dk": k1.grad.clone(), "dv": v1.grad.clone(),
        "dg": g1.grad.clone(), "dbeta": b1.grad.clone(),
    }
    print(f"  fwd={t_fwd_auto*1000:.1f}ms, bwd={t_bwd_auto*1000:.1f}ms, "
          f"total={( t_fwd_auto+t_bwd_auto)*1000:.1f}ms")
    print(f"  o1 nan={torch.isnan(o1).any().item()}, abs_max={o1.float().abs().max():.4e}")
    del o1, q1, k1, v1, g1, b1
    torch.npu.empty_cache()

    # --- Pipeline v2 ---
    print("\n[2] Pipeline v2...")
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
    # Need to reimport to pick up env change
    from importlib import reload
    import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod
    reload(opt_mod)
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda2

    q2 = q.clone().requires_grad_(True)
    k2 = k.clone().requires_grad_(True)
    v2 = v.clone().requires_grad_(True)
    g2 = g.clone().requires_grad_(True)
    b2 = beta.clone().requires_grad_(True)

    # Warmup
    o_w2, _ = kda2(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
    (o_w2 * do).sum().backward()
    del o_w2
    q2.grad, k2.grad, v2.grad, g2.grad, b2.grad = None, None, None, None, None
    torch.npu.synchronize()

    t0 = time.time()
    o2, _ = kda2(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
    torch.npu.synchronize()
    t_fwd_pv2 = time.time() - t0

    t0 = time.time()
    (o2 * do).sum().backward()
    torch.npu.synchronize()
    t_bwd_pv2 = time.time() - t0

    pv2_grads = {
        "dq": q2.grad.clone(), "dk": k2.grad.clone(), "dv": v2.grad.clone(),
        "dg": g2.grad.clone(), "dbeta": b2.grad.clone(),
    }
    print(f"  fwd={t_fwd_pv2*1000:.1f}ms, bwd={t_bwd_pv2*1000:.1f}ms, "
          f"total={(t_fwd_pv2+t_bwd_pv2)*1000:.1f}ms")
    print(f"  o2 nan={torch.isnan(o2).any().item()}, abs_max={o2.float().abs().max():.4e}")

    # --- Compare ---
    print("\n[3] Comparison:")
    # Recompute autograd output for comparison (o1 was deleted)
    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
    reload(opt_mod)
    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda_a
    q_c = q.clone().requires_grad_(True)
    k_c = k.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    g_c = g.clone().requires_grad_(True)
    b_c = beta.clone().requires_grad_(True)
    o_ref, _ = kda_a(q_c, k_c, v_c, g_c, b_c, scale=scale, chunk_size=BT)
    o_cos = cos_sim(o_ref, o2)
    print(f"  output cos_sim: {o_cos:.6f}")

    all_pass = o_cos > 0.99
    for name in ["dq", "dk", "dv", "dg", "dbeta"]:
        ga = ref_grads[name]
        gp = pv2_grads[name]
        cs = cos_sim(ga, gp)
        nan_a = torch.isnan(ga).any().item()
        nan_p = torch.isnan(gp).any().item()
        status = "PASS" if cs > 0.99 and not nan_a and not nan_p else "FAIL"
        if status == "FAIL":
            all_pass = False
        print(f"  {name}: cos={cs:.6f}, nan_auto={nan_a}, nan_pv2={nan_p} [{status}]")

    # Performance summary
    speedup = (t_fwd_auto + t_bwd_auto) / (t_fwd_pv2 + t_bwd_pv2) if (t_fwd_pv2 + t_bwd_pv2) > 0 else 0
    print(f"\n[4] Performance:")
    print(f"  autograd:    fwd={t_fwd_auto*1000:.1f}ms + bwd={t_bwd_auto*1000:.1f}ms = {(t_fwd_auto+t_bwd_auto)*1000:.1f}ms")
    print(f"  pipeline_v2: fwd={t_fwd_pv2*1000:.1f}ms + bwd={t_bwd_pv2*1000:.1f}ms = {(t_fwd_pv2+t_bwd_pv2)*1000:.1f}ms")
    print(f"  speedup: {speedup:.2f}x")

    print(f"\n{'='*50}")
    print(f"RESULT: {'ALL PASS' if all_pass else 'FAIL'}")
    return all_pass

if __name__ == "__main__":
    ok = test_h128()
    sys.exit(0 if ok else 1)
