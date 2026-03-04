"""Debug NaN in pipeline_v2 backward - simulate training data distributions.

The key insight: training uses model weights that may have different distributions
than our test data. We need to find what input ranges cause NaN in backward.
"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_PIPELINE_V2_DEBUG"] = "1"


def test(B=2, T=2048, H=4, K=56, V=56, BT=64, dtype=torch.bfloat16):
    """Test with various input distributions to find NaN trigger."""
    device = "npu"
    scale = K ** -0.5

    from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

    # Test different distributions
    configs = [
        # (name, q_std, k_std, v_std, g_std, beta_std, do_std)
        ("small",     0.1,  0.1,  0.1,  0.02, 0.1,  0.1),
        ("medium",    0.3,  0.3,  0.3,  0.05, 0.3,  0.3),
        ("large_g",   0.1,  0.1,  0.1,  0.1,  0.1,  0.1),
        ("large_beta",0.1,  0.1,  0.1,  0.02, 0.5,  0.1),
        ("large_do",  0.1,  0.1,  0.1,  0.02, 0.1,  1.0),
        ("large_qkv", 0.5,  0.5,  0.5,  0.02, 0.1,  0.1),
        ("xavier",    K**-0.5, K**-0.5, K**-0.5, 0.01, 0.1, 0.01),
        ("kaiming",   (2/K)**0.5, (2/K)**0.5, (2/K)**0.5, 0.01, 0.1, 0.01),
    ]

    for name, q_std, k_std, v_std, g_std, beta_std, do_std in configs:
        torch.manual_seed(42)
        q = torch.randn(B, T, H, K, device=device, dtype=dtype) * q_std
        k = torch.randn(B, T, H, K, device=device, dtype=dtype) * k_std
        v = torch.randn(B, T, H, V, device=device, dtype=dtype) * v_std
        g = torch.randn(B, T, H, K, device=device, dtype=dtype) * g_std
        beta = torch.randn(B, T, H, device=device, dtype=dtype) * beta_std
        do = torch.randn(B, T, H, V, device=device, dtype=dtype) * do_std

        # Test autograd first
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
        q1 = q.clone().requires_grad_(True)
        k1 = k.clone().requires_grad_(True)
        v1 = v.clone().requires_grad_(True)
        g1 = g.clone().requires_grad_(True)
        b1 = beta.clone().requires_grad_(True)
        o1, _ = chunk_kda_optimized(q1, k1, v1, g1, b1, scale=scale, chunk_size=BT)
        o1_nan = torch.isnan(o1).any().item()
        ag_grad_nan = False
        if not o1_nan:
            (o1 * do).sum().backward()
            ag_grad_nan = any(torch.isnan(x.grad).any().item() for x in [q1,k1,v1,g1,b1])

        # Test pipeline_v2
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
        q2 = q.clone().requires_grad_(True)
        k2 = k.clone().requires_grad_(True)
        v2 = v.clone().requires_grad_(True)
        g2 = g.clone().requires_grad_(True)
        b2 = beta.clone().requires_grad_(True)
        o2, _ = chunk_kda_optimized(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)
        o2_nan = torch.isnan(o2).any().item()
        pv_grad_nan = False
        if not o2_nan:
            (o2 * do).sum().backward()
            pv_grad_nan = any(torch.isnan(x.grad).any().item() for x in [q2,k2,v2,g2,b2])
            if pv_grad_nan:
                # Which grads have NaN?
                nan_grads = []
                for gname, p in [('dq',q2),('dk',k2),('dv',v2),('dg',g2),('db',b2)]:
                    if torch.isnan(p.grad).any().item():
                        nan_grads.append(gname)
                print(f"  {name:15s}: pipeline_v2 NaN in grads: {nan_grads}")
            else:
                print(f"  {name:15s}: BOTH OK")
        else:
            ag_status = "NaN_fwd" if o1_nan else ("NaN_bwd" if ag_grad_nan else "OK")
            print(f"  {name:15s}: fwd NaN (autograd={ag_status})")


if __name__ == "__main__":
    test()
