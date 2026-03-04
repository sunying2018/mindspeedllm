"""Debug NaN in pipeline_v2 backward during training.

Tests with various input scales to find where NaN appears.
"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_OINTRA_FULL"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
# Match training: clamp disabled
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"


def test_nan_hunt(B=2, T=2048, H=64, K=56, V=56, BT=64, dtype=torch.bfloat16):
    device = "npu"
    scale = K ** -0.5
    print(f"\n=== NaN Hunt: B={B}, T={T}, H={H}, K={K}, dtype={dtype} ===")

    # Use different random seeds and scales to stress-test
    for seed in [0, 42, 123]:
        for input_scale in [0.1, 0.5, 1.0, 2.0]:
            torch.manual_seed(seed)
            q = torch.randn(B, T, H, K, device=device, dtype=dtype) * input_scale
            k = torch.randn(B, T, H, K, device=device, dtype=dtype) * input_scale
            v = torch.randn(B, T, H, V, device=device, dtype=dtype) * input_scale
            g = torch.randn(B, T, H, K, device=device, dtype=dtype) * (input_scale * 0.2)
            beta = torch.randn(B, T, H, device=device, dtype=dtype) * input_scale
            do = torch.randn(B, T, H, V, device=device, dtype=dtype) * input_scale

            os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
            qi = q.clone().requires_grad_(True)
            ki = k.clone().requires_grad_(True)
            vi = v.clone().requires_grad_(True)
            gi = g.clone().requires_grad_(True)
            bi = beta.clone().requires_grad_(True)

            from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized
            try:
                o, _ = chunk_kda_optimized(qi, ki, vi, gi, bi, scale=scale, chunk_size=BT)
                o_nan = torch.isnan(o).any().item()
                loss = (o * do).sum()
                loss.backward()

                dq_nan = torch.isnan(qi.grad).any().item()
                dk_nan = torch.isnan(ki.grad).any().item()
                dv_nan = torch.isnan(vi.grad).any().item()
                dg_nan = torch.isnan(gi.grad).any().item()
                db_nan = torch.isnan(bi.grad).any().item()

                any_nan = o_nan or dq_nan or dk_nan or dv_nan or dg_nan or db_nan
                status = "NaN!" if any_nan else "OK"
                if any_nan:
                    nan_in = []
                    if o_nan: nan_in.append("output")
                    if dq_nan: nan_in.append("dq")
                    if dk_nan: nan_in.append("dk")
                    if dv_nan: nan_in.append("dv")
                    if dg_nan: nan_in.append("dg")
                    if db_nan: nan_in.append("dbeta")
                    print(f"  seed={seed}, scale={input_scale}: {status} in {nan_in}")
                else:
                    print(f"  seed={seed}, scale={input_scale}: {status}")
            except Exception as e:
                print(f"  seed={seed}, scale={input_scale}: ERROR {e}")


if __name__ == "__main__":
    test_nan_hunt()
