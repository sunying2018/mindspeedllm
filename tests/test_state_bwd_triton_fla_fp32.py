#!/usr/bin/env python3
"""Quick fp32 precision test to verify kernel logic correctness.

Uses small values and float32 inputs to isolate logic errors from bf16 precision issues.
"""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import _chunk_kda_state_bwd_ref_impl
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu


def test(B, T, H, K, V, chunk_size=64):
    device = 'npu'
    # Use float32 inputs with small values to test logic
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    w = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.01
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.3
    u = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    dv_intra = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    h0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.01
    scale = K ** -0.5

    ref = _chunk_kda_state_bwd_ref_impl(
        q=q, k=k, g=g, w=w, u=u, do=do, dv_new_intra=dv_intra,
        scale=scale, initial_state=h0, chunk_size=chunk_size,
        max_exp_arg=50.0, use_triton_mm=False, fuse_do_dv=False,
        fuse_do_dv_triton=False, reuse_buf=False,
    )

    dh, dh0_out, dv2 = chunk_kda_state_bwd_dhu(
        q=q, k=k, w=w, gk=g, do=do, dv=dv_intra,
        h0=h0, dht=None, scale=scale, chunk_size=chunk_size, max_exp_arg=50.0,
    )

    print(f"\nB={B} T={T} H={H} K={K} V={V}")

    # Compare dv2
    d = (ref["dv_new_total"].float() - dv2.float()).abs()
    r = ref["dv_new_total"].float().abs().clamp(min=1e-8)
    print(f"  dv2: max_abs={d.max():.6e} mean_abs={d.mean():.6e} max_rel={(d/r).max():.6e}")

    # Compare dS0
    if ref["dS0"] is not None and dh0_out is not None:
        d = (ref["dS0"].float() - dh0_out.float()).abs()
        print(f"  dS0: max_abs={d.max():.6e} mean_abs={d.mean():.6e}")

    # Compute downstream grads from Triton dh and compare
    NT = T // chunk_size
    BT = chunk_size
    from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import chunk_kda_state_fwd_cache_ref
    cache = chunk_kda_state_fwd_cache_ref(
        q=q, k=k, g=g, w=w, u=u, scale=scale, initial_state=h0,
        chunk_size=BT, max_exp_arg=50.0,
    )
    def _bhntc(x, last):
        return x.float().view(B, NT, BT, H, last).permute(0, 3, 1, 2, 4).contiguous()

    S_all = torch.stack(cache["S_list"], dim=2)
    doh = _bhntc(do, V)
    dv2h = _bhntc(dv2, V)
    qh = _bhntc(q, K) * float(scale)
    dh_r = dh.permute(0, 2, 1, 3, 4).contiguous().float()
    gh_c = cache["gh_c"]
    gexp = cache["gexp"]
    kg_all = cache["kg"]
    vnew_all = cache["v_new"]

    dqg = torch.matmul(doh, S_all.transpose(-1, -2))
    dkg = torch.matmul(vnew_all, dh_r.transpose(-1, -2))
    g_last = gh_c[:, :, :, -1, :]
    exp_glast = torch.exp(g_last)
    dg_last = torch.sum(dh_r * (S_all * exp_glast.unsqueeze(-1)), dim=-1)
    tmp = dkg * kg_all
    g_diff = torch.clamp(g_last.unsqueeze(-2) - gh_c, min=-50.0, max=50.0)
    dk_add = dkg * torch.exp(g_diff)
    dg_add = -tmp.clone()
    dg_last = dg_last + torch.sum(tmp, dim=-2)
    dg_add[:, :, :, -1, :] += dg_last
    du = dv2h.clone()
    dw = -torch.matmul(dv2h, S_all.transpose(-1, -2))
    dq_add = dqg * gexp * float(scale)
    dg_add = dg_add + dqg * qh * gexp

    def _bt_flat(x5):
        return x5.permute(0, 2, 3, 1, 4).contiguous().view(B, T, H, x5.shape[-1])

    for name, tri_val in [("dq_add", _bt_flat(dq_add)), ("dk_add", _bt_flat(dk_add)),
                           ("dg_add", _bt_flat(dg_add)), ("dw", _bt_flat(dw)), ("du", _bt_flat(du))]:
        d = (ref[name].float() - tri_val.float()).abs()
        print(f"  {name}: max_abs={d.max():.6e} mean_abs={d.mean():.6e}")


if __name__ == "__main__":
    torch.npu.set_device(0)
    print("FP32 logic correctness test")
    test(B=2, T=128, H=2, K=64, V=64)
    test(B=2, T=128, H=2, K=128, V=128)
    test(B=2, T=256, H=4, K=128, V=128)
    test(B=2, T=512, H=4, K=128, V=128)
