"""Test bwd_intra_triton (Triton kernel) against bwd_intra_v1 (PyTorch reference)."""
import os
import sys
import importlib.util
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

_BASE = os.path.join(os.path.dirname(__file__), '..', 'megatron', 'ext', 'fla_kda',
                     'ops', 'triton_chunk', 'backward')


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_BASE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(name, ref, test, threshold=0.999):
    ref_f, test_f = ref.float().reshape(-1), test.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(ref_f.unsqueeze(0), test_f.unsqueeze(0)).item()
    max_diff = (ref_f - test_f).abs().max().item()
    ref_norm = ref_f.norm().item()
    rel_err = max_diff / (ref_norm + 1e-8)
    passed = cos > threshold
    status = "PASS" if passed else "FAIL"
    print(f"  {name}: cos={cos:.8f}, max_diff={max_diff:.6f}, rel_err={rel_err:.6f} [{status}]")
    return passed


def test(B=2, T=128, H=4, K=56, BT=64, BC=16, device=None):
    if device is None:
        device = "npu" if hasattr(torch, 'npu') and torch.npu.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nTest bwd_intra_triton: B={B}, T={T}, H={H}, K={K}, BT={BT}, BC={BC}, dev={device}")
    torch.manual_seed(42)

    q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.05
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1

    NT = T // BT
    dAqk = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    dAkk = torch.zeros(B, T, H, BT, device=device, dtype=torch.float32)
    mask = torch.tril(torch.ones(BT, BT, device=device))
    for n in range(NT):
        ts, te = n * BT, (n + 1) * BT
        for b in range(B):
            for h in range(H):
                dAqk[b, ts:te, h, :BT] = torch.randn(BT, BT, device=device) * 0.1 * mask
                dAkk[b, ts:te, h, :BT] = torch.randn(BT, BT, device=device) * 0.1 * mask

    dq = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    dk = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    db = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1
    dg = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1

    # Reference: PyTorch bwd_intra_v1
    ref_mod = _load("ref", "bwd_intra_v1.py")
    ref_dq, ref_dk, ref_db, ref_dg = ref_mod.chunk_kda_bwd_intra_v1(
        q=q.clone(), k=k.clone(), g=g.clone(), beta=beta.clone(),
        dAqk=dAqk.clone(), dAkk=dAkk.clone(),
        dq=dq.clone(), dk=dk.clone(), db=db.clone(), dg=dg.clone(),
        chunk_size=BT, sub_chunk_size=BC,
    )

    # Test: Triton kernel
    tri_mod = _load("tri", "bwd_intra_triton.py")
    tri_dq, tri_dk, tri_db, tri_dg = tri_mod.chunk_kda_bwd_intra_triton(
        q=q.clone(), k=k.clone(), g=g.clone(), beta=beta.clone(),
        dAqk=dAqk.clone(), dAkk=dAkk.clone(),
        dq=dq.clone(), dk=dk.clone(), db=db.clone(), dg=dg.clone(),
        chunk_size=BT, sub_chunk_size=BC,
    )

    all_pass = True
    all_pass &= check("dq", ref_dq, tri_dq)
    all_pass &= check("dk", ref_dk, tri_dk)
    all_pass &= check("db", ref_db, tri_db)
    all_pass &= check("dg", ref_dg, tri_dg)

    if all_pass:
        print("  ALL PASSED")
    else:
        print("  SOME FAILED")
    return all_pass


if __name__ == "__main__":
    ok = True
    ok &= test(B=2, T=128, H=4, K=56, BT=64, BC=16)
    ok &= test(B=1, T=64, H=2, K=64, BT=64, BC=16)
    ok &= test(B=1, T=256, H=2, K=56, BT=64, BC=16)
    if ok:
        print("\n=== ALL TESTS PASSED ===")
    else:
        print("\n=== SOME TESTS FAILED ===")
