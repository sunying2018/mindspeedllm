#!/sharedata/sy/envs/miniforge3/envs/py310/bin/python
"""Numerical gradient verification for KDA backward implementations.

Compares:
  1. Standard path (PyTorch autograd backward) — ground truth
  2. Fused Main Loop Training (custom backward) — what we're testing
  3. FLA official (if available on device)

Each test runs in a subprocess for clean env var isolation.

Usage:
    python verify_backward_gradients.py
"""

import os
import sys
import json
import subprocess
import tempfile
import numpy as np

PYTHON = "/sharedata/sy/envs/miniforge3/envs/py310/bin/python"

# ── Worker script ──────────────────────────────────────────────────────────
WORKER = r'''
import os, sys, json, torch

mode = sys.argv[1]       # "standard", "fused", or "fla"
out_dir = sys.argv[2]    # directory to save tensors

# ── env setup (BEFORE any project imports) ────────────────────────────────
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_DEBUG_FUSED"] = "0"

if mode == "standard":
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "0"
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
elif mode == "fused":
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
    os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "1"
elif mode == "fla":
    pass  # FLA handles everything internally

# Device
try:
    import torch_npu
    device = "npu"
    def sync(): torch.npu.synchronize()
except ImportError:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    def sync():
        if device == "cuda": torch.cuda.synchronize()

# ── Reproducible inputs ──────────────────────────────────────────────────
B, T, H, K, V = 2, 256, 4, 128, 128
BT = 64
dtype = torch.bfloat16
scale = K ** -0.5

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=dtype)
k = torch.randn(B, T, H, K, device=device, dtype=dtype)
v = torch.randn(B, T, H, V, device=device, dtype=dtype)
g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1   # small for stability
beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
grad_output = torch.randn(B, T, H, V, device=device, dtype=dtype)

# ── Forward + Backward ──────────────────────────────────────────────────
q_t = q.clone().detach().requires_grad_(True)
k_t = k.clone().detach().requires_grad_(True)
v_t = v.clone().detach().requires_grad_(True)
g_t = g.clone().detach().requires_grad_(True)
b_t = beta.clone().detach().requires_grad_(True)

try:
    if mode in ("standard", "fused"):
        sys.path.insert(0, "/sharedata/sy/code/MindSpeed-LLM")
        from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_fwd_optimized
        o, _ = chunk_kda_fwd_optimized(q_t, k_t, v_t, g_t, b_t, scale=scale, chunk_size=BT)
    elif mode == "fla":
        sys.path.insert(0, "/sharedata/sy/code/flash-linear-attention")
        from fla.ops.kda.chunk import chunk_kda
        o, _ = chunk_kda(q_t, k_t, v_t, g_t, b_t, scale=scale)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    sync()
    o.backward(grad_output)
    sync()

    # Save tensors
    tensors = {
        "o":     o.detach().float().cpu(),
        "dq":    q_t.grad.float().cpu() if q_t.grad is not None else torch.zeros_like(q_t, dtype=torch.float32).cpu(),
        "dk":    k_t.grad.float().cpu() if k_t.grad is not None else torch.zeros_like(k_t, dtype=torch.float32).cpu(),
        "dv":    v_t.grad.float().cpu() if v_t.grad is not None else torch.zeros_like(v_t, dtype=torch.float32).cpu(),
        "dg":    g_t.grad.float().cpu() if g_t.grad is not None else torch.zeros_like(g_t, dtype=torch.float32).cpu(),
        "dbeta": b_t.grad.float().cpu() if b_t.grad is not None else torch.zeros_like(b_t, dtype=torch.float32).cpu(),
    }
    for name, t in tensors.items():
        torch.save(t, os.path.join(out_dir, f"{name}.pt"))

    print(json.dumps({"status": "ok", "o_shape": list(o.shape)}))

except Exception as e:
    import traceback
    traceback.print_exc()
    print(json.dumps({"status": "error", "error": str(e)}))
'''


# ── Comparison utilities ──────────────────────────────────────────────────
def compare_tensors(ref, test, name):
    """Compare two tensors, return dict of metrics."""
    ref_f = ref.float()
    test_f = test.float()

    # Basic stats
    diff = (ref_f - test_f).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    ref_norm = ref_f.abs().mean().item()
    relative = max_diff / (ref_norm + 1e-12)

    # Cosine similarity
    r = ref_f.reshape(-1)
    t = test_f.reshape(-1)
    dot = (r * t).sum().item()
    nr = (r * r).sum().sqrt().item()
    nt = (t * t).sum().sqrt().item()
    cosine = dot / (nr * nt + 1e-12)

    # Check for NaN/Inf
    ref_nan = ref_f.isnan().any().item()
    test_nan = test_f.isnan().any().item()
    ref_inf = ref_f.isinf().any().item()
    test_inf = test_f.isinf().any().item()

    # Pass/Fail criteria
    #   bf16 has ~3 digits of precision → allow generous tolerances
    passed = (cosine > 0.95) and (relative < 1.0) and (not test_nan) and (not test_inf)

    return {
        "name": name,
        "passed": passed,
        "cosine": cosine,
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "ref_mean": ref_norm,
        "relative": relative,
        "ref_nan": ref_nan,
        "test_nan": test_nan,
        "ref_inf": ref_inf,
        "test_inf": test_inf,
    }


def print_result(r):
    status = "PASS" if r["passed"] else "FAIL"
    extra = ""
    if r["test_nan"]:
        extra += " [NaN!]"
    if r["test_inf"]:
        extra += " [Inf!]"
    print(f"  {r['name']:>8s}: {status}  "
          f"cosine={r['cosine']:.6f}  "
          f"max_diff={r['max_diff']:.3e}  "
          f"mean_diff={r['mean_diff']:.3e}  "
          f"ref_mean={r['ref_mean']:.3e}  "
          f"relative={r['relative']:.4f}"
          f"{extra}")


def run_mode(mode, tmp_dir):
    """Run a test mode in subprocess, return dict of tensors or None."""
    import torch
    mode_dir = os.path.join(tmp_dir, mode)
    os.makedirs(mode_dir, exist_ok=True)

    print(f"\n  Running {mode} ...", end=" ", flush=True)
    result = subprocess.run(
        [PYTHON, "-c", WORKER, mode, mode_dir],
        capture_output=True, text=True, timeout=120
    )

    # Parse status from stdout (last JSON line)
    status = None
    for line in result.stdout.strip().split('\n'):
        line = line.strip()
        if line.startswith('{'):
            try:
                status = json.loads(line)
            except json.JSONDecodeError:
                pass

    if result.returncode != 0 or status is None or status.get("status") != "ok":
        err = status.get("error", "") if status else ""
        stderr_tail = result.stderr[-500:] if result.stderr else ""
        print(f"FAILED")
        if err:
            print(f"    Error: {err}")
        if stderr_tail:
            print(f"    Stderr (last 500 chars):\n{stderr_tail}")
        return None

    print(f"OK (shape={status.get('o_shape')})")

    # Load saved tensors
    tensors = {}
    for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
        path = os.path.join(mode_dir, f"{name}.pt")
        if os.path.exists(path):
            tensors[name] = torch.load(path, map_location="cpu")
        else:
            tensors[name] = None
    return tensors


def compare_modes(ref_name, ref_tensors, test_name, test_tensors):
    """Compare all tensors between two modes."""
    print(f"\n{'=' * 70}")
    print(f"  {ref_name} vs {test_name}")
    print(f"{'=' * 70}")

    all_passed = True
    for name in ["o", "dq", "dk", "dv", "dg", "dbeta"]:
        ref = ref_tensors.get(name)
        test = test_tensors.get(name)
        if ref is None or test is None:
            print(f"  {name:>8s}: SKIP (missing)")
            continue
        r = compare_tensors(ref, test, name)
        print_result(r)
        if not r["passed"]:
            all_passed = False

    return all_passed


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    import torch  # just for torch.load in comparison
    print("=" * 70)
    print("  KDA Backward Gradient Verification")
    print("  B=2, T=256, H=4, K=128, V=128, BT=64, bf16")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # ── Run each mode ──
        results = {}
        for mode in ["standard", "fused", "fla"]:
            tensors = run_mode(mode, tmp_dir)
            if tensors is not None:
                results[mode] = tensors

        if "standard" not in results:
            print("\nERROR: Standard path failed — cannot verify anything.")
            sys.exit(1)

        # ── Comparisons ──
        overall_pass = True

        # 1) Fused vs Standard (most important)
        if "fused" in results:
            p = compare_modes("Standard (autograd)", results["standard"],
                              "Fused Training (custom bwd)", results["fused"])
            if not p:
                overall_pass = False
        else:
            print("\nWARNING: Fused path failed — cannot compare.")
            overall_pass = False

        # 2) FLA vs Standard (if available)
        if "fla" in results:
            p = compare_modes("Standard (autograd)", results["standard"],
                              "FLA Official", results["fla"])
            if not p:
                overall_pass = False
        else:
            print("\nINFO: FLA official not available (expected on NPU).")

        # 3) FLA vs Fused (if both available)
        if "fla" in results and "fused" in results:
            p = compare_modes("FLA Official", results["fla"],
                              "Fused Training (custom bwd)", results["fused"])
            if not p:
                overall_pass = False

        # ── Summary ──
        print(f"\n{'=' * 70}")
        if overall_pass:
            print("  OVERALL: ALL CHECKS PASSED")
        else:
            print("  OVERALL: SOME CHECKS FAILED — see details above")
        print(f"{'=' * 70}")

        sys.exit(0 if overall_pass else 1)


if __name__ == "__main__":
    main()
