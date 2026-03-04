#!/usr/bin/env python3
"""Test pipeline_v2 backward under simulated activation checkpointing.

This script reproduces the exact interaction between Megatron's
CheckpointFunction and ChunkKDAPipelineV2Function to identify
why grad_output becomes all-NaN in distributed training.

Key insight: Megatron's CheckpointFunction.forward runs under
torch.no_grad(), saves inputs, then in backward re-runs forward
under torch.enable_grad() and calls torch.autograd.backward().

Run: python tests/test_pipeline_v2_checkpoint.py
"""
import os
import sys
import torch

# Set environment to match training config
os.environ["FLA_KDA_MODE"] = "triton_chunk"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_ALLOW_FUSED_INTER_SOLVE_TRAINING"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_TOKEN_PARALLEL_FULL_CHUNK"] = "0"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_USE_FUSED_CHUNK_STATE"] = "1"
os.environ["FLA_KDA_FUSE_WQ_MATMUL"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_AQK"] = "1"
os.environ["FLA_KDA_SUPER_FUSE_MATMUL"] = "1"
os.environ["FLA_KDA_ULTRA_FUSE"] = "1"
os.environ["FLA_KDA_PREALLOCATE_LOOP_BUFFERS"] = "1"
os.environ["FLA_KDA_USE_INPLACE_OPS"] = "1"
os.environ["FLA_KDA_USE_BADDBMM"] = "1"
os.environ["FLA_KDA_USE_MUL_MASK"] = "1"
os.environ["FLA_KDA_FUSE_WU_SOLVE"] = "1"
os.environ["FLA_KDA_USE_UNBIND"] = "1"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_PIPELINE_V2_DEBUG"] = "0"  # disable verbose

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch_npu  # noqa: F401

device = "npu:0"
torch.npu.set_device(device)
torch.manual_seed(42)


# ============================================================================
# CheckpointFunction Simulated mirrors Megatron's exactly 
# ============================================================================
def detach_variable(inputs):
    """Detach inputs and set requires_grad where appropriate."""
    out = []
    for inp in inputs:
        if isinstance(inp, torch.Tensor):
            x = inp.detach()
            x.requires_grad = inp.requires_grad
            out.append(x)
        else:
            out.append(inp)
    return tuple(out)


class SimulatedCheckpointFunction(torch.autograd.Function):
    """Exact replica of Megatron's CheckpointFunction (simplified).

    forward: runs run_function(*args) under torch.no_grad(), saves args
    backward: re-runs run_function(*detached_inputs) under torch.enable_grad(),
              then calls torch.autograd.backward(outputs, args)
    """

    @staticmethod
    def forward(ctx, run_function, *args):
        ctx.run_function = run_function
        # Run forward under no_grad (exactly like Megatron)
        with torch.no_grad():
            outputs = run_function(*args)
        ctx.save_for_backward(*args)
        return outputs

    @staticmethod
    def backward(ctx, *args):
        inputs = ctx.saved_tensors
        # Recompute forward under enable_grad (exactly like Megatron)
        detached_inputs = detach_variable(inputs)
        with torch.enable_grad():
            outputs = ctx.run_function(*detached_inputs)

        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)

        # Filter to tensors that require grad
        outputs, args = zip(
            *filter(
                lambda x: torch.is_tensor(x[0]) and x[0].requires_grad,
                zip(outputs, args),
            )
        )
        torch.autograd.backward(outputs, args)
        grads = tuple(
            inp.grad if isinstance(inp, torch.Tensor) else inp
            for inp in detached_inputs
        )
        return (None,) + grads  # None for run_function


def simulated_checkpoint(function, *args):
    return SimulatedCheckpointFunction.apply(function, *args)


# ============================================================================
# "Transformer layer" that calls chunk_kda_optimized
# ============================================================================
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized


def kda_layer_fn(q, k, v, g, beta):
    """Simulates a transformer layer that calls KDA.

    In real training, the transformer layer does more (attention, MLP, etc.),
    but KDA is the component we're testing.
    """
    scale = q.shape[-1] ** -0.5
    o, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=64)
    return o


# ============================================================================
# Utility
# ============================================================================
def check_nan(name, tensor):
    if tensor is None:
        print(f"  {name}: None")
        return False
    nan_frac = torch.isnan(tensor).float().mean().item()
    has_nan = nan_frac > 0
    abs_max = tensor[~torch.isnan(tensor)].abs().max().item() if not torch.isnan(tensor).all() else float('nan')
    status = "NaN!" if has_nan else "OK"
    print(f"  {name}: nan_frac={nan_frac:.6f}, abs_max={abs_max:.4e}, norm={tensor.float().norm().item():.4e} [{status}]")
    return has_nan


def cos_sim(a, b):
    if a is None or b is None:
        return float('nan')
    a_f = a.float().reshape(-1)
    b_f = b.float().reshape(-1)
    return torch.nn.functional.cosine_similarity(a_f.unsqueeze(0), b_f.unsqueeze(0)).item()


# ============================================================================
# Test 1: Direct call (no checkpoint) — should pass (baseline)
# ============================================================================
def test_direct_call(B, T, H, K, V, dtype):
    print("\n" + "=" * 70)
    print("TEST 1: Direct call (no checkpoint simulation)")
    print("=" * 70)

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1

    results = {}
    for mode in ["autograd", "pipeline_v2"]:
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
        q_ = q.clone().requires_grad_(True)
        k_ = k.clone().requires_grad_(True)
        v_ = v.clone().requires_grad_(True)
        g_ = g.clone().requires_grad_(True)
        b_ = beta.clone().requires_grad_(True)

        o, _ = chunk_kda_optimized(q_, k_, v_, g_, b_, scale=K**-0.5, chunk_size=64)
        loss = (o * do).sum()
        loss.backward()

        print(f"\n  [{mode}] output and gradients:")
        any_nan = False
        any_nan |= check_nan(f"output", o)
        any_nan |= check_nan(f"dq", q_.grad)
        any_nan |= check_nan(f"dk", k_.grad)
        any_nan |= check_nan(f"dv", v_.grad)
        any_nan |= check_nan(f"dg", g_.grad)
        any_nan |= check_nan(f"dbeta", b_.grad)

        results[mode] = {
            "o": o.detach(), "dq": q_.grad.clone(), "dk": k_.grad.clone(),
            "dv": v_.grad.clone(), "dg": g_.grad.clone(), "db": b_.grad.clone(),
            "any_nan": any_nan,
        }

    # Compare
    print("\n  Comparison (pipeline_v2 vs autograd):")
    for name in ["o", "dq", "dk", "dv", "dg", "db"]:
        c = cos_sim(results["autograd"][name], results["pipeline_v2"][name])
        print(f"    {name}: cos_sim={c:.6f}")

    return results


# ============================================================================
# Test 2: With simulated CheckpointFunction — the real test
# ============================================================================
def test_with_checkpoint(B, T, H, K, V, dtype):
    print("\n" + "=" * 70)
    print("TEST 2: With simulated CheckpointFunction (like Megatron)")
    print("=" * 70)

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1

    results = {}
    for mode in ["autograd", "pipeline_v2"]:
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
        q_ = q.clone().requires_grad_(True)
        k_ = k.clone().requires_grad_(True)
        v_ = v.clone().requires_grad_(True)
        g_ = g.clone().requires_grad_(True)
        b_ = beta.clone().requires_grad_(True)

        print(f"\n  [{mode}] Running with simulated checkpoint...")

        # This is exactly what Megatron does:
        # CheckpointFunction.apply(run_function, False, *args)
        # where run_function is the transformer layer
        o = simulated_checkpoint(kda_layer_fn, q_, k_, v_, g_, b_)
        loss = (o * do).sum()
        loss.backward()

        print(f"  [{mode}] output and gradients:")
        any_nan = False
        any_nan |= check_nan(f"output", o)
        any_nan |= check_nan(f"dq", q_.grad)
        any_nan |= check_nan(f"dk", k_.grad)
        any_nan |= check_nan(f"dv", v_.grad)
        any_nan |= check_nan(f"dg", g_.grad)
        any_nan |= check_nan(f"dbeta", b_.grad)

        results[mode] = {
            "o": o.detach(), "dq": q_.grad.clone() if q_.grad is not None else None,
            "dk": k_.grad.clone() if k_.grad is not None else None,
            "dv": v_.grad.clone() if v_.grad is not None else None,
            "dg": g_.grad.clone() if g_.grad is not None else None,
            "db": b_.grad.clone() if b_.grad is not None else None,
            "any_nan": any_nan,
        }

    # Compare
    print("\n  Comparison (pipeline_v2 vs autograd, both under checkpoint):")
    for name in ["o", "dq", "dk", "dv", "dg", "db"]:
        a = results["autograd"].get(name)
        b = results["pipeline_v2"].get(name)
        c = cos_sim(a, b)
        print(f"    {name}: cos_sim={c:.6f}")

    return results


# ============================================================================
# Test 3: Checkpoint + multiple sequential layers (cascade test)
# ============================================================================
def test_checkpoint_cascade(B, T, H, K, V, dtype, num_layers=3):
    print("\n" + "=" * 70)
    print(f"TEST 3: Checkpoint + {num_layers} sequential KDA layers (cascade)")
    print("=" * 70)
    print("  This tests whether NaN cascades across layers (like in real training)")

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1

    def multi_layer_fn(q, k, v, g, beta):
        """Simulate multiple KDA layers stacked."""
        scale = q.shape[-1] ** -0.5
        x = v  # Use v as the "hidden state" flowing through layers
        for layer_idx in range(num_layers):
            o, _ = chunk_kda_optimized(q, k, x, g, beta, scale=scale, chunk_size=64)
            # Simple residual-like connection (project V->V is identity here)
            x = o + x
        return x

    results = {}
    for mode in ["autograd", "pipeline_v2"]:
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
        q_ = q.clone().requires_grad_(True)
        k_ = k.clone().requires_grad_(True)
        v_ = v.clone().requires_grad_(True)
        g_ = g.clone().requires_grad_(True)
        b_ = beta.clone().requires_grad_(True)

        print(f"\n  [{mode}] Running {num_layers} layers with checkpoint...")
        o = simulated_checkpoint(multi_layer_fn, q_, k_, v_, g_, b_)
        loss = o.sum()
        loss.backward()

        print(f"  [{mode}] output and gradients:")
        any_nan = False
        any_nan |= check_nan(f"output", o)
        any_nan |= check_nan(f"dq", q_.grad)
        any_nan |= check_nan(f"dk", k_.grad)
        any_nan |= check_nan(f"dv", v_.grad)
        any_nan |= check_nan(f"dg", g_.grad)
        any_nan |= check_nan(f"dbeta", b_.grad)

        results[mode] = {"any_nan": any_nan}

    return results


# ============================================================================
# Test 4: Double checkpoint (checkpoint inside checkpoint)
# ============================================================================
def test_double_checkpoint(B, T, H, K, V, dtype):
    print("\n" + "=" * 70)
    print("TEST 4: Double checkpoint (checkpoint wrapping checkpoint)")
    print("=" * 70)
    print("  Megatron uses recompute-num-layers=8, so some layers are")
    print("  checkpointed while the outer block is also checkpointed.")

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1

    def inner_fn(q, k, v, g, beta):
        """Inner checkpointed function (single KDA layer)."""
        return kda_layer_fn(q, k, v, g, beta)

    def outer_fn(q, k, v, g, beta):
        """Outer function that checkpoints the inner function."""
        # This simulates: outer checkpoint wraps a block that itself
        # uses checkpoint for individual layers
        o = simulated_checkpoint(inner_fn, q, k, v, g, beta)
        return o

    results = {}
    for mode in ["autograd", "pipeline_v2"]:
        os.environ["FLA_KDA_OPTIMIZED_BWD"] = mode
        q_ = q.clone().requires_grad_(True)
        k_ = k.clone().requires_grad_(True)
        v_ = v.clone().requires_grad_(True)
        g_ = g.clone().requires_grad_(True)
        b_ = beta.clone().requires_grad_(True)

        print(f"\n  [{mode}] Running with double checkpoint...")
        o = simulated_checkpoint(outer_fn, q_, k_, v_, g_, b_)
        loss = (o * do).sum()
        loss.backward()

        print(f"  [{mode}] output and gradients:")
        any_nan = False
        any_nan |= check_nan(f"output", o)
        any_nan |= check_nan(f"dq", q_.grad)
        any_nan |= check_nan(f"dk", k_.grad)
        any_nan |= check_nan(f"dv", v_.grad)
        any_nan |= check_nan(f"dg", g_.grad)
        any_nan |= check_nan(f"dbeta", b_.grad)

        results[mode] = {"any_nan": any_nan}

    return results


# ============================================================================
# Test 5: Detailed gradient flow tracing
# ============================================================================
def test_gradient_flow(B, T, H, K, V, dtype):
    print("\n" + "=" * 70)
    print("TEST 5: Detailed gradient flow tracing under checkpoint")
    print("=" * 70)
    print("  Traces exactly what happens at each step of CheckpointFunction")

    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.02
    beta = torch.randn(B, T, H, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1

    os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
    scale = K ** -0.5

    # Step 1: Simulate CheckpointFunction.forward (no_grad)
    print("\n  Step 1: Forward under torch.no_grad() (CheckpointFunction.forward)")
    q_ = q.clone().requires_grad_(True)
    k_ = k.clone().requires_grad_(True)
    v_ = v.clone().requires_grad_(True)
    g_ = g.clone().requires_grad_(True)
    b_ = beta.clone().requires_grad_(True)

    with torch.no_grad():
        o_fwd = kda_layer_fn(q_, k_, v_, g_, b_)
    print(f"    o_fwd requires_grad: {o_fwd.requires_grad}")
    print(f"    o_fwd grad_fn: {o_fwd.grad_fn}")
    check_nan("o_fwd", o_fwd)

    # Step 2: Simulate CheckpointFunction.backward — recompute forward
    print("\n  Step 2: Recompute forward under torch.enable_grad() (CheckpointFunction.backward)")
    detached = detach_variable((q_, k_, v_, g_, b_))
    with torch.enable_grad():
        o_recompute = kda_layer_fn(*detached)
    print(f"    o_recompute requires_grad: {o_recompute.requires_grad}")
    print(f"    o_recompute grad_fn: {o_recompute.grad_fn}")
    check_nan("o_recompute", o_recompute)

    # Step 3: Check if forward outputs match
    print("\n  Step 3: Compare forward outputs (no_grad vs enable_grad)")
    c = cos_sim(o_fwd, o_recompute)
    max_diff = (o_fwd.float() - o_recompute.float()).abs().max().item()
    print(f"    cos_sim={c:.6f}, max_diff={max_diff:.6e}")
    if max_diff > 1e-3:
        print(f"    WARNING: Forward outputs differ significantly!")
        print(f"    This means the no_grad and enable_grad code paths produce")
        print(f"    different results, which will cause gradient mismatch.")

    # Step 4: Simulate torch.autograd.backward(outputs, args)
    print("\n  Step 4: torch.autograd.backward(o_recompute, do)")
    try:
        torch.autograd.backward((o_recompute,), (do,))
        print("    backward completed successfully")
        for name, t in zip(["dq", "dk", "dv", "dg", "dbeta"], detached):
            if isinstance(t, torch.Tensor) and t.grad is not None:
                check_nan(name, t.grad)
            else:
                print(f"    {name}: grad is None")
    except Exception as e:
        print(f"    backward FAILED: {e}")

    return True


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    # Training-scale shapes (from logs):
    # [2, 1024, 128, 56] = B=2, T=1024 (SEQ_LEN=2048/TP=2), H=128, K=56
    # But for single-card test, use smaller H to fit memory
    B, T, H, K, V = 2, 1024, 64, 56, 56
    dtype = torch.bfloat16

    print(f"Shapes: B={B}, T={T}, H={H}, K={K}, V={V}, dtype={dtype}")
    print(f"Device: {device}")
    print(f"chunk_size=64")

    # Test 1: Direct call (baseline, should pass)
    r1 = test_direct_call(B, T, H, K, V, dtype)

    # Test 2: With simulated checkpoint (the real test)
    r2 = test_with_checkpoint(B, T, H, K, V, dtype)

    # Test 3: Cascade (multiple layers under checkpoint)
    r3 = test_checkpoint_cascade(B, T, H, K, V, dtype)

    # Test 4: Double checkpoint
    r4 = test_double_checkpoint(B, T, H, K, V, dtype)

    # Test 5: Detailed gradient flow tracing
    r5 = test_gradient_flow(B, T, H, K, V, dtype)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Test 1 (direct call):       autograd_nan={r1['autograd']['any_nan']}, pipeline_v2_nan={r1['pipeline_v2']['any_nan']}")
    print(f"  Test 2 (checkpoint):         autograd_nan={r2['autograd']['any_nan']}, pipeline_v2_nan={r2['pipeline_v2']['any_nan']}")
    print(f"  Test 3 (cascade):            autograd_nan={r3['autograd']['any_nan']}, pipeline_v2_nan={r3['pipeline_v2']['any_nan']}")
    print(f"  Test 4 (double checkpoint):  autograd_nan={r4['autograd']['any_nan']}, pipeline_v2_nan={r4['pipeline_v2']['any_nan']}")

    # Diagnosis
    print("\n  DIAGNOSIS:")
    if r1['pipeline_v2']['any_nan']:
        print("  -> pipeline_v2 has NaN even without checkpoint -> backward kernel bug")
    elif r2['pipeline_v2']['any_nan'] and not r2['autograd']['any_nan']:
        print("  -> pipeline_v2 NaN only under checkpoint -> CheckpointFunction interaction bug")
        if r4['pipeline_v2']['any_nan']:
            print("  -> Double checkpoint also fails -> nested recompute issue")
    elif not r2['pipeline_v2']['any_nan']:
        print("  -> No NaN on single card with checkpoint -> issue is distributed-specific")
        print("  -> Need to test with TP/PP/DP to reproduce")
    else:
        print("  -> Both modes have NaN -> numerical issue in forward, not pipeline_v2 specific")
