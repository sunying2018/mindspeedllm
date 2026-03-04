"""Test pipeline_v2 interaction with Megatron's CheckpointFunction.

This test simulates the EXACT behavior of CheckpointFunction:
1. Forward under no_grad() 
2. Backward: re-run forward under enable_grad(), then autograd.backward

Key: checks if the forward output from no_grad pass matches the
re-computed output from enable_grad pass.
"""
import os, sys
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

from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

def cos_sim(a, b):
    af = a.float().flatten()
    bf = b.float().flatten()
    return torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()

B, T, H, K, V, BT = 2, 2048, 128, 56, 56, 64
scale = K ** -0.5
dtype = torch.bfloat16

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
k = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.1
v = torch.randn(B, T, H, V, device="npu", dtype=dtype) * 0.1
g = torch.randn(B, T, H, K, device="npu", dtype=dtype) * 0.02
beta = torch.randn(B, T, H, device="npu", dtype=dtype) * 0.1

print("=== Test: CheckpointFunction interaction ===")
print(f"B={B}, T={T}, H={H}, K={K}, BT={BT}")

# ============================================================
# Test 1: Autograd mode - compare no_grad vs enable_grad output
# ============================================================
print("\n--- Test 1: Autograd mode forward consistency ---")
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"

q1 = q.clone().requires_grad_(True)
k1 = k.clone().requires_grad_(True)
v1 = v.clone().requires_grad_(True)
g1 = g.clone().requires_grad_(True)
b1 = beta.clone().requires_grad_(True)

# Simulate CheckpointFunction.forward (no_grad)
with torch.no_grad():
    o_nograd, _ = chunk_kda_optimized(q1, k1, v1, g1, b1, scale=scale, chunk_size=BT)

# Simulate CheckpointFunction.backward (enable_grad, detached inputs)
q1d = q1.detach().requires_grad_(True)
k1d = k1.detach().requires_grad_(True)
v1d = v1.detach().requires_grad_(True)
g1d = g1.detach().requires_grad_(True)
b1d = b1.detach().requires_grad_(True)

with torch.enable_grad():
    o_recompute, _ = chunk_kda_optimized(q1d, k1d, v1d, g1d, b1d, scale=scale, chunk_size=BT)

cs_auto = cos_sim(o_nograd, o_recompute)
max_diff_auto = (o_nograd.float() - o_recompute.float()).abs().max().item()
print(f"  autograd no_grad vs enable_grad: cos={cs_auto:.6f}, max_diff={max_diff_auto:.4e}")
print(f"  o_nograd nan={torch.isnan(o_nograd).any().item()}, o_recompute nan={torch.isnan(o_recompute).any().item()}")

# ============================================================
# Test 2: Pipeline_v2 mode - compare no_grad vs enable_grad output
# ============================================================
print("\n--- Test 2: Pipeline_v2 mode forward consistency ---")
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "pipeline_v2"
from importlib import reload
import megatron.ext.fla_kda.ops.triton_chunk.optimized as opt_mod
reload(opt_mod)
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized as kda2

q2 = q.clone().requires_grad_(True)
k2 = k.clone().requires_grad_(True)
v2 = v.clone().requires_grad_(True)
g2 = g.clone().requires_grad_(True)
b2 = beta.clone().requires_grad_(True)

# Simulate CheckpointFunction.forward (no_grad)
with torch.no_grad():
    o_pv2_nograd, _ = kda2(q2, k2, v2, g2, b2, scale=scale, chunk_size=BT)

# Simulate CheckpointFunction.backward (enable_grad, detached inputs)
q2d = q2.detach().requires_grad_(True)
k2d = k2.detach().requires_grad_(True)
v2d = v2.detach().requires_grad_(True)
g2d = g2.detach().requires_grad_(True)
b2d = b2.detach().requires_grad_(True)

with torch.enable_grad():
    o_pv2_recompute, _ = kda2(q2d, k2d, v2d, g2d, b2d, scale=scale, chunk_size=BT)

cs_pv2 = cos_sim(o_pv2_nograd, o_pv2_recompute)
max_diff_pv2 = (o_pv2_nograd.float() - o_pv2_recompute.float()).abs().max().item()
print(f"  pipeline_v2 no_grad vs enable_grad: cos={cs_pv2:.6f}, max_diff={max_diff_pv2:.4e}")
print(f"  o_pv2_nograd nan={torch.isnan(o_pv2_nograd).any().item()}, o_pv2_recompute nan={torch.isnan(o_pv2_recompute).any().item()}")

# ============================================================
# Test 3: Cross-mode comparison
# ============================================================
print("\n--- Test 3: Cross-mode comparison ---")
cs_nograd = cos_sim(o_nograd, o_pv2_nograd)
cs_recompute = cos_sim(o_recompute, o_pv2_recompute)
print(f"  autograd vs pv2 (no_grad): cos={cs_nograd:.6f}")
print(f"  autograd vs pv2 (enable_grad): cos={cs_recompute:.6f}")

# ============================================================
# Test 4: Full CheckpointFunction simulation with backward
# ============================================================
print("\n--- Test 4: Full checkpoint simulation ---")

def run_function(q, k, v, g, beta):
    o, _ = kda2(q, k, v, g, beta, scale=scale, chunk_size=BT)
    return o

# Simulate CheckpointFunction.forward
args = (q.clone().requires_grad_(True), k.clone().requires_grad_(True),
        v.clone().requires_grad_(True), g.clone().requires_grad_(True),
        beta.clone().requires_grad_(True))

with torch.no_grad():
    output_fwd = run_function(*args)

print(f"  forward output: nan={torch.isnan(output_fwd).any().item()}, "
      f"abs_max={output_fwd.float().abs().max():.4e}")

# Simulate loss computation on forward output
do = torch.randn_like(output_fwd) * 0.1
loss = (output_fwd * do).sum()

# Simulate CheckpointFunction.backward
# 1. Detach inputs
detached = tuple(a.detach().requires_grad_(True) for a in args)

# 2. Recompute forward under enable_grad
with torch.enable_grad():
    output_recompute = run_function(*detached)

print(f"  recompute output: nan={torch.isnan(output_recompute).any().item()}, "
      f"abs_max={output_recompute.float().abs().max():.4e}")

# 3. Check output consistency
cs_ckpt = cos_sim(output_fwd, output_recompute)
print(f"  fwd vs recompute: cos={cs_ckpt:.6f}")

# 4. Run backward
torch.autograd.backward([output_recompute], [do])

# 5. Check gradients
all_ok = True
for name, inp in zip(["q", "k", "v", "g", "beta"], detached):
    if inp.grad is not None:
        has_nan = torch.isnan(inp.grad).any().item()
        abs_max = inp.grad.float().abs().max().item()
        status = "OK" if not has_nan else "NaN!"
        print(f"  d{name}: nan={has_nan}, abs_max={abs_max:.4e} [{status}]")
        if has_nan:
            all_ok = False
    else:
        print(f"  d{name}: None")

print(f"\n{'='*50}")
print(f"RESULT: {'ALL PASS' if all_ok else 'FAIL'}")
