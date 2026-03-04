#!/usr/bin/env python3
"""Debug manual backward step by step - compare each step against autograd."""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "1"
os.environ["FLA_KDA_USE_FUSED_MAIN_LOOP_TRAINING"] = "0"
os.environ["FLA_KDA_DEBUG_FUSED"] = "1"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
scale = K ** -0.5
device = 'npu'

torch.manual_seed(42)
q_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v_data = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g_data = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta_data = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()

# ========== Autograd mode ==========
os.environ["FLA_KDA_OPTIMIZED_BWD"] = "autograd"
from megatron.ext.fla_kda.ops.triton_chunk.optimized import chunk_kda_optimized

q = q_data.clone().requires_grad_(True)
k = k_data.clone().requires_grad_(True)
v = v_data.clone().requires_grad_(True)
g = g_data.clone().requires_grad_(True)
beta = beta_data.clone().requires_grad_(True)

o_auto, _ = chunk_kda_optimized(q, k, v, g, beta, scale=scale, chunk_size=BT)
loss_auto = o_auto.sum()
loss_auto.backward()

dq_auto = q.grad.clone()
dk_auto = k.grad.clone()
dv_auto = v.grad.clone()
dg_auto = g.grad.clone()
dbeta_auto = beta.grad.clone()

# ========== Manual backward - step by step ==========
# Replicate what FusedMainLoopFunction.backward does
print("\n=== Manual backward step by step ===")
from einops import rearrange
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv, chunk_kda_bwd_dqkg_dg
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import chunk_kda_state_bwd_ref, chunk_kda_state_fwd_cache_ref
from megatron.ext.fla_kda.ops.triton_chunk.solve_chain_fused import solve_chain_bwd_fused

NT = T // BT
max_exp = 50.0

# Precompute (same as manual mode forward)
g5 = g_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

BC = 16
Aqk_diag = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
Akkd = torch.zeros((B, T, H, BC), device=device, dtype=torch.float32)
chunk_kda_fwd_intra_token_parallel(
    q=q_data, k=k_data, gk=g_cumsum, beta=beta_data,
    Aqk=Aqk_diag, Akk=Akkd,
    scale=scale, chunk_size=BT, sub_chunk_size=BC,
)
Akk_out = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
chunk_kda_fwd_inter_solve_fused_npu(
    q=q_data, k=k_data, g=g_cumsum, beta=beta_data,
    Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
    chunk_size=BT, sub_chunk_size=BC,
)
Akk_inv = Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous().float()

k5f = k_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f = v_data.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
b5f = beta_data.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c)
kg_pos5 = k5f * gexp5
kg_neg5 = k5f * torch.exp(-gcs5_c)
rhs_kg5 = kg_pos5 * b5f.unsqueeze(-1)
rhs_v5 = v5f * b5f.unsqueeze(-1)
w5 = torch.matmul(Akk_inv, rhs_kg5)
u5 = torch.matmul(Akk_inv, rhs_v5)
w = w5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
u = u5.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)

q5f = q_data.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
Aqk5 = torch.matmul(q5f * gexp5, kg_neg5.transpose(-1, -2))
tril_mask_diag = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=0)
Aqk5 = Aqk5 * tril_mask_diag

do = torch.ones_like(o_auto)  # do = 1 for sum() loss

# Step 1: Forward cache
cache = chunk_kda_state_fwd_cache_ref(
    q=q_data, k=k_data, g=g_cumsum, w=w, u=u,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v").to(v_data.dtype)

# Step 2: dv_new_intra, dAqk
dv_new_intra, dAqk = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale=scale, chunk_size=BT)
print(f"Step 2: dv_new_intra abs_max={dv_new_intra.abs().max().item():.4e}")

# Step 3: dq/dk/dg from Aqk path
dq_intra, dk_intra, dg_intra = chunk_kda_bwd_dqkg_dg(
    q=q_data, k=k_data, g=g_cumsum, dAqk=dAqk, scale=scale, chunk_size=BT
)
dq_intra = dq_intra.float()
dk_intra = dk_intra.float()
dg_intra = dg_intra.float()
print(f"Step 3: dq_intra={dq_intra.abs().max().item():.4e}, dk_intra={dk_intra.abs().max().item():.4e}, dg_intra={dg_intra.abs().max().item():.4e}")

# Step 4: State backward
state_grads = chunk_kda_state_bwd_ref(
    q=q_data, k=k_data, g=g_cumsum, w=w, u=u,
    do=do, dv_new_intra=dv_new_intra,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)

dq_total = dq_intra + state_grads["dq_add"].float()
dk_total = dk_intra + state_grads["dk_add"].float()
dg_total = dg_intra + state_grads["dg_add"].float()

print(f"Step 4: dq_add={state_grads['dq_add'].abs().max().item():.4e}, dk_add={state_grads['dk_add'].abs().max().item():.4e}")
print(f"  dw={state_grads['dw'].abs().max().item():.4e}, du={state_grads['du'].abs().max().item():.4e}")

# Step 5-6: Solve-chain backward
solve_result = solve_chain_bwd_fused(
    k=k_data, v=v_data, g_cumsum=g_cumsum, beta=beta_data,
    dw=state_grads["dw"], du=state_grads["du"],
    Akk_inv=Akk_inv,
    chunk_size=BT, max_exp_arg=max_exp,
)

dk_total = dk_total + solve_result["dk_solve"].float()
dg_total = dg_total + solve_result["dg_solve"].float()
dv_solve = solve_result["dv_solve"]
dbeta_solve = solve_result["dbeta_solve"]

print(f"Step 5-6: dk_solve={solve_result['dk_solve'].abs().max().item():.4e}, dg_solve={solve_result['dg_solve'].abs().max().item():.4e}")
print(f"  dv_solve={dv_solve.abs().max().item():.4e}, dbeta_solve={dbeta_solve.abs().max().item():.4e}")

# Step 7: Reverse cumsum
def _reverse_cumsum_in_chunk(dg_raw):
    dg5 = rearrange(dg_raw.float(), "b (n c) h k -> b h n c k", c=BT)
    dg5 = torch.flip(torch.cumsum(torch.flip(dg5, dims=(3,)), dim=3), dims=(3,))
    return rearrange(dg5, "b h n c k -> b (n c) h k")

dg_total = _reverse_cumsum_in_chunk(dg_total)

# ========== Compare ==========
print("\n=== Final comparison ===")
for name, ref, test in [
    ("dq", dq_auto, dq_total),
    ("dk", dk_auto, dk_total),
    ("dv", dv_auto, dv_solve),
    ("dg", dg_auto, dg_total),
    ("dbeta", dbeta_auto, dbeta_solve),
]:
    ref_f = ref.float()
    test_f = test.float()
    diff = (ref_f - test_f).abs()
    abs_max = diff.max().item()
    ref_max = ref_f.abs().max().item()
    test_max = test_f.abs().max().item()
    ok = abs_max < 0.01
    status = "OK" if ok else "FAIL"
    print(f"  {name:6s}: ref_max={ref_max:.4e}, test_max={test_max:.4e}, abs_diff={abs_max:.4e} [{status}]")
    if not ok:
        # Find where the biggest difference is
        idx = diff.argmax()
        print(f"    Biggest diff at flat idx {idx.item()}: ref={ref_f.flatten()[idx].item():.6e}, test={test_f.flatten()[idx].item():.6e}")
