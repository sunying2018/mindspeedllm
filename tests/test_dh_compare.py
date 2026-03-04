#!/usr/bin/env python3
"""Compare dh from Triton kernel vs reference to find the NaN source."""
import sys, os
os.environ["FLA_KDA_USE_FUSED_INTER_SOLVE"] = "1"
os.environ["FLA_KDA_PRECOMPUTE_WU"] = "1"
os.environ["FLA_KDA_OPT_USE_TRITON_AKK"] = "1"
os.environ["FLA_KDA_SUB_CHUNK_SIZE"] = "16"
os.environ["FLA_KDA_AKK_SOLVE_SEMANTICS"] = "minus"
os.environ["FLA_KDA_ENABLE_INTERMEDIATE_CLAMP"] = "0"
os.environ["FLA_KDA_STATE_BWD_OPTIMIZED"] = "0"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)

B, T, H, K, V = 1, 128, 4, 56, 56
BT = 64
NT = T // BT
scale = K ** -0.5
device = 'npu'
max_exp = 50.0

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid()
do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

# Precompute w, u
from megatron.ext.fla_kda.ops.triton_chunk.intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from megatron.ext.fla_kda.ops.triton_chunk.fused_inter_solve import chunk_kda_fwd_inter_solve_fused_npu

g5 = g.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
gcs5 = g5.cumsum(dim=-2)
g_cumsum = gcs5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)

BC = 16
Aqk_diag = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
Akkd = torch.zeros((B, T, H, BC), device=device, dtype=torch.float32)
chunk_kda_fwd_intra_token_parallel(
    q=q, k=k, gk=g_cumsum, beta=beta,
    Aqk=Aqk_diag, Akk=Akkd,
    scale=scale, chunk_size=BT, sub_chunk_size=BC,
)
Akk_out = torch.zeros((B, T, H, BT), device=device, dtype=torch.float32)
chunk_kda_fwd_inter_solve_fused_npu(
    q=q, k=k, g=g_cumsum, beta=beta,
    Aqk=Aqk_diag, Akkd=Akkd, Akk=Akk_out, scale=scale,
    chunk_size=BT, sub_chunk_size=BC,
)
Akk_inv = Akk_out.view(B, NT, BT, H, BT).permute(0, 3, 1, 2, 4).contiguous().float()

k5f = k.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
v5f = v.reshape(B, NT, BT, H, V).permute(0, 3, 1, 2, 4).float()
b5f = beta.reshape(B, NT, BT, H).permute(0, 3, 1, 2).float()
gcs5_c = torch.clamp(gcs5, min=-max_exp, max=max_exp)
gexp5 = torch.exp(gcs5_c)
kg_pos5 = k5f * gexp5
rhs_kg5 = kg_pos5 * b5f.unsqueeze(-1)
rhs_v5 = v5f * b5f.unsqueeze(-1)
w5 = torch.matmul(Akk_inv, rhs_kg5)
u5 = torch.matmul(Akk_inv, rhs_v5)
w = w5.permute(0, 2, 3, 1, 4).reshape(B, T, H, K)
u = u5.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)

# Compute dv_new_intra
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_ref import chunk_kda_state_fwd_cache_ref
from einops import rearrange

q5f = q.reshape(B, NT, BT, H, K).permute(0, 3, 1, 2, 4).float()
kg_neg5 = k5f * torch.exp(-gcs5_c)
Aqk5 = torch.matmul(q5f * gexp5, kg_neg5.transpose(-1, -2))
tril_mask_diag = torch.tril(torch.ones(BT, BT, device=device, dtype=torch.float32), diagonal=0)
Aqk5 = Aqk5 * tril_mask_diag

cache = chunk_kda_state_fwd_cache_ref(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    scale=scale, initial_state=None, chunk_size=BT, max_exp_arg=max_exp,
)
v_new_bt = rearrange(cache["v_new"], "b h n c v -> b (n c) h v").to(v.dtype)
dv_new_intra, dAqk = chunk_kda_bwd_dAv(v_new_bt, Aqk5, do, scale=scale, chunk_size=BT)

# ========== Triton kernel ==========
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu

dh_triton, _, dv2_triton = chunk_kda_state_bwd_dhu(
    q=q, k=k, w=w, gk=g_cumsum,
    do=do, dv=dv_new_intra,
    h0=None, dht=None,
    scale=scale, chunk_size=BT,
    max_exp_arg=max_exp,
)

print("=== Triton kernel outputs ===")
print(f"dh: finite={torch.all(torch.isfinite(dh_triton)).item()}, shape={dh_triton.shape}")
print(f"dv2: finite={torch.all(torch.isfinite(dv2_triton)).item()}, shape={dv2_triton.shape}")

# ========== Optimized v2 batched computation ==========
from megatron.ext.fla_kda.ops.triton_chunk.state_fwd_cache_optimized import chunk_kda_state_fwd_cache_optimized

cache_opt = chunk_kda_state_fwd_cache_optimized(
    q=q, k=k, g=g_cumsum, w=w, u=u,
    scale=scale, initial_state=None,
    chunk_size=BT, max_exp_arg=max_exp,
)
S_all = cache_opt["S_all"]
vnew_all = cache_opt["v_new"]
kg_all = cache_opt["kg"]
gh_c = cache_opt["gh_c"]
gexp = cache_opt["gexp"]

print(f"\n=== Forward cache ===")
print(f"S_all: finite={torch.all(torch.isfinite(S_all)).item()}, abs_max={S_all.abs().max().item():.4e}")
print(f"vnew_all: finite={torch.all(torch.isfinite(vnew_all)).item()}, abs_max={vnew_all.abs().max().item():.4e}")
print(f"kg_all: finite={torch.all(torch.isfinite(kg_all)).item()}, abs_max={kg_all.abs().max().item():.4e}")

# Reshape
def _bhntc(x, last):
    x = x.float()
    return x.view(B, NT, BT, H, last).permute(0, 3, 1, 2, 4).contiguous()

doh = _bhntc(do, V)
dv2h = _bhntc(dv2_triton, V)
qh = _bhntc(q, K) * float(scale)

dh_reshaped = dh_triton.permute(0, 2, 1, 3, 4).contiguous()

print(f"\n=== Batched computation diagnostics ===")
print(f"dh_reshaped: finite={torch.all(torch.isfinite(dh_reshaped)).item()}, abs_max={dh_reshaped.abs().max().item():.4e}")
print(f"dv2h: finite={torch.all(torch.isfinite(dv2h)).item()}, abs_max={dv2h.abs().max().item():.4e}")

# dqg = do @ S_prev^T
dqg = torch.matmul(doh, S_all.transpose(-1, -2))
print(f"dqg: finite={torch.all(torch.isfinite(dqg)).item()}, abs_max={dqg.abs().max().item():.4e}")

# dkg = v_new @ dS^T
dkg = torch.matmul(vnew_all, dh_reshaped.transpose(-1, -2))
print(f"dkg: finite={torch.all(torch.isfinite(dkg)).item()}, abs_max={dkg.abs().max().item():.4e}")

# g_last
g_last = gh_c[:, :, :, -1, :]
exp_glast = torch.exp(g_last)
print(f"exp_glast: finite={torch.all(torch.isfinite(exp_glast)).item()}, abs_max={exp_glast.abs().max().item():.4e}")

# dg_last
dg_last = torch.sum(dh_reshaped * (S_all * exp_glast.unsqueeze(-1)), dim=-1)
print(f"dg_last: finite={torch.all(torch.isfinite(dg_last)).item()}, abs_max={dg_last.abs().max().item():.4e}")

# dk_add
g_diff = torch.clamp(g_last.unsqueeze(-2) - gh_c, min=-max_exp, max=max_exp)
dk_add = dkg * torch.exp(g_diff)
print(f"dk_add: finite={torch.all(torch.isfinite(dk_add)).item()}, abs_max={dk_add.abs().max().item():.4e}")

# du and dw - THIS IS WHERE NaN MIGHT COME FROM
du = dv2h.clone()
print(f"du (=dv2h): finite={torch.all(torch.isfinite(du)).item()}, abs_max={du.abs().max().item():.4e}")

dw = -torch.matmul(dv2h, S_all.transpose(-1, -2))
print(f"dw: finite={torch.all(torch.isfinite(dw)).item()}, abs_max={dw.abs().max().item():.4e}")

# dq_add
dq_add = dqg * gexp * float(scale)
print(f"dq_add: finite={torch.all(torch.isfinite(dq_add)).item()}, abs_max={dq_add.abs().max().item():.4e}")

# dg_add
tmp = dkg * kg_all
dg_add = -tmp.clone()
dg_last2 = dg_last + torch.sum(tmp, dim=-2)
dg_add[:, :, :, -1, :] += dg_last2
dg_add = dg_add + dqg * qh * gexp
print(f"dg_add: finite={torch.all(torch.isfinite(dg_add)).item()}, abs_max={dg_add.abs().max().item():.4e}")

print("\n=== Summary ===")
print("If all finite, the NaN was in the old v2 Triton kernel, now fixed.")
