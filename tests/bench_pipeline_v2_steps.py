"""Profile each step of pipeline v2."""
import os, sys, math, time, torch, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from einops import rearrange

RCP_LN2 = 1.0 / math.log(2.0)

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

B, T, H, K, V, BT = 2, 2048, 64, 56, 56, 64
device = "npu"
NT = T // BT
scale = K ** -0.5
max_exp = 50.0

torch.manual_seed(42)
q = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
g = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.02
beta = torch.randn(B, T, H, device=device, dtype=torch.float32) * 0.1
do = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1

mask = torch.tril(torch.ones(BT, BT, device=device))
Aqk = torch.zeros(B, H, NT, BT, BT, device=device, dtype=torch.float32)
Akk_inv = torch.zeros(B, H, NT, BT, BT, device=device, dtype=torch.float32)
for b in range(B):
    for h in range(H):
        for n in range(NT):
            Aqk[b, h, n] = torch.randn(BT, BT, device=device) * 0.01 * mask
            raw = torch.randn(BT, BT, device=device) * 0.01 * mask
            raw.fill_diagonal_(1.0)
            Akk_inv[b, h, n] = raw

from megatron.ext.fla_kda.ops.triton_chunk.cumsum import chunk_local_cumsum
from megatron.ext.fla_kda.ops.triton_chunk.state_fwd_cache_optimized import chunk_kda_state_fwd_cache_optimized
from megatron.ext.fla_kda.ops.triton_chunk.state_bwd_triton_fla import chunk_kda_state_bwd_dhu
from megatron.ext.fla_kda.ops.triton_chunk.bwd import chunk_kda_bwd_dAv

_BASE = os.path.join(os.path.dirname(__file__), '..', 'megatron', 'ext', 'fla_kda', 'ops', 'triton_chunk')
_v3_mod = _load_module('v3', os.path.join(_BASE, 'backward', 'wy_dqkg_fused_v3.py'))
_intra_mod = _load_module('intra', os.path.join(_BASE, 'backward', 'bwd_intra_v2.py'))

def time_step(name, fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    elapsed = (time.time() - t0) / iters * 1000
    print(f"  {name}: {elapsed:.2f} ms")
    return elapsed

# Pre-compute shared data
g_cumsum = chunk_local_cumsum(g.float(), chunk_size=BT)
g_cumsum_log2 = g_cumsum * RCP_LN2

# Step 1: recompute w, u
def step1():
    k5 = k.float().view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4)
    b5 = beta.float().view(B, NT, BT, H).permute(0, 3, 1, 2)
    g5 = torch.clamp(g_cumsum_log2.view(B, NT, BT, H, K).permute(0, 3, 1, 2, 4), min=-max_exp, max=max_exp)
    rhs = k5 * torch.exp2(g5) * b5.unsqueeze(-1)
    w5 = torch.matmul(Akk_inv.float(), rhs)
    w = rearrange(w5, 'b h n c k -> b (n c) h k')
    v5 = v.float().view(B, NT, BT, H, V).permute(0, 3, 1, 2, 4)
    rhs_u = v5 * b5.unsqueeze(-1)
    u5 = torch.matmul(Akk_inv.float(), rhs_u)
    u = rearrange(u5, 'b h n c v -> b (n c) h v')
    return w, u

# Run step 1 once to get w, u
w, u = step1()

# Step 2: state fwd
def step2():
    return chunk_kda_state_fwd_cache_optimized(
        q=q, k=k, g=g_cumsum_log2, w=w, u=u,
        scale=scale, chunk_size=BT, max_exp_arg=max_exp, use_exp2=True,
    )

cache = step2()
v_new_bt = rearrange(cache['v_new'], 'b h n c v -> b (n c) h v')
h = cache['S_all'].permute(0, 2, 1, 3, 4)

# Step 3: dAv
def step3():
    return chunk_kda_bwd_dAv(v_new_bt, Aqk, do, scale, BT)

dv_intra, dAqk_5d = step3()
dAqk = (dAqk_5d * scale).permute(0, 2, 3, 1, 4).reshape(B, T, H, BT)

# Step 4: state bwd
def step4():
    return chunk_kda_state_bwd_dhu(
        q=q, k=k, w=w, gk=g_cumsum_log2,
        do=do, dv=dv_intra, scale=scale, chunk_size=BT, max_exp_arg=max_exp, use_exp2=True,
    )

dh, dh0, dv_total = step4()

# Step 5: v3
A_flat = Akk_inv.permute(0, 2, 3, 1, 4).reshape(B, T, H, BT)
def step5():
    return _v3_mod.chunk_kda_bwd_wy_dqkg_fused_v3(
        q=q, k=k, v=v, v_new=v_new_bt, g=g_cumsum_log2, beta=beta,
        A=A_flat, h=h, do=do, dh=dh, dv=dv_total,
        scale=scale, chunk_size=BT,
    )

dq5, dk5, dv2_5, db5, dg5, dAkk5 = step5()

# Step 6: intra
def step6():
    return _intra_mod.chunk_kda_bwd_intra_v2(
        q=q, k=k, g=g_cumsum_log2, beta=beta,
        dAqk=dAqk, dAkk=dAkk5,
        dq=dq5, dk=dk5, db=db5, dg=dg5,
        chunk_size=BT, sub_chunk_size=16,
    )

print(f"Pipeline v2 step timing (B={B}, T={T}, H={H}, K={K}):")
total = 0
total += time_step("Step 0: cumsum", lambda: chunk_local_cumsum(g.float(), chunk_size=BT))
total += time_step("Step 1: recompute w,u", step1)
total += time_step("Step 2: state fwd", step2)
total += time_step("Step 3: dAv", step3)
total += time_step("Step 4: state bwd", step4)
total += time_step("Step 5: v3 (wy_dqkg)", step5)
total += time_step("Step 6: intra", step6)
print(f"  Total: {total:.2f} ms")
