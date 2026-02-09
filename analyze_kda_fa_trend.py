#!/usr/bin/env python
"""Analyze KDA vs FA performance trend."""
import numpy as np

# 收集的数据
data = [
    (512, 54.78, 0.88),
    (1024, 109.32, 0.57),
    (2048, 218.21, 1.16),
    (4096, 232.90, 1.55),
    (8192, 440.86, 4.47),
    (16384, 860.30, 15.35),
    (32768, 1736.84, 59.66),
    (65536, 3816.18, 225.46),
    (131072, 7695.69, 888.47),
]

print("=" * 70)
print("KDA vs NPU Flash Attention Performance Comparison")
print("=" * 70)
print(f"{'Seq Len':<12} {'KDA (ms)':<14} {'FA (ms)':<14} {'KDA/FA':<10} {'FA Growth':<10}")
print("-" * 70)

for i, (s, k, f) in enumerate(data):
    ratio = k / f
    if i > 0:
        fa_growth = f / data[i-1][2]
        print(f"{s:<12} {k:<14.2f} {f:<14.2f} {ratio:<10.1f}x {fa_growth:<10.2f}x")
    else:
        print(f"{s:<12} {k:<14.2f} {f:<14.2f} {ratio:<10.1f}x -")

print()
print("=" * 70)
print("Growth Trend Analysis")
print("=" * 70)

# Use last few points for fitting
seq_lens = np.array([s for s, _, _ in data[-4:]])
kda_times = np.array([k for _, k, _ in data[-4:]])
fa_times = np.array([f for _, _, f in data[-4:]])

# KDA: linear fit t = a * T
kda_slope = np.mean(kda_times / seq_lens)
print(f"KDA per-token time: {kda_slope * 1000:.4f} us/token")

# FA: quadratic fit t = b * T^2
fa_coef = np.mean(fa_times / (seq_lens ** 2))
print(f"FA per-token^2 time: {fa_coef * 1e9:.6f} ns/token^2")

# Crossover: a * T = b * T^2 => T = a / b
crossover = kda_slope / fa_coef
print(f"\nPredicted crossover: {crossover:,.0f} tokens ({crossover/1024:.0f}K)")
print(f"After this length, KDA should theoretically be faster than FA")

# Verify prediction
print()
print("=" * 70)
print("Prediction Verification")
print("=" * 70)
test_lens = [131072, 262144, 524288, 1048576, 2097152]
for t in test_lens:
    pred_kda = kda_slope * t
    pred_fa = fa_coef * t * t
    ratio = pred_kda / pred_fa
    winner = "KDA" if ratio < 1 else "FA"
    print(f"T={t:>8} ({t//1024:>4}K): KDA={pred_kda/1000:>8.1f}s, FA={pred_fa/1000:>8.1f}s, KDA/FA={ratio:.2f}x -> {winner} wins")

print()
print("=" * 70)
print("Conclusions")
print("=" * 70)
print(f"1. NPU Flash Attention is always faster than KDA in tested range (<=131K)")
print(f"2. Predicted crossover point: ~{crossover/1024:.0f}K tokens")
print(f"3. At {crossover/1024:.0f}K length, FA would need {fa_coef * crossover * crossover / 1000:.0f}s - impractical")
print(f"4. KDA's advantage is memory efficiency (O(T) vs O(T^2)), not speed")
