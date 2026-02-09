# KDA Triton 优化文档索引

## 📊 核心发现总结

### KDA vs NPU Flash Attention 性能对比

| 序列长度 | KDA Triton | NPU FA | 比率 |
|---------|------------|--------|------|
| 2K | 26.92 ms | 0.514 ms | 52x 慢 |
| 8K | 107.5 ms | 8.2 ms | 13x 慢 |
| 32K | 430 ms | 131 ms | 3.3x 慢 |
| 131K | 7696 ms | 888 ms | 8.7x 慢 |

### 根本原因

KDA 慢的原因**不是算法复杂度**，而是:
1. **Kernel启动开销**: ~500次 kernel launch vs NPU FA 的 1次
2. **Python循环开销**: 32次迭代的 Python 循环
3. **硬件利用率**: KDA <1% vs NPU FA 36%

### 主要瓶颈分解

| 组件 | 时间 | 占比 |
|------|------|------|
| solve_triangular | 95ms | 44% |
| Kernel launch overhead | ~16ms | 60% (估计) |
| Python loop overhead | ~5ms | 19% |
| Memory bandwidth | ~6ms | 21% |

---

## 📁 保留的核心文件

### 性能测试脚本

| 文件 | 用途 | 运行方式 |
|------|------|---------|
| `benchmark_kda_vs_mla.py` | KDA vs NPU FA 性能对比 | `python benchmark_kda_vs_mla.py` |
| `profile_kda_components.py` | KDA 组件时间分析 | `python profile_kda_components.py` |
| `analyze_kda_bottleneck_detailed.py` | 瓶颈详细分析 | `python analyze_kda_bottleneck_detailed.py` |
| `test_solve_alternatives.py` | solve_triangular 替代方案 | `python test_solve_alternatives.py` |
| `verify_fa_usage.py` | 验证训练脚本 FA 使用 | `python verify_fa_usage.py` |
| `analyze_kda_fa_trend.py` | 性能趋势分析 | `python analyze_kda_fa_trend.py` |

### 核心文档

| 文件 | 内容 |
|------|------|
| `megatron/ext/fla_kda/ops/triton_chunk/OPTIMIZATION_STATUS.md` | 优化状态和基准测试结果 |
| `examples/mcore/hybrid_kda/pretrain_hybrid_kda_triton.sh` | 训练脚本配置 |

### 原有项目文件 (未修改)

| 文件 | 用途 |
|------|------|
| `pretrain_gpt.py` | GPT 预训练入口 |
| `pretrain_mamba.py` | Mamba 预训练入口 |
| `inference.py` | 推理脚本 |
| `evaluation.py` | 评估脚本 |
| `convert_ckpt.py` / `convert_ckpt_v2.py` | 检查点转换 |
| `preprocess_data.py` / `preprocess_prompt.py` | 数据预处理 |
| `setup.py` | 安装脚本 |

---

## 🗑️ 已删除的文件

已删除 **150+** 个临时测试/调试文件，包括:
- `test_*.py` 系列 (140+ 个调试测试)
- `profile_*.py` 系列 (20+ 个性能分析)
- `analyze_*.py` 系列 (10+ 个分析脚本)
- `benchmark_*.py` 系列 (3 个基准测试)
- 冗余的 markdown 文档 (20+ 个)

---

## 🎯 优化方向

要让 KDA 达到 NPU FA 的性能，需要:
1. **NPU 原生 KDA kernel** (类似 `npu_fusion_attention`)
2. **激进的 kernel 融合** 减少 launch 次数

---

## 📈 当前训练性能

- **当前**: 34.8-34.9 TFLOP/s/GPU
- **提升**: +40.3% (从基线 24.8)
- **配置**: TP=2, PP=2, EP=4, MBS=2, GBS=32, SEQ_LEN=2048
- **层配置**: 12 KDA + 4 MLA (75% KDA, 25% MLA)
