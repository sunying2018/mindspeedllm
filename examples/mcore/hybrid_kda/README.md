# Hybrid MLA/KDA Attention

本目录包含使用混合 MLA (Multi-Latent Attention) 和 KDA (Kimi Delta Attention) 注意力机制的示例脚本。

## 概述

Hybrid-KDA 功能允许在同一个模型中混合使用不同的注意力机制：
- **MLA (Multi-Latent Attention)**: 高效的多延迟注意力机制，适用于处理长序列
- **KDA (Kimi Delta Attention)**: 线性注意力机制，提供更好的效率和可扩展性

## 依赖

使用 KDA 需要安装 FLA (Flash Linear Attention) 包：

```bash
pip install fla-flash-linear-attention
```

## 关键参数

### `--attn-layer-type-freq`

控制哪些层使用 KDA，哪些层使用 MLA：

| 值 | 描述 |
|---|---|
| `0` | 所有层使用 MLA（默认）|
| `1` | 所有层使用 KDA |
| `N` | 每 N 层中有一层使用 KDA，其余使用 MLA |
| `"pattern"` | 自定义模式，如 `"([1]*2+[0]*6)"` |

### 模式说明

在模式字符串中：
- `1` = KDA 层
- `0` = MLA 层

示例：
- `"([1]*3+[0])*4"`: 3 个 KDA 层 + 1 个 MLA 层，重复 4 次 → 共 16 层
- `"([0]*2+[1]*14)"`: 2 个 MLA 层 + 14 个 KDA 层
- `"([1]+[0]*7)*8"`: 每 8 层中第一层是 KDA，其余 7 层是 MLA

## 使用示例

### 基本用法

```bash
# 所有层使用 KDA
--attn-layer-type-freq 1

# 每 4 层有一层使用 KDA
--attn-layer-type-freq 4

# 自定义模式
--attn-layer-type-freq "([1]*3+[0])*4"
```

### 与 MoE 结合

Hybrid-KDA 可以与 MoE (Mixture of Experts) 层结合使用：

```bash
--attn-layer-type-freq "([1]*3+[0])*4" \
--moe-layer-freq "([0]*2+[1]*14)" \
--num-experts 64 \
```

## 文件说明

- `pretrain_hybrid_kda_example.sh`: 预训练示例脚本

## 注意事项

1. KDA 层不使用旋转位置编码 (RoPE)，位置信息通过其他方式处理
2. 确保安装了 fla 包才能使用 KDA
3. MLA 配置参数（如 `--q-lora-rank`、`--kv-lora-rank` 等）仍然需要设置，它们会应用于 MLA 层

## 相关文件

核心实现位于：
- `megatron/core/transformer/kda_attention.py`: KDA 注意力模块
- `megatron/core/models/gpt/kda_layer_specs.py`: 混合层规范定义
- `megatron/training/arguments.py`: 参数定义

