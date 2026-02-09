# torch_npu 优化算子文档

本文档记录 torch_npu 提供的优化算子及其底层实现方式。

## 1. 调用链路

```
Python API (torch_npu.xxx / torch.ops.npu.xxx)
        ↓
C++ 绑定 (torch_npu/csrc/)
        ↓
CANN OP API (aclnn*)
        ↓
Ascend C / TBE 算子 (NPU 硬件执行)
```

## 2. 核心融合算子

### 2.1 Flash Attention 系列

| 算子 | 功能 | 说明 |
|------|------|------|
| `npu_fusion_attention` | Flash Attention 前向 | 单 kernel 实现 QKV attention |
| `npu_fusion_attention_grad` | Flash Attention 反向 | 单 kernel 实现梯度计算 |
| `npu_fused_attention_score_fwd` | Attention Score 前向 | softmax(QK^T)V |
| `npu_fused_attention_score_grad` | Attention Score 反向 | 梯度计算 |
| `npu_fused_attention_layernorm_qkv_fwd` | LayerNorm + QKV 融合 | 减少内存访问 |
| `npu_fused_attention_qkv_grad` | QKV 梯度融合 | 反向传播优化 |

**使用示例：**
```python
import torch_npu

# Flash Attention
attention_out, softmax_max, softmax_sum, softmax_out, seed, offset, numels = \
    torch_npu.npu_fusion_attention(
        query, key, value,
        head_num=32,
        input_layout="BNSD",  # 或 "BSH", "SBH"
        scale=1.0 / math.sqrt(head_dim),
        keep_prob=1.0,  # dropout keep probability
        atten_mask=attention_mask,  # 可选
    )
```

### 2.2 线性层优化

| 算子 | 功能 | 说明 |
|------|------|------|
| `npu_linear` | 优化的线性层 | 融合 matmul + bias |
| `LinearA8W8Quant` | INT8 量化线性层 | A8W8 量化推理 |
| `LinearQuant` | 量化线性层 | 通用量化 |
| `LinearWeightQuant` | 权重量化线性层 | 仅权重量化 |

## 3. 检测/目标检测算子

| 算子 | 功能 |
|------|------|
| `npu_multiclass_nms` | 多类别 NMS |
| `npu_batched_multiclass_nms` | 批量多类别 NMS |
| `npu_iou` | IoU 计算 |
| `npu_giou` | GIoU 计算 |
| `npu_diou` | DIoU 计算 |
| `npu_ciou` | CIoU 计算 |
| `npu_ptiou` | Point IoU |
| `npu_bbox_coder_encode_yolo` | YOLO 边界框编码 |
| `npu_bbox_coder_encode_xyxy2xywh` | xyxy → xywh 转换 |
| `npu_bbox_coder_decode_xywh2xyxy` | xywh → xyxy 转换 |

## 4. 优化模块 (torch_npu.contrib)

### 4.1 归一化层

| 模块 | 功能 | 优化点 |
|------|------|--------|
| `FastBatchNorm1d` | 1D BatchNorm | 使用 int32 计数 |
| `FastBatchNorm2d` | 2D BatchNorm | 使用 int32 计数 |
| `FastBatchNorm3d` | 3D BatchNorm | 使用 int32 计数 |
| `FastSyncBatchNorm` | 同步 BatchNorm | 分布式优化 |

### 4.2 注意力模块

| 模块 | 功能 |
|------|------|
| `MultiheadAttention` | 优化的多头注意力 |
| `npu_fused_attention` | 融合 attention (已废弃，用 npu_fusion_attention) |
| `npu_fused_attention_with_layernorm` | 融合 LayerNorm + Attention |

### 4.3 Dropout 优化

| 模块 | 功能 |
|------|------|
| `NpuDropPath` | 优化的 DropPath |
| `NpuFairseqDropout` | Fairseq 风格 Dropout |
| `NpuCachedDropout` | 缓存 mask 的 Dropout |
| `dropout_with_byte_mask` | 使用 byte mask 的 Dropout |

### 4.4 其他优化模块

| 模块 | 功能 |
|------|------|
| `ROIAlign` | ROI Align 操作 |
| `PSROIPool` | PS ROI Pooling |
| `DCNv2` / `ModulatedDeformConv` | 可变形卷积 |
| `ChannelShuffle` | 通道 shuffle |
| `Mish`, `SiLU`, `Swish` | 激活函数 |
| `BiLSTM` | 双向 LSTM |
| `Focus` | YOLO Focus 层 |

## 5. 优化函数 (torch_npu.contrib.function)

| 函数 | 功能 |
|------|------|
| `roll` | 优化的 tensor roll |
| `matmul_transpose` | 融合 matmul + transpose |
| `fuse_add_softmax_dropout` | 融合 add + softmax + dropout |
| `npu_fast_condition_index_put` | 快速条件索引赋值 |

## 6. 底层实现方式

### 6.1 Ascend C

Ascend C 是华为 NPU 的原生编程语言，类似 CUDA C：
- 直接访问 NPU 硬件资源
- 最高性能
- 需要华为工具链

**典型算子**：`npu_fusion_attention`、基础数学运算

### 6.2 TBE (Tensor Boost Engine)

TBE 是基于 TVM 的算子开发框架：
- 使用 Python DSL 描述计算
- 自动生成 NPU 代码
- 开发效率较高

**典型算子**：部分融合算子、自定义算子

### 6.3 ACLNN

ACLNN 是 CANN 提供的高层 API：
- 封装底层 Ascend C/TBE 算子
- 提供统一接口
- torch_npu 主要通过 ACLNN 调用底层算子

## 7. 与 KDA 的关系

### 7.1 为什么 KDA 不能直接用 npu_fusion_attention

| 特性 | 标准 Attention | KDA |
|------|---------------|-----|
| 公式 | softmax(QK^T/√d)V | 指数门控 + 三角求解 + 状态递归 |
| 计算图 | 单一 | 复杂（多步骤） |
| 状态 | 无 | 有递归状态 S |

KDA 的计算公式与标准 attention 完全不同，无法复用 `npu_fusion_attention`。

### 7.2 KDA 优化路径

1. **当前方案**：Triton-Ascend + PyTorch 混合
   - 使用 Triton 实现部分 kernel
   - 使用 PyTorch 实现复杂逻辑
   - 性能受限于 kernel launch 开销

2. **理想方案**：NPU 原生 KDA 算子
   - 用 Ascend C 实现完整 KDA
   - 单 kernel 处理所有计算
   - 需要华为工具链支持

## 8. 参考资料

- torch_npu 源码：`/sharedata/sy/code/pytorch/torch_npu/`
- CANN 文档：https://www.hiascend.com/document
- Ascend C 编程指南：CANN 开发者文档
