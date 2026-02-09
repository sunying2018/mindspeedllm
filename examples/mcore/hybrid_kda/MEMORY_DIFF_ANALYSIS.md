# 显存差异分析：hybrid_kda vs baseline

## 关键差异总结

### 1. **最关键的差异：缺少 `--swap-optimizer`** ⚠️⚠️⚠️
- **baseline**: 有 `--swap-optimizer`
- **hybrid_kda**: 没有（注释说因为KDA不兼容）
- **影响**: 优化器状态（Adam的momentum和variance）会占用大量显存，`--swap-optimizer`可以将这些状态交换到CPU，节省约 **30-50% 的显存**
- **建议**: 这是导致OOM的主要原因之一

### 2. **缺少 `--schedules-method dualpipev`**
- **baseline**: 有 `--schedules-method dualpipev`
- **hybrid_kda**: 没有
- **影响**: dualpipe可以优化pipeline并行的显存使用，通过更好的调度减少峰值显存
- **建议**: 可以尝试添加，但需要确认是否与KDA兼容

### 3. **KDA注意力机制本身**
- **baseline**: 全部使用MLA（Multi-Latent Attention）
- **hybrid_kda**: 12层使用KDA（`--attn-layer-type-freq "([1]*3+[0])*4"`）
- **影响**: KDA需要存储额外的状态（如chunk状态、累积和等），比MLA占用更多显存
- **估算**: 每层KDA可能比MLA多占用 **10-20% 的显存**

### 4. **MoE配置差异（这个实际上更省显存）**
- **baseline**: `--num-experts 128`
- **hybrid_kda**: `--num-experts 32`
- **影响**: hybrid_kda的experts更少，应该更省显存，不是问题

### 5. **缺少 `--spec` 参数**
- **baseline**: 有 `--spec mindspeed_llm.tasks.models.spec.deepseek_spec layer_spec`
- **hybrid_kda**: 没有
- **影响**: 可能影响模型结构的优化，但显存影响较小

## 显存占用估算

假设baseline显存占用为100%：

1. **缺少 `--swap-optimizer`**: +40-50% 显存
2. **KDA vs MLA**: +15-25% 显存（12层KDA）
3. **缺少 dualpipe**: +5-10% 显存
4. **更少的experts**: -5% 显存

**总计**: hybrid_kda可能比baseline多占用 **55-80% 的显存**

## 解决方案建议

### 优先级1：尝试启用 `--swap-optimizer`
如果KDA实现支持，这是最有效的优化：
```bash
MEM_ARGS="
    --mtp-mem-efficient-logits \
    --swap-optimizer \
    --recompute-granularity full \
    --recompute-method block \
    --recompute-num-layers 8 \
"
```

### 优先级2：增加pipeline并行度
将 `PP=2` 改为 `PP=4` 或 `PP=8`，可以显著减少每个rank的显存占用

### 优先级3：减少KDA层数
将 `ATTN_PATTERN="([1]*3+[0])*4"` 改为更少的KDA层，例如：
- `ATTN_PATTERN="([1]*2+[0]*6)*2"` (8层KDA)
- `ATTN_PATTERN=4` (每4层一个KDA)

### 优先级4：尝试添加 dualpipe
```bash
DUALPIPE_ARGS="
    --schedules-method dualpipev \
"
```

### 优先级5：降低序列长度
如果以上都不行，将 `SEQ_LEN=4096` 改为 `SEQ_LEN=2048`

