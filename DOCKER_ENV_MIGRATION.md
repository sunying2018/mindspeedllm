# Docker 环境迁移完整说明

## 当前环境分析

### 包数量统计
- **实际环境总包数**: 133 个
- **可从 PyPI 安装**: 114 个（在 `requirements_clean.txt` 中）
- **本地路径包**: 18 个（无法在 Docker 构建时直接安装）
- **当前 Dockerfile 方案1（最小安装）**: ~72 个包
- **当前 Dockerfile 方案2（完整安装）**: 114 个包

### 本地路径包列表（18个）
这些包需要从昇腾工具包或本地路径安装，无法在 Docker 构建时直接安装：

1. `apex` - 从 `/sharedata/sy/apex/apex/dist/` 安装
2. `torch_npu` - 从本地 whl 文件安装
3. `asc_opc_tool` - 从昇腾工具包安装
4. `auto_tune` - 从昇腾工具包安装
5. `dataflow` - 从昇腾工具包安装
6. `hccl` - 从昇腾工具包安装
7. `hccl_parser` - 从昇腾工具包安装
8. `llm_datadist` - 从昇腾工具包安装
9. `llm_datadist_v1` - 从昇腾工具包安装
10. `msobjdump` - 从昇腾工具包安装
11. `op_compile_tool` - 从昇腾工具包安装
12. `op_gen` - 从昇腾工具包安装
13. `op_test_frame` - 从昇腾工具包安装
14. `opc_tool` - 从昇腾工具包安装
15. 以及其他昇腾相关工具包

## 迁移方案对比

### 方案1: 最小安装（当前默认）
**安装内容**:
- `requirements.txt` (22个核心包 + 依赖的依赖，约62个包)
- 4个重要的昇腾相关包（triton-ascend, mindspore, flash-linear-attention, fla-core）

**优点**:
- 构建速度快
- 镜像体积较小
- 适合快速测试

**缺点**:
- 依赖版本可能不完全一致
- 可能缺少一些间接依赖
- 无法完全复制环境

**适用场景**: 快速测试、开发环境

### 方案2: 完整安装（推荐用于生产）
**安装内容**:
- `requirements_clean.txt` (114个包，版本精确匹配)

**优点**:
- 环境一致性高
- 版本精确匹配
- 接近完全迁移

**缺点**:
- 构建时间较长
- 镜像体积较大
- 仍缺少18个本地路径包

**适用场景**: 生产环境、需要环境一致性

**启用方法**: 在 Dockerfile 中取消方案2的注释，注释掉方案1

### 方案3: 完全迁移（需要额外步骤）
**安装内容**:
- 方案2的所有包（114个）
- 18个本地路径包（需要运行时安装）

**实现步骤**:
1. 使用方案2构建基础镜像
2. 运行时挂载昇腾工具包目录：
   ```bash
   docker run -it --rm \
     -v /usr/local/Ascend:/usr/local/Ascend \
     -v /sharedata/sy/apex:/sharedata/sy/apex \
     mindspeed-llm:latest
   ```
3. 在容器内安装本地路径包：
   ```bash
   conda activate py310
   pip install /sharedata/sy/apex/apex/dist/apex-0.1+ascend-cp310-cp310-linux_aarch64.whl
   pip install /path/to/torch_npu-2.6.0-cp310-cp310-manylinux_2_28_aarch64.whl
   # ... 安装其他本地包
   ```

**优点**:
- 完全复制环境
- 所有包版本一致

**缺点**:
- 需要额外的运行时步骤
- 需要访问昇腾工具包

**适用场景**: 需要完全一致的环境

## 推荐方案

### 对于开发/测试环境
使用 **方案1（最小安装）**，快速构建和测试。

### 对于生产环境
使用 **方案2（完整安装）**，确保环境一致性。

### 对于需要完全复现的环境
使用 **方案3（完全迁移）**，但需要额外的运行时安装步骤。

## 验证环境完整性

进入容器后，可以运行以下命令验证：

```bash
# 激活环境
conda activate py310

# 检查关键包
python -c "import torch; import torch_npu; import triton; import mindspore; print('关键包检查通过')"

# 检查包数量
pip list | wc -l

# 运行测试脚本
cd /workspace/MindSpeed-LLM
python megatron/ext/fla_kda/ops/triton_chunk/check_dk_dg_accuracy.py
```

## 注意事项

1. **本地路径包**: 18个本地路径包无法在 Docker 构建时安装，需要在运行时挂载目录后安装。

2. **版本一致性**: 使用 `requirements_clean.txt` 可以确保版本一致，但构建时间会较长。

3. **昇腾工具包**: 如果需要使用 NPU 功能，必须挂载昇腾工具包目录。

4. **镜像大小**: 完整安装的镜像会比较大，建议使用多阶段构建或清理缓存。

5. **网络依赖**: 构建时需要网络连接来下载 PyPI 包，建议配置国内镜像源。

## 快速切换方案

在 Dockerfile 中切换方案：

```dockerfile
# 使用方案1（最小安装）
RUN conda run -n py310 pip install -r /workspace/MindSpeed-LLM/requirements.txt
RUN conda run -n py310 pip install triton-ascend==3.2.0rc4 ...

# 或使用方案2（完整安装）- 取消注释
# RUN conda run -n py310 pip install -r /workspace/MindSpeed-LLM/requirements_clean.txt
```
