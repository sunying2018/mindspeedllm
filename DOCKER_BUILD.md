# Docker 构建说明

本文档说明如何将 MindSpeed-LLM 环境固化为 Docker 镜像。

## 前置要求

1. 已安装 Docker
2. 昇腾工具包（如果需要使用 NPU 功能）

## 构建镜像

### 基础构建

```bash
cd /sharedata/sy/code/MindSpeed-LLM
docker build -t mindspeed-llm:latest .
```

### 使用缓存构建（推荐）

```bash
docker build --cache-from mindspeed-llm:latest -t mindspeed-llm:latest .
```

## 运行容器

### 基础运行

```bash
docker run -it --rm mindspeed-llm:latest
```

### 挂载数据目录

```bash
docker run -it --rm \
  -v /path/to/data:/workspace/data \
  -v /path/to/checkpoints:/workspace/checkpoints \
  mindspeed-llm:latest
```

### 使用昇腾 NPU（需要昇腾驱动支持）

```bash
docker run -it --rm \
  --device=/dev/davinci0 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/ascend-toolkit:/usr/local/Ascend/ascend-toolkit \
  mindspeed-llm:latest
```

## 环境说明

- **基础镜像**: Ubuntu 20.04
- **Python 版本**: 3.10.19
- **Conda 环境**: Miniforge3 (py310)
- **工作目录**: /workspace/MindSpeed-LLM

## 注意事项

1. **昇腾相关包**: `requirements_freeze.txt` 中包含一些本地路径的包（如 apex、asc_opc_tool 等），这些包需要从昇腾工具包中安装，Dockerfile 中已注释相关安装步骤。

2. **环境变量**: 昇腾相关的环境变量已在 Dockerfile 中设置，但实际路径可能需要根据昇腾工具包的安装位置进行调整。

3. **依赖安装**: 如果使用 `requirements_freeze.txt`，需要先处理其中的本地路径依赖。

## 验证环境

进入容器后，可以运行以下命令验证环境：

```bash
# 激活 conda 环境
conda activate py310

# 检查 Python 版本
python --version

# 检查关键包
python -c "import torch; import einops; print('OK')"

# 运行测试脚本
cd /workspace/MindSpeed-LLM
python megatron/ext/fla_kda/ops/triton_chunk/check_dk_dg_accuracy.py
```

## 故障排查

1. **conda 环境激活失败**: 使用 `conda run -n py310` 代替 `source activate py310`
2. **昇腾相关包缺失**: 需要挂载昇腾工具包目录或从昇腾官方镜像构建
3. **权限问题**: 使用 `--privileged` 标志（不推荐，仅用于调试）
