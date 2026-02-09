# MindSpeed-LLM Dockerfile
# 基于昇腾环境，固化 Python 3.10 + miniforge3 环境

FROM ubuntu:20.04

# 设置环境变量，避免交互式安装
ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai \
    PYTHONUNBUFFERED=1

# 安装基础依赖
# 包含编译工具、Python 扩展编译所需的系统库
RUN apt-get update && apt-get install -y \
    # 基础工具
    wget \
    curl \
    git \
    vim \
    # 编译工具链
    build-essential \
    gcc \
    g++ \
    make \
    # 构建工具
    cmake \
    ninja-build \
    pkg-config \
    # Python 扩展编译所需的开发库
    libffi-dev \
    libssl-dev \
    libbz2-dev \
    liblzma-dev \
    zlib1g-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libxml2-dev \
    libxslt1-dev \
    libreadline-dev \
    libsqlite3-dev \
    libncurses-dev \
    libgdbm-dev \
    libexpat1-dev \
    # 数学库（numpy, scipy 等可能需要）
    libopenblas-dev \
    liblapack-dev \
    libatlas-base-dev \
    # 其他常用库
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

# 安装 Miniforge3 (conda)
ENV MINIFORGE_VERSION=23.11.0-4
ENV CONDA_DIR=/opt/conda
ENV PATH=$CONDA_DIR/bin:$PATH

RUN wget --quiet https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-aarch64.sh -O /tmp/miniforge.sh && \
    bash /tmp/miniforge.sh -b -p $CONDA_DIR && \
    rm /tmp/miniforge.sh && \
    conda clean -afy && \
    find $CONDA_DIR -follow -type f -name '*.a' -delete && \
    find $CONDA_DIR -follow -type f -name '*.pyc' -delete

# 创建 Python 3.10 环境
RUN conda create -n py310 python=3.10.19 -y && \
    conda clean -afy

# 激活环境并安装基础包
SHELL ["/bin/bash", "-c"]
RUN conda run -n py310 pip install --upgrade pip setuptools wheel

# 设置昇腾相关环境变量（需要根据实际昇腾工具包路径调整）
ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_OPP_PATH=/usr/local/Ascend/ascend-toolkit/latest/opp \
    ASCEND_AICPU_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    TOOLCHAIN_HOME=/usr/local/Ascend/ascend-toolkit/latest/toolkit \
    ATB_HOME_PATH=/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1 \
    LD_LIBRARY_PATH=/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/examples:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/tests/atbopstest:/usr/local/Ascend/driver/lib64/common/:/usr/local/Ascend/driver/lib64/driver/:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_0/lib:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_0/examples:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_0/tests/atbopstest:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64/plugin:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/opskernel:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/nnengine:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling:/usr/local/Ascend/driver/lib64/common/:/usr/local/Ascend/driver/lib64/driver/ \
    PATH=/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/bin:/usr/local/Ascend/ascend-toolkit/latest/bin:/usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin:/usr/local/Ascend/ascend-toolkit/latest/tools/ccec_compiler/bin:$PATH \
    PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH

# 设置工作目录
WORKDIR /workspace

# 复制项目文件
COPY . /workspace/MindSpeed-LLM/

# 安装项目依赖
# ============================================
# 方案1: 最小安装（推荐用于快速测试）
# ============================================
# 只安装核心依赖，依赖的依赖会自动安装（但版本可能不完全一致）
RUN conda run -n py310 pip install -r /workspace/MindSpeed-LLM/requirements.txt

# 安装重要的昇腾相关包（这些包不在 requirements.txt 中，但项目实际使用）
RUN conda run -n py310 pip install \
    triton-ascend==3.2.0rc4 \
    mindspore==2.7.1 \
    flash-linear-attention==0.4.0 \
    fla-core==0.4.0

# ============================================
# 方案2: 完整安装（推荐用于完全迁移环境）
# ============================================
# 使用 requirements_clean.txt 安装所有可从 PyPI 安装的包（114个包，版本精确匹配）
# 注意：这会安装更多包，但能确保环境一致性
# 取消下面的注释以启用完整安装（同时注释掉上面的方案1）
#
# RUN conda run -n py310 pip install -r /workspace/MindSpeed-LLM/requirements_clean.txt

# ============================================
# 本地路径包的安装说明
# ============================================
# requirements_freeze.txt 中包含18个本地路径的包（如 apex, torch_npu 等），
# 这些包无法在 Docker 构建时直接安装，需要：
# 1. 运行时挂载昇腾工具包目录
# 2. 在容器内手动安装这些包
# 3. 或使用昇腾官方提供的 Docker 镜像作为基础镜像
#
# 本地路径包列表：
# - apex, torch_npu, asc_opc_tool, auto_tune, hccl, hccl_parser 等
# 这些包通常位于：
#   /usr/local/Ascend/ascend-toolkit/... 
#   /sharedata/sy/apex/...
#   /root/selfgz.../compiler/lib64/...

# 设置默认激活 conda 环境
RUN echo "conda activate py310" >> ~/.bashrc && \
    echo "cd /workspace/MindSpeed-LLM" >> ~/.bashrc

# 设置 Python 路径
ENV PYTHONPATH=/workspace/MindSpeed-LLM:/workspace/flash-linear-attention:$PYTHONPATH

# 默认命令
CMD ["/bin/bash"]
