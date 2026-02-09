#!/bin/bash
# 方案3: 安装本地路径包的脚本
# 使用方法: 在容器内运行此脚本，前提是已挂载昇腾工具包目录

set -e

echo "=========================================="
echo "方案3: 安装本地路径包（完全迁移环境）"
echo "=========================================="

# 激活 conda 环境
source /opt/conda/etc/profile.d/conda.sh
conda activate py310

# 检查必要的目录是否存在
if [ ! -d "/usr/local/Ascend/ascend-toolkit" ]; then
    echo "警告: /usr/local/Ascend/ascend-toolkit 不存在，请挂载昇腾工具包目录"
    echo "运行示例: docker run -v /usr/local/Ascend:/usr/local/Ascend ..."
fi

# 安装 apex (如果存在)
if [ -f "/sharedata/sy/apex/apex/dist/apex-0.1+ascend-cp310-cp310-linux_aarch64.whl" ]; then
    echo "安装 apex..."
    pip install /sharedata/sy/apex/apex/dist/apex-0.1+ascend-cp310-cp310-linux_aarch64.whl
else
    echo "跳过 apex (文件不存在)"
fi

# 安装 torch_npu (如果存在)
if [ -f "/sharedata/zimoliu/torch_npu-2.6.0-cp310-cp310-manylinux_2_28_aarch64.whl" ]; then
    echo "安装 torch_npu..."
    pip install /sharedata/zimoliu/torch_npu-2.6.0-cp310-cp310-manylinux_2_28_aarch64.whl
else
    echo "跳过 torch_npu (文件不存在，尝试从昇腾工具包安装)"
    # 尝试从昇腾工具包安装
    if [ -d "/usr/local/Ascend/ascend-toolkit" ]; then
        echo "查找 torch_npu whl 文件..."
        find /usr/local/Ascend -name "torch_npu*.whl" -type f | head -1 | xargs -I {} pip install {} || echo "未找到 torch_npu"
    fi
fi

# 安装昇腾工具包中的 Python 包
if [ -d "/usr/local/Ascend/ascend-toolkit" ]; then
    echo "安装昇腾工具包中的 Python 包..."
    
    # 查找并安装工具包中的 whl 文件
    TOOLKIT_WHL_DIRS=(
        "/usr/local/Ascend/ascend-toolkit/latest/toolkit/tools"
        "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
        "/root/selfgz96235205/compiler/lib64"
        "/root/selfgz2712118142/hccl/lib64"
    )
    
    for dir in "${TOOLKIT_WHL_DIRS[@]}"; do
        if [ -d "$dir" ]; then
            echo "从 $dir 安装包..."
            find "$dir" -name "*.whl" -type f | while read whl; do
                echo "  安装: $whl"
                pip install "$whl" || echo "  安装失败: $whl"
            done
        fi
    done
else
    echo "警告: 昇腾工具包目录不存在，跳过工具包中的包安装"
fi

# 验证安装
echo ""
echo "=========================================="
echo "验证安装结果"
echo "=========================================="
python -c "
import sys
packages = ['apex', 'torch_npu', 'hccl']
missing = []
for pkg in packages:
    try:
        __import__(pkg)
        print(f'✓ {pkg} 已安装')
    except ImportError:
        print(f'✗ {pkg} 未安装')
        missing.append(pkg)

if missing:
    print(f'\n警告: 以下包未安装: {missing}')
    sys.exit(1)
else:
    print('\n所有关键包已安装！')
"

echo ""
echo "=========================================="
echo "方案3安装完成！"
echo "=========================================="
