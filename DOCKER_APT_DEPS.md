# Dockerfile 中的 APT 依赖说明

## 概述

Dockerfile 中包含了编译和运行 Python 包所需的所有系统依赖。这些依赖分为几个类别：

## 依赖分类

### 1. 基础工具
- `wget` - 下载文件
- `curl` - HTTP 客户端
- `git` - 版本控制
- `vim` - 文本编辑器

### 2. 编译工具链
- `build-essential` - 包含 gcc, g++, make 等基础编译工具
- `gcc` - GNU C 编译器
- `g++` - GNU C++ 编译器
- `make` - 构建工具

### 3. 构建工具
- `cmake` - 跨平台构建系统（某些 Python 包需要）
- `ninja-build` - 快速构建系统
- `pkg-config` - 管理编译和链接标志

### 4. Python 扩展编译所需的开发库

这些库用于编译 Python C 扩展模块：

#### 加密和安全
- `libffi-dev` - Foreign Function Interface（用于 ctypes）
- `libssl-dev` - OpenSSL 开发库（用于加密、HTTPS 等）

#### 压缩库
- `libbz2-dev` - bzip2 压缩库
- `liblzma-dev` - XZ 压缩库
- `zlib1g-dev` - zlib 压缩库

#### 图像处理
- `libjpeg-dev` - JPEG 图像库（Pillow 等需要）
- `libpng-dev` - PNG 图像库
- `libtiff-dev` - TIFF 图像库

#### XML 处理
- `libxml2-dev` - XML 解析库
- `libxslt1-dev` - XSLT 转换库

#### 其他系统库
- `libreadline-dev` - 命令行编辑库
- `libsqlite3-dev` - SQLite 数据库库
- `libncurses-dev` - 终端控制库
- `libgdbm-dev` - GNU dbm 数据库库
- `libexpat1-dev` - XML 解析库

### 5. 数学库（用于 numpy, scipy 等）

- `libopenblas-dev` - OpenBLAS 线性代数库
- `liblapack-dev` - LAPACK 线性代数库
- `libatlas-base-dev` - ATLAS 线性代数库

这些库提供高性能的数学运算支持，对 numpy、scipy 等科学计算包很重要。

### 6. 网络库
- `libcurl4-openssl-dev` - cURL 库（某些包可能需要）

## 为什么需要这些依赖？

### 编译 Python C 扩展
许多 Python 包包含 C/C++ 扩展模块，需要编译：
- `numpy` - 需要数学库和编译工具
- `scipy` - 需要数学库和编译工具
- `pandas` - 可能需要编译某些组件
- `cryptography` - 需要 OpenSSL
- `Pillow` - 需要图像库
- `lxml` - 需要 XML 库

### 从源码安装
如果 PyPI 上没有预编译的 wheel 包，或者需要特定版本，可能需要从源码编译。

### Conda 环境
虽然使用 conda/miniforge，但某些包仍可能需要系统库来编译。

## 依赖大小

这些依赖会增加镜像大小，但：
- 对于开发和生产环境是必需的
- 可以通过多阶段构建优化（如果需要）
- 相比 Python 包，系统库体积相对较小

## 可选依赖

如果镜像体积是主要考虑，可以考虑：
1. 使用多阶段构建，只在构建阶段安装开发库
2. 只安装运行时必需的库（不安装 -dev 包）
3. 使用预编译的 wheel 包，减少编译需求

但对于完全迁移环境，建议保留所有依赖。

## 验证安装

构建镜像后，可以验证：

```bash
# 检查关键库
ldconfig -p | grep -E "ssl|ffi|bz2|lzma|zlib|jpeg|png|xml|sqlite"

# 检查编译工具
gcc --version
g++ --version
cmake --version

# 测试 Python 包编译
python -c "import numpy; import scipy; print('OK')"
```

## 常见问题

### Q: 为什么需要这么多 -dev 包？
A: -dev 包包含头文件和链接库，是编译 C 扩展所必需的。运行时只需要对应的运行时库（通常已包含在基础镜像中）。

### Q: 能否减少依赖？
A: 可以，但可能导致某些包无法编译。建议先完整安装，确认所有包都能正常工作后，再逐步减少。

### Q: 这些依赖会增加多少镜像大小？
A: 大约增加 200-300MB，但这是确保环境完整性的必要代价。
