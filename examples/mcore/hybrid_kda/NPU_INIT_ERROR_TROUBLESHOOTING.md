# NPU 初始化错误排查指南

## 错误信息

```
RuntimeError: SetPrecisionMode:build/CMakeFiles/torch_npu.dir/compiler_depend.ts:155 
NPU function error: at_npu::native::AclSetCompileopt(aclCompileOpt::ACL_PRECISION_MODE, precision_mode), 
error code is 500001

Failed to import Python module [ValueError: Cannot find global function cce.product_init.]
GEInitialize failed
```

## 可能原因

1. **CANN 环境未正确初始化**
   - CANN 工具链未安装或路径不正确
   - `set_env.sh` 未正确 source

2. **NPU 驱动/固件问题**
   - NPU 驱动版本不匹配
   - NPU 固件需要更新

3. **多进程冲突**
   - 多个进程同时初始化 NPU
   - 之前的进程未正确清理

4. **环境变量缺失**
   - 缺少必要的 NPU 环境变量

## 解决方案

### 1. 检查 CANN 环境

```bash
# 检查 CANN 是否安装
ls -l /usr/local/Ascend/ascend-toolkit/

# 如果存在，source 环境变量（在脚本开头添加）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 添加环境变量

已在脚本中添加以下环境变量：
```bash
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export NPU_ASD_ENABLE=0
```

### 3. 检查 NPU 状态

```bash
# 检查 NPU 设备状态
npu-smi info

# 检查是否有其他进程占用
ps aux | grep python | grep pretrain
```

### 4. 清理 NPU 状态

```bash
# 如果有残留进程，先清理
pkill -f pretrain_gpt.py

# 等待几秒后重试
sleep 5
```

### 5. 检查 ascend log

```bash
# 查看详细的错误日志
tail -f /var/log/ascend_seclog/ascend_*.log
# 或
cat ~/ascend/log/plog/plog-*.log | tail -100
```

### 6. 重启 NPU 服务（如果可能）

```bash
# 如果系统支持，重启 NPU 服务
# 注意：这需要管理员权限，可能影响其他任务
```

### 7. 检查 torch_npu 版本

```bash
python -c "import torch_npu; print(torch_npu.__version__)"
```

确保 torch_npu 版本与 CANN 版本匹配。

## 临时解决方案

如果问题持续存在，可以尝试：

1. **减少并行进程数**：将 `NPUS_PER_NODE` 从 16 减少到 8 或更少
2. **使用单卡测试**：先用单卡测试是否能正常初始化
3. **检查系统资源**：确保有足够的系统资源（内存、文件描述符等）

## 联系支持

如果以上方法都无法解决，可能需要：
1. 联系 NPU 技术支持
2. 检查 ascend 日志获取更详细的错误信息
3. 确认 CANN 和 torch_npu 版本兼容性

