# QUICK_START — bitsandbytes-mars

详细编译 / 验证 / 运行步骤（根 README 对应节只保留可复制代码块；约束与踩坑见
`AGENTS.md`）。

## 1. 环境

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir        # nvcc/gnu -> cucc 包装器目录
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000         # 目标架构（多架构用逗号分隔）
export MAX_JOBS=16
```

运行/验证环境另需：

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc             # 运行时必需（Mars torch USE_HPCC 门控，AGENTS §5.5）
```

## 2. 编译构建

```bash
bash build_mars.sh
# 产物：bitsandbytes/libbitsandbytes_cuda116.so + dist/bitsandbytes-*-cp312-cp312-linux_x86_64.whl
```

要点（与上游 CMake 路径等价，详见 AGENTS.md §4.2）：

1. `compat/cub` 符号链接 → `$HPCC_PATH/include/hccub`（hccub 保留 `namespace cub`）。
2. `.cu`/`.cpp` 经 nvcc（→cucc→htcc）编译；链接经 nvcc 驱动，cu-bridge 追加
   `-fgpu-rdc --hpcc-link` 等；`-lcublas/-lcublasLt/-lcusparse` 经 SDK 适配头落到
   hcBLAS/hcBLASLt/hcSPARSE（INT8 GEMM 走 hcBLASLt IMMA 路径）。
3. wheel 版本段为 mars 版本标识（PEP 440 本地段，setuptools 规范化连字符→点号；
   `pip install` 实测可解析为准）。
4. 原生库为纯 ctypes 共享库，**不链接 torch**。

## 3. 安装

```bash
pip install dist/bitsandbytes-*-cp312-cp312-linux_x86_64.whl
# 离线（air-gapped）：bash mars/scripts/install_deps.sh（--no-index --find-links <wheelhouse>）
```

## 4. 验证

```bash
# 一键 runner（GPU flock 排队 + HPCC 环境自动设置）
bash mars/tests/run_all.sh
# 双轨探针（vs torch 参考 + 独立量化 oracle，45 项）
python verify_mars.py
```

测试注意事项（AGENTS.md §6 / 技能在案坑）：

- **不要在源码树目录里跑测试**：源码树 `bitsandbytes/`（无 .so）会 shadow 已装
  wheel → `lib=None`；用 run_all.sh（已拷入临时目录）或中立目录。
- GPU 锁：共享机 `flock -w 7200 /home/test/.gpu-test.lock <cmd>` 排队。
- KNOWN-FAIL 机制 = 取证后的已记录缺陷（厂商参照对照），不阻断套件。

## 5. 运行（使用示例）

```python
import torch, bitsandbytes as bnb
# INT8 向量化行 absmax：nn.Linear8bitLt / bnb.functional.int8_linear_matmul
# 4-bit 量化：nn.Linear4bit / quantize_4bit + dequantize_4bit（NF4/FP4）
# 8-bit 优化器：bnb.optim.AdamW8bit
```

完整 API 面与验证口径见 `AGENTS.md` §6–§7 与 `mars/reports/` 清单。
