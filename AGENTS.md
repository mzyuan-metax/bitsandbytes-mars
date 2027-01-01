# AGENTS.md — bitsandbytes-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：bitsandbytes（k-bit 优化器与矩阵乘法库：LLM.int8()、8-bit 优化器、
  8/4-bit 量化），内部版本线 **0.45.2**（版本源：`bitsandbytes/__init__.py` 的
  `__version__`）。
- **Mars 版本**：`bitsandbytes0.45.2-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000`（X 系列 Mars GPU；构建目标
  经 `CUCC_TARGETS` 指定）。
- **迁移概要**：上游源码直移 + 构建系统适配（非符号重写）。原生库为纯 ctypes 共享库
  （不链接 torch），经 cu-bridge 工具链（nvcc→cucc→htcc）编译；INT8 GEMM 经 SDK 的
  cublasLt→hcBLASLt 适配头落到 hcBLASLt（IMMA 路径）；稀疏 matmul 落到 hcSPARSE；
  CUB 落到 SDK 的 hccub（保留 `namespace cub`）。Python API 面与上游 0.45.2 对齐，
  少量适配见 §5/§7。
- **分支**：`main`（基线）+ `0.45.2`（版本分支）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **方法论**：`mars-hpcc-offline-build` 技能（§7.2 厂商参考包取证四件套 / 双轨验证 /
  cu-bridge 构建链）。本包为上游源码直移 + 构建系统适配，非符号替换式迁移
  （不适用 `mars-hpcc-convert` 的 scan/apply/verify 流程）。
- **发布规范**：`mars-hpcc-github` 技能（仓库命名/描述、README 十节、commit/release
  规则、mars 版本标识、禁串审计）。

## 3. 目录结构

- `bitsandbytes/` — Python 包（API 面与上游一致；含适配点：`triton/triton_utils.py`、
  `functional.py`、`autograd/_functions.py`，均带 "Mars HTHPCC adaptation" 注释）
- `csrc/` — 原生源码（`kernels.cu`/`ops.cu`/`pythonInterface.cpp` 等；适配点带注释）
- `include/` — 上游内置头（BinSearch 等）
- `tests/` — 上游测试套件（未改动）
- `build_mars.sh` — Mars 构建脚本（cu-bridge 编译 + wheel）
- `verify_mars.py` — 双轨验证探针（vs torch 参考 + 独立量化 oracle）
- `CMakeLists.txt`/`setup.py`/`pyproject.toml` — 上游构建文件（NVIDIA 路径保留；
  Mars 路径走 `build_mars.sh`）
- `mars/` — 移植新增文件统一目录：`PROMPT.md`（完整提示词）、`DEPS.md`（依赖清单）、
  `reports/`（覆盖清单 ops/api-coverage.md）、`ops/`（算子测试报告）、`tests/`
  （功能测试代码，`run_all.sh` 一键）、`scripts/install_deps.sh`（离线感知）、
  `README.orig.md`（上游 README 备份）

## 4. 构建指南

### 4.1 环境（cu-bridge 编译链）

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
export HPCC_PATH=/opt/hpcc             # ⚠️ 运行时必需，见 §5.5
```

### 4.2 构建步骤

```bash
bash build_mars.sh
# 产物：bitsandbytes/libbitsandbytes_cuda116.so + dist/bitsandbytes-*-cp312-cp312-linux_x86_64.whl
# （wheel 版本段经 setuptools PEP 440 规范化：本地段连字符→点号，实测文件名形如
#  bitsandbytes-0.45.2+bitsandbytes0.45.2.hpcc3.10.2.6-...；pip install 实测可解析。
#  .so 文件名中的 cuda116 来自 torch.version.cuda="11.6"（Mars torch 的 CUDA 兼容
#  口径），cextension.py 据此加载）
```

脚本要点（与上游 CMake 路径等价）：
1. `compat/cub` 符号链接 → `$HPCC_PATH/include/hccub`（hccub 保留 `namespace cub`，
   上游 `#include <cub/...>` 直接可用）。
2. 两个 `.cu` 经 nvcc（→cucc→htcc）编译：`-O3 --use_fast_math -std=c++14 -fPIC
   -rdc=true -DBUILD_CUDA`；三个 `.cpp` 同工具链编译（宿主侧）。
3. 链接经 nvcc 驱动：cu-bridge 自动追加 `-fgpu-rdc --hpcc-link -lToolsExt_cu
   -lruntime_cu -lhcToolsExt`；`-lcudart -lcublas -lcublasLt -lcusparse` 由 SDK 适配
   头/链接翻译落到 hc 运行时与 hcBLAS/hcBLASLt/hcSPARSE。
4. `.so` 放入 `bitsandbytes/`，`pip wheel`/`bdist_wheel` 打包（pyproject 的
   `package-data` 已含 `libbitsandbytes*.*`）。

### 4.3 资源提示

- `kernels.cu` 单文件编译约数分钟（wmma + CUB 模板 + 大量显式实例化）；共享机错峰、
  `MAX_JOBS=16`。
- 编译期警告 `set minimum blocks' number is illegal in Hpcc`（`__launch_bounds__`
  第二参数被忽略）与 loop-not-unrolled 警告为噪声，可忽略。

## 5. 已知问题与规避

1. **`__nv_bfloat16` 未定义**：上游未显式 include `cuda_bf16.h`（NVIDIA 下经内置头
   可见）。→ 规避：`csrc/kernels.cu` 与 `csrc/ops.cuh` 已加显式
   `#include <cuda_bf16.h>`（SDK 适配头提供 `__nv_bfloat16` = `hpcc_bfloat16` 别名）。
2. **64-lane warp × CUB WARP_TRANSPOSE**：hccub 硬编码 warp=64
   （`CUB_LOG_WARP_THREADS=6`），WARP_TRANSPOSE 交换要求 `BLOCK_THREADS % 64 == 0`。
   上游 blocksize=64 的 blockwise 量化用 32 线程（4-bit 码字节打包需每线程 2 元素）
   → 违规。→ 规避：`kQuantizeBlockwise` 在 `BLOCK_SIZE==64` 时改用 warp 无关的
   `BLOCK_LOAD_DIRECT`/`BLOCK_STORE_DIRECT`（语义相同，仅访存模式不同；已对独立
   oracle 验证逐元素一致）。其余 kernel 线程数均 ≥64 且为 64 的倍数，无需改动。
3. **共享库 -fPIC**：device stub 重定位 `R_X86_64_32` 进共享库报错 → 全文件加
   `-fPIC`（htcc 原生识别）。
4. **跨 TU 内核启动**：`ops.cu` 启动 `kernels.cu` 定义的内核 → 上游
   `CUDA_SEPARABLE_COMPILATION=ON` 对应 `-rdc=true` + cu-bridge 链接期
   `--hpcc-link` 设备链接（自动），无需手工设备链接步骤。
5. **运行时 `HPCC_PATH` 必需**：Mars torch 的 `USE_HPCC = bool(os.getenv("HPCC_PATH"))`
   门控 `torch._inductor.config` 的 hpcc 配置注入；未设 `HPCC_PATH` 时
   `from torch._inductor.config import hpcc` 失败，任何触发 `torch._dynamo` 导入的
   路径（含 `torch.optim.Optimizer.add_param_group` → 全部 bnb 优化器）都会
   ImportError。→ 规避：运行环境始终 export `HPCC_PATH=/opt/hpcc`（标准运行时环境
   本就包含）。
6. **triton 可用性检查崩溃**：`bitsandbytes.triton.triton_utils.is_triton_available()`
   经 `torch.utils._triton.has_triton()` 触发上述 §5.5 导入链。→ 规避：已加异常
   守护（不可用时返回 False，triton 版 int8 matmul 模块退化为 no-op stub，原生路径
   不受影响）。
7. **厂商参考包对比口径**：厂商 wheel（SDK 3.3.0.10 代）在当前 SDK（3.10.2.6 代）上
   可加载运行，且与本作数值逐位一致（同种子同数据）；对比为契约级而非位级 oracle
   （SDK 代不同，原则上不保证位级）。

## 6. 验证状态

真卡实测（Mars GPU，torch 2.13.1 Mars 版，`verify_mars.py`，种子固定）：

| 项目 | 结果 | 数据 |
|---|---|---|
| INT8 GEMM `igemm`/`int8_linear_matmul`（hcBLASLt） | ✅ 逐位一致 | int32 vs torch 整数矩乘 maxdiff=0（M=128,K=256,N=96） |
| `int8_mm_dequant` vs fp32 参考 | ✅ | 相对误差 0.89%（K=256，int8 量化噪声） |
| blockwise dynamic 8-bit（fp32） | ✅ 逐元素一致 | 独立 torch oracle（dynamic 码表最近码）mism=0，全 blocksize 64–4096 |
| blockwise dynamic 8-bit（fp16/bf16） | ✅ 与厂商参考逐位一致 | 往返误差 ~0.7%（全 dtype 一致）；vs 严格最近码 oracle <0.2% 元素差 ≤1 码字步长（内核二分量化器平票语义，上游/厂商同款，见 §7.6） |
| NF4 4-bit | ✅ | 独立码表 oracle maxdiff ~9e-4（平票解析）；往返 ~10–14% |
| FP4 4-bit | ✅ | 往返 ~14%（软件量化预期） |
| 4-bit linear（naive 反量化路径） | ✅ | vs fp32 参考 ~11% |
| `estimate_quantiles`（norm map） | ✅ | vs torch.quantile：corr=0.99989，maxdev=0.25（值域 28.3，直方图 binning + outlier 尾部） |
| AdamW32bit vs torch AdamW | ✅ | 100 步损失 0.624681 vs 0.624609（相对差 1.2e-4） |
| AdamW8bit | ✅ 收敛 | 损失 1.97→0.63（8-bit 状态量化，轨迹与 fp32 参考有意不同） |
| `Linear8bitLt` e2e（threshold=0 / 3.0 含 outlier 注入） | ✅ | vs fp32 参考相对误差均 3.96% |
| `transform`/`extract_outliers`（col 别名契约） | ✅ | row↔col 往返精确；col32 别名=row→col；extract_outliers col 路径与 torch 列选取一致 |
| stderr HCR | ✅ 零 | 全程无 HCR/hc_runtime 错误输出 |
| 厂商参考包对比（契约级） | ✅ 数值一致 | T2–T7 全部指标与厂商 wheel 逐位相同（同种子同数据） |

### 6.1 测试覆盖明细（2026-12-24 功能测试闭环）

分支等价（**2027-01-01 按远端实况修正**）：2026-12-24 功能测试闭环时 `main` 与
`0.45.2` 同指 `1e0f328`（`git diff --stat` 为空，树等价，0.45.2 由 main 测试覆盖）；
**此后 main 已有增量提交**（INT8 GEMM 基线 `mars/PERF.md`、`gemv_4bit` 门控 fallback
修复、README 规范化+中文版），`0.45.2` 分支落后于 main——两分支现**不再树等价**
（`git diff --stat origin/main origin/0.45.2` 非空，含 functional.py 代码面差异
= gemv_4bit fallback 门控）。版本分支不自动回填、不动既有 tag/分支；后续 0.45.2 线
如需同步 main 增量另行立项。构建对应关系（2026-12-24 口径）：真机既有 wheel
（site-packages，`0.45.2+bitsandbytes0.45.2-hpcc3.10.2.6`）与当时 HEAD 源码树
逐文件一致，未重建；.so 与构建树 md5 一致。

测试套件（`mars/tests/`，一键 `bash mars/tests/run_all.sh`；GPU1 + flock 排队 +
`HPCC_PATH` 运行时）：

| 套件 | 结果 | 说明 |
|---|---|---|
| `verify_mars.py`（双轨探针） | ✅ 45/45 PASS | T1–T8（import/igemm/blockwise/4bit/quantiles/optim/Linear8bitLt/transform） |
| `mars/tests/test_ops.py`（算子） | ✅ 36 PASS + 1 KNOWN-FAIL / 37 | 新增 batched_igemm/double_quant/spmm_coo/rowwise 族/legacy quantize/matmul 包装等 |
| `mars/tests/test_api.py`（函数 API） | ✅ 18 PASS + 2 SKIP / 20 | SKIP=scipy 可选依赖（create_normal_map）、抽象基类/上游缺陷项 |
| `mars/tests/test_optim.py`（优化器） | ✅ 18 PASS + 2 KNOWN-FAIL / 20 | 32bit 族 vs torch 同名优化器、8bit 族收敛、PagedAdamW32bit e2e |
| 合计 | **117 PASS / 2 SKIP / 3 KNOWN-FAIL / 0 FAIL（122 项）** | KNOWN-FAIL 均为厂商参考实证的上游缺陷/本作缺陷（§7.9–§7.11） |

覆盖率清单：`mars/reports/ops-coverage.md`（算子 25/28=89.3%，含 gemv_4bit
转支持 ⬆️ 2026-12-26）、`mars/reports/api-coverage.md`（函数 API 84/121=69.4%，
含 gemv_4bit / matmul_4bit 1-D 转支持 ⬆️）；算子明细报告
`mars/ops/ops-test-report.md`。注：上表测试数值为 2026-12-24 批次口径；
test_ops 的 gemv_4bit KNOWN-FAIL（O9）所指缺陷已于 2026-12-26 经门控 fallback
修复（§7.9，test_gemv_4bit 192/192 实证），本收尾批次为纯文档、无真机环境，
未重跑套件刷新上表。

厂商参考对照（缺陷取证）：`gemv_4bit` 本作 rel≈0.90 vs 厂商 rel≈2.6e-4（本作缺陷）；
`AdEMAMix32bit` NaN 与 `LARS32bit/LARS` KeyError 'lars' 厂商同款（上游缺陷）。

## 7. 已知限制/边界

1. **tile-swizzle 布局别名化**：col32/col_turing/col_ampere 在本栈别名化为朴素列主序
   "col"（INT8 GEMM 契约 = hcBLASLt 朴素列主序）。`transform`/`nvidia_transform` 的
   col 族方向以 torch 算子实现（row→col = 转置）；原生 swizzle 内核（kTransformRowToFormat
   等）保留编译但不再被 `transform` 路由。与厂商参考的偏差：厂商 row→col32 为恒等存储
   别名（与其自身 row→col 转置语义不一致），本作取自洽别名语义（row↔col 互逆，产出可
   被 igemm 消费）；厂商 col32→row 分支调用其 .so 中不存在的符号（死分支），本作以
   NotImplementedError 如实报告。
2. **wmma 4-bit GEMM 内核休眠**：`gemm_4bit_inference`（wmma 8x32x16）保留编译（API 面
   完整、符号在），但 Python 层 4-bit matmul 主路径走上游 naive 反量化→fp matmul（上游
   0.45.2 本身即如此路由）；wmma 内核的 32-lane warp 假设与 htcore 执行模型未对齐，
   不启用。
3. **triton 版 int8 matmul 模块禁用**：`bitsandbytes.triton.*`（rowwise/mixed
   dequantize matmul 等）经 §5.6 守护返回不可用；hcTriton 上未验证（int8 tl.dot 等
   缺口族风险），原生 hcBLASLt 路径为主路径，功能无损失。
4. **布局转换仅 2D**：`transform` 的 3D/ld 布局在本栈未实现（NotImplementedError）；
   上游该组 API 已标记 deprecated（"use row-major layout only"）。
5. **无 INT4/FP8 量化面**：上游 0.45.2 不含 AWQ/GPTQ/W4A16 INT4 与 FP8 入口；Mars GPU
   的 INT4（AWQ/W4A16/GPTQ-INT4）与 FP8 硬件能力在本包无对应 API（非移植缺口，如实
   记录）。NF4/FP4 为软件存储格式（反量化后在 fp16/bf16/fp32 域计算），不依赖硬件
   FP4/FP8 张量核。
6. **fp16/bf16 blockwise 平票语义**：严格最近码 torch oracle 与内核二分量化器在 <0.2%
   元素上差 ≤1 码字步长（dQuantize 二分 + 中点比较的平票解析 vs argmin）；该模式与
   厂商参考包逐位一致（上游语义，非移植缺陷）；往返误差与 fp32 相同（~0.7%）。
7. **paged 优化器部分验证**：`PagedAdamW32bit` 已 e2e 验证收敛（managed memory
   `cget_managed_ptr` 路径可用）；其余 `Paged*` 变体（11 个）未逐项验证（同机制）。
8. **research 模块未专项验证**：`bitsandbytes.research.*`（FP8 研究路径
   LinearFP8Mixed/Global）API 面保留，未做端到端验证；本平台无 FP8 硬件张量核
   入口（硬件门控；主契约面 `nn.Linear8bitLt` 已验证）。
9. **`gemv_4bit`  fused 内核 htcc 误编译（已门控 fallback 修复，2026-12-26 取证闭环）**：
   4-bit GEMV 1-D 快速路径 fused 内核（`kgemm_4bit_inference_naive`）数值错误
   （rel≈0.72–0.74，fp16+bf16 同错、确定性、配对别名模式）；**kernels.cu 与上游
   0.45.2 逐字节一致** → 非源码适配缺陷 = **htcc（cu-bridge）工具链级误编译**
   （厂商工具链同源码正确 rel≈2.6e-4）。修复 = mars 门控 fallback（`_is_hpcc_runtime()`
   路由 dequantize_4bit + torch matmul，stride 规则遵上游契约布局：contiguous=(K,N)
   直乘 / 转置视图还原 (N,K) 后乘）；附带修复 1-D 输入输出形状别名 ((K,N)→(N,))。
   验证：直探针 rel 1.7e-4~1.9e-3；`test_gemv_4bit` 全配置 **192 passed / 0 failed**
   （修复前 192 failed）。影响面仅 1-D 快速路径：`Linear4bit` 2D 主路径
   （naive 反量化→fp）、`quantize_4bit`/`dequantize_4bit`、`Params4bit` 均不受影响。
   工具链误编译项已登记 SDK 迭代清单（sglang 激活核 libdevice 符号族同族问题）。
10. **上游缺陷（厂商参考同款，非移植问题）**：① `LARS32bit` 与 `LARS`（8-bit 基础）
    `KeyError: 'lars'`——`str2optimizer32bit`/`str2optimizer8bit_blockwise` 注册表缺
    `lars` 条目（上游 0.45.2 与厂商 wheel 同报错）；② `AdEMAMix32bit` 2 步内发散 NaN
    （厂商 wheel 同款）；③ `SwitchBackLinearBnb.forward` 引用 `bnb.matmul_mixed`，
    上游未导出该符号（AttributeError）。`LARS8bit`（static 注册表有 `lars`）可用但
    trust-ratio 裁剪下收敛慢（算法特性，厂商轨迹一致）。
11. **稀疏转换工具组未覆盖**：`coo2csr`/`coo2csc`/`coo_zeros`/`CSRSparseTensor`/
    `CSCSparseTensor`/`spmm_coo_very_sparse` 本轮未对拍（主稀疏契约 `spmm_coo` 已验证）。

## 8. 相关技能

- `mars-hpcc-offline-build`（离线真机构建方法论 / 厂商取证四件套 / 双轨验证）
- `mars-hpcc-github`（发布规范 / README 十节 / 禁串审计）
- `mars-hpcc-gpu-specs`（Mars GPU 规格 / INT8/INT4 能力 / warp 64 适配）
- `mars-hpcc-dev-libraries`（hcBLAS/hcBLASLt/hcSPARSE/hcCUB 参考）
- `mars-hpcc-dev-runtime`（hc_runtime API）
