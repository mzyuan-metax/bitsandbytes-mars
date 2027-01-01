# bitsandbytes-mars

[English](README.md)

## 1. 概述

`bitsandbytes` 是一个轻量级 PyTorch 量化内核库：8-bit 优化器、矩阵乘法（LLM.int8()）与 8/4-bit 量化原语——`nn.Linear8bitLt` / `Linear4bit`、`bitsandbytes.optim` 的 8-bit 优化器族，以及 blockwise 量化（dynamic 8-bit map、NF4/FP4）。

本仓库是其在 Mars HTHPCC 软件栈上的源码移植：CUDA 内核经 cu-bridge 工具链（nvcc→cucc→htcc）编译，INT8 矩阵乘由 hcBLASLt 承载，Python API 面与上游对齐。

> 上游源：[bitsandbytes-team/bitsandbytes](https://github.com/bitsandbytes-team/bitsandbytes)（MIT License）。

### 版本

| 分支 | 上游版本 | 状态 | 特性要点 |
|---|---|---|---|
| `main` | 0.45.2 | 活跃——最新移植线 | INT8 / 8-bit 优化器 / NF4-FP4 全 API 面；cu-bridge 原生内核 |
| `0.45.2` | 0.45.2 | 版本分支 | 同一上游基线 |

> 版本线与发布标识（含 SDK 版本）见 tags 与 [AGENTS.md](AGENTS.md)；本节只记上游版本。

## 2. 特性

**支持**：

1. INT8 矩阵乘（LLM.int8() 契约）：`int8_vectorwise_quant` / `int8_double_quant` / `igemm` / `int8_linear_matmul` / `int8_mm_dequant`；INT8 GEMM 经 hcBLASLt（IMMA 路径），int32 累加结果与 torch 整数矩乘逐位一致。
2. `nn.Linear8bitLt` / `nn.Int8Params` / `nn.Params4bit` / `nn.Linear4bit` 端到端（含 outlier 稀疏分解路径，threshold>0）。
3. 8-bit 优化器族：Adam/AdamW/Adagrad/AdEMAMix/LAMB/LARS/Lion/RMSProp/SGD 的 8bit（blockwise 与 static）与 32bit 变体、Paged 变体（逐条注意项见下方已知限制清单）。
4. blockwise 量化：`quantize_blockwise` / `dequantize_blockwise`（dynamic 256 码表，fp16/bf16/fp32，blocksize 64–4096）；NF4/FP4 4-bit：`quantize_4bit` / `dequantize_4bit` / `get_4bit_type`（软件反量化路径，计算在 fp 域进行）。
5. `estimate_quantiles`（norm map / 分数码表统计）。
6. 布局转换 API（`transform` / `nvidia_transform` / `extract_outliers`）：张量核专用 tile 布局（col32/col_turing/col_ampere）在本栈别名化为朴素列主序 "col"；转换以 torch 算子实现，产出可直接供 INT8 GEMM 消费。
7. 稀疏 matmul（`spmm_coo`，经 hcSPARSE）与 research 模块 API 面。

**不支持 / 已知限制**（逐条原因见 `mars/reports/`）：

1. `gemv_4bit`（4-bit GEMV 1-D 快速路径）：fused 内核在本栈编译器下数值错误（源码与上游一致，工具链级问题）；Mars 运行时已门控为 dequantize + fp matmul fallback 并验证（AGENTS.md §7）。`Linear4bit` 2D 主路径与 4-bit 量化/反量化不受影响。
2. tile-swizzle 原生布局内核（COL32/COL4_4R2_8C 等）：本栈 INT8 GEMM 契约为朴素列主序，相关 API 别名化为 "col"（细节与偏差说明见 AGENTS.md）。
3. wmma 4-bit GEMM 内核（`gemm_4bit_inference`）：保留编译（API 面完整），但 Python 层 4-bit matmul 主路径走上游 naive 反量化→fp matmul 路线（与上游行为一致）。
4. triton 版 int8 matmul 模块（`bitsandbytes.triton.*`）：在本栈标记为不可用（hcTriton 兼容性未验证；原生路径为主路径，功能无损失）。
5. `LARS32bit` / `LARS`（8-bit 基础）：上游优化器注册表缺条目（`KeyError: 'lars'`；上游缺陷，厂商参考构建同款报错）；`AdEMAMix32bit`：上游算法发散（厂商参考同款）；`SwitchBackLinearBnb`：上游未导出 `matmul_mixed`（上游缺陷）。
6. 布局转换仅支持 2D 张量（3D/ld 布局未实现；上游已标记该组 API 为 deprecated）。
7. 上游无 INT4（AWQ/GPTQ/W4A16）量化面、无 FP8 面——Mars GPU 的相应硬件能力在本包无对应入口（如实记录，非移植缺口）。

## 3. 功能

1. LLM.int8() INT8 推理（`Linear8bitLt`/`Int8Params` + outlier 稀疏分解）。
2. QLoRA 风格 4-bit 权重量化推理（`Linear4bit`/`Params4bit`，NF4/FP4）。
3. blockwise dynamic 8-bit 量化原语。
4. 8-bit / 32-bit 优化器训练（`bnb.optim.*`）。
5. 稀疏 matmul（`spmm_coo`）。

**测试覆盖**（真机 Mars GPU 实测；清单见 `mars/reports/`，逐项数据与方法见 [AGENTS.md](AGENTS.md) §6，测试代码 `mars/tests/` 一键复现）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 25/28 = 89.3%（含 `gemv_4bit` 门控 fallback 转支持） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 84/121 = 69.4%（含 `gemv_4bit` / `matmul_4bit` 1-D 转支持） | [api-coverage.md](mars/reports/api-coverage.md) |

1. 功能测试闭环：`mars/tests/run_all.sh` 一键执行——算子 37 + 函数 API 20 + 优化器 20 + 双轨探针 45 = 122 项（117 通过 / 2 跳过 / 3 已知失败 / 0 失败；计数口径见 AGENTS.md §6.1）。
2. 已知失败项均为对照厂商参考包取证后的已记录缺陷；`gemv_4bit` 项已经 Mars 门控 fallback 修复（AGENTS.md §7）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机上完成 bitsandbytes-mars 的环境检测、编译、安装与功能验证，按序执行、每步报告结果、失败即止：
1. 环境检测：检查 Mars GPU 驱动与 HTHPCC SDK（ht-smi；/opt/hpcc）；运行时 export HPCC_PATH=/opt/hpcc；
2. 下载源码：git clone https://github.com/mzyuan-metax/bitsandbytes-mars.git && cd bitsandbytes-mars；
3. 编译：export CUDA_HOME（cu-bridge 包装目录）与 CUCC_TARGETS（目标架构，见 AGENTS.md §4）后执行 bash build_mars.sh；
4. 安装：pip install dist/bitsandbytes-*.whl；
5. 运行 Demo 并验证：python verify_mars.py && bash mars/tests/run_all.sh（全绿即通过）。
```

## 5. 编译

前置条件：Mars HTHPCC SDK（含 cu-bridge 工具链）、Mars 版 PyTorch 与构建依赖（见第 8 节 Requirements）；详细编译/验证/运行步骤见 [mars/QUICK_START.md](mars/QUICK_START.md)，环境配置见 [AGENTS.md](AGENTS.md) §4、[mars/ENV.md](mars/ENV.md) 与 [mars/PROMPT.md](mars/PROMPT.md)。

```bash
bash build_mars.sh    # cu-bridge 编译原生库 + 打 wheel（产物在 dist/ 与 bitsandbytes/）
```

## 6. 验证

```bash
python verify_mars.py       # 双轨验证探针（vs torch 参考 + 量化 oracle）
bash mars/tests/run_all.sh  # 完整功能测试（算子/函数 API/优化器，一键）
```

> 运行需 `HPCC_PATH`；测试条件与逐项数据见 [AGENTS.md](AGENTS.md) §4–§6。

## 7. 运行（Demo）

```bash
pip install dist/bitsandbytes-*.whl
```

```python
import torch, bitsandbytes as bnb
linear = bnb.nn.Linear8bitLt(4096, 4096, bias=False).cuda()
linear.weight = bnb.nn.Int8Params(torch.randn(4096, 4096, dtype=torch.float16, device="cuda"),
                                  requires_grad=False).cuda()
out = linear(torch.randn(8, 4096, dtype=torch.float16, device="cuda"))
```

> 更多 Demo（4-bit linear、8-bit 优化器训练）：[mars/PROMPT.md](mars/PROMPT.md) §5。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；cu-bridge 工具链 + hcBLAS/hcBLASLt/hcSPARSE/hccub）；Mars GPU 驱动。
3. **关键依赖**（完整精确版本见依赖文件，离线安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（Mars 版） | 2.13.1 | 原生库为纯 ctypes 共享库，不链接 torch |

> 依赖文件（单一事实源）：[mars/DEPS.md](mars/DEPS.md)；安装脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。许可与引用：见 [LICENSE](LICENSE)（MIT License）；若对您的研究有帮助，请引用原始 LLM.int8() 论文。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.