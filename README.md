# bitsandbytes-mars

## 1. 概述

`bitsandbytes` 是一个轻量级 PyTorch 量化内核库，提供 8-bit 优化器、矩阵乘法（LLM.int8()）
与 8/4-bit 量化原语：`bitsandbytes.nn.Linear8bitLt` / `Linear4bit`、`bitsandbytes.optim`
的 8-bit 优化器族，以及 blockwise 量化（dynamic 8-bit map、NF4/FP4）。本仓库是其在
Mars HTHPCC 软件栈上的源码移植：CUDA 内核经 cu-bridge 工具链（nvcc→cucc→htcc）编译，
INT8 矩阵乘由 hcBLASLt 承载，Python API 面与上游对齐。

> 上游源：[bitsandbytes-team/bitsandbytes](https://github.com/bitsandbytes-team/bitsandbytes)（MIT License）。
> 版本线信息（含发布版本标识）见 tags 与 [AGENTS.md](AGENTS.md) §1。

**版本**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.45.2 | INT8/8-bit 优化器/NF4-FP4 全 API 面，cu-bridge 原生内核 |
| `0.45.2` | 0.45.2 | 版本分支（与 main 树等价） |

## 2. 特性

**支持**：
- INT8 矩阵乘（LLM.int8() 契约）：`int8_vectorwise_quant` / `int8_double_quant` /
  `igemm` / `int8_linear_matmul` / `int8_mm_dequant`，INT8 GEMM 经 hcBLASLt（IMMA 路径），
  int32 累加结果与 torch 整数矩乘逐位一致
- `nn.Linear8bitLt` / `nn.Int8Params` / `nn.Params4bit` / `nn.Linear4bit` 端到端
  （含 outlier 稀疏分解路径，threshold>0）
- 8-bit 优化器全家族：Adam/AdamW/Adagrad/AdEMAMix/LAMB/LARS/Lion/RMSProp/SGD 的
  8bit（blockwise 与 static）与 32bit 变体、Paged 变体
- blockwise 量化：`quantize_blockwise` / `dequantize_blockwise`（dynamic 256 码表，
  fp16/bf16/fp32，blocksize 64–4096）；NF4/FP4 4-bit：`quantize_4bit` /
  `dequantize_4bit` / `get_4bit_type`（软件反量化路径，计算在 fp 域进行）
- `estimate_quantiles`（norm map / 分数码表统计）
- 布局转换 API（`transform` / `nvidia_transform` / `extract_outliers`）：张量核专用
  tile 布局（col32/col_turing/col_ampere）在本栈别名化为朴素列主序 "col"，转换以
  torch 算子实现，产出可直接供 INT8 GEMM 消费
- 稀疏 matmul（`spmm_coo`，经 hcSPARSE）与 research 模块 API 面

**不支持 / 已知限制**（逐条原因见 `mars/reports/`）：
- `gemv_4bit`（4-bit GEMV 1-D 快速推理路径）：本作原生内核数值缺陷（厂商参考正确），
  `Linear4bit` 2D 主路径与 4-bit 量化/反量化不受影响
- tile-swizzle 原生布局内核（COL32/COL4_4R2_8C 等）：本栈 INT8 GEMM 契约为朴素列主序，
  相关 API 别名化为 "col"（细节与偏差说明见 AGENTS.md）
- wmma 4-bit GEMM 内核（`gemm_4bit_inference`）：保留编译（API 面完整），但 Python 层
  4-bit matmul 主路径走上游 naive 反量化→fp matmul 路线（与上游行为一致）
- triton 版 int8 matmul 模块（`bitsandbytes.triton.*`）：在 Mars 栈上标记为不可用
  （hcTriton 兼容性未验证；原生路径为主路径，功能不受影响）
- `LARS32bit` / `LARS`（8-bit 基础）：上游更新 kernel 注册表缺 `lars` 条目（上游缺陷，
  厂商参考同款报错）；`AdEMAMix32bit` 上游算法发散（厂商参考同款）；
  `SwitchBackLinearBnb` 上游未导出 `matmul_mixed`（上游缺陷）
- 布局转换仅支持 2D 张量（3D/ld 布局未实现；上游已标记该组 API 为 deprecated）
- 上游无 INT4（AWQ/GPTQ/W4A16）量化面、无 FP8 面——Mars GPU 的相应硬件
  能力在本包无对应入口（如实记录，非移植缺口）

## 3. 功能

核心功能：LLM.int8() INT8 推理（`Linear8bitLt`/`Int8Params` + outlier 稀疏分解）、
QLoRA 风格 4-bit 权重量化推理（`Linear4bit`/`Params4bit`/NF4/FP4）、blockwise
dynamic 8-bit 量化原语、8-bit/32-bit 优化器训练（`bnb.optim.*`）、稀疏 matmul
（`spmm_coo`）。

**测试覆盖情况**（真机 Mars GPU 实测；清单与逐项数据见 `mars/reports/` 与
[AGENTS.md](AGENTS.md) §6，测试代码 `mars/tests/` 一键复现）：

| 类别 | 覆盖率 | 说明 |
|---|---|---|
| 算子 | 24/28 = 85.7% | INT8 GEMM 对拍矩阵规模至 128×1024×256（int32 逐位一致）；blockwise 量化至 blocksize 4096 / fp32-fp16-bf16 全 dtype；4-bit GEMV 为已知实现缺陷（厂商参考正确），swizzle/wmma 内核为有意裁剪 |
| 函数 API | 82/121 = 67.8% | functional 43/54、nn 9/13、optim 25/39、顶层 5/6；triton 模块有意禁用、research FP8 路径硬件门控（均计入分母并注明原因） |

本包为纯 Python 库（无 CLI/服务/Web 界面）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机上完成 bitsandbytes-mars 的编译、安装与功能验证：
1. 环境：export HPCC_PATH=/opt/hpcc 与 SDK 库路径；ht-smi 确认目标 GPU 空闲
2. 编译：export CUDA_HOME=$HOME/fa-cudir 与 CUCC_TARGETS（目标架构见 AGENTS.md §4）后 bash build_mars.sh
3. 安装：pip install dist/bitsandbytes-*.whl
4. 验证：python verify_mars.py && bash mars/tests/run_all.sh（全绿即通过）
```

## 5. 编译

前置条件：Mars HTHPCC SDK（含 cu-bridge 工具链）+ PyTorch（Mars 版）+ 构建依赖
（见第 8 节 Requirements）；完整环境变量与包装目录说明见 [AGENTS.md](AGENTS.md) §4。

```bash
bash build_mars.sh          # cu-bridge 编译原生库 + 打 wheel（产物在 dist/ 与 bitsandbytes/）
```

## 6. 验证

```bash
python verify_mars.py       # 双轨验证探针（vs torch 参考 + 量化 oracle）
bash mars/tests/run_all.sh  # 完整功能测试（算子/函数 API/优化器，一键）
```

测试条件：Mars GPU；运行时需 `HPCC_PATH` 与 SDK 库路径（见 AGENTS.md §4/§5）；
逐项测试数据与判据见 [AGENTS.md](AGENTS.md) §6。

## 7. 运行（Demo）

```bash
pip install dist/bitsandbytes-*.whl
```

- Demo 案例：

```python
import torch, bitsandbytes as bnb
linear = bnb.nn.Linear8bitLt(4096, 4096, bias=False).cuda()
linear.weight = bnb.nn.Int8Params(torch.randn(4096, 4096, dtype=torch.float16, device="cuda"),
                                  requires_grad=False).cuda()
out = linear(torch.randn(8, 4096, dtype=torch.float16, device="cuda"))
```

- 模型：LLM.int8() 推理（`Linear8bitLt`/`Int8Params`）、QLoRA 风格 4-bit 权重量化
  （`Linear4bit`/`Params4bit`）、8-bit 优化器训练（`bnb.optim.AdamW8bit` 等）
- 算子性能：本包以功能正确性为先；INT8 GEMM 走 hcBLASLt，4-bit matmul 走反量化→fp
  matmul（与上游 naive 路径一致）

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2（cu-bridge 工具链 + hcBLAS/hcBLASLt/hcSPARSE/hccub）
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.12 | cp312 wheel |
| torch（Mars 版） | 2.13.1 | 原生库为纯 ctypes 共享库，不链接 torch |

依赖精确版本锁定见 [mars/DEPS.md](mars/DEPS.md)；离线安装脚本
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT License）；若对您的研究有帮助，请引用原始工作
（LLM.int8(): 见上游 README 的 bibtex）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.