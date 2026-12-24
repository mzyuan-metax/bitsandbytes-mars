# 算子测试报告（明细）— bitsandbytes-mars

> 测试脚本：`mars/tests/test_ops.py`（一键：`bash mars/tests/run_all.sh`）；
> 双轨探针：`verify_mars.py`。运行条件（Mars GPU / `HPCC_PATH` / flock 排队）见
> 脚本文件头与 `AGENTS.md` §4/§6。总结清单见 `mars/reports/ops-coverage.md`。
> 真机实测（2026-12-24，种子固定，torch 2.13.1 Mars 版）。

## 1. INT8 GEMM（hcBLASLt IMMA 路径）

| 用例 | 矩阵规模 | 判据 | 结果 |
|---|---|---|---|
| `igemm` | 64×128×64 / 128×256×96 / 256×512×128 / 128×1024×256 | int32 vs torch 整数矩乘逐位一致 | ✅ maxdiff=0（全规模） |
| `batched_igemm` | batch=4，64×128×96 | 同上 | ✅ maxdiff=0 |
| `int8_linear_matmul` | 64×256×128 / 32×512×64 | 同上 | ✅ maxdiff=0 |
| `int8_mm_dequant` | 128×256×96 | vs fp32 参考 rel | ✅ rel=0.84%（量化噪声界 5%） |

## 2. INT8 量化 kernel

| 用例 | 判据 | 结果 |
|---|---|---|
| `int8_vectorwise_quant`（128×256 fp16） | dtype/shape + 行 absmax 统计 vs torch | ✅ rel<1e-2 |
| `int8_vectorwise_dequant` 往返 | 噪声界 <2% | ✅ e=0.39% |
| `double_quant`（threshold=0/3.0，128×256 含 outlier 列） | 统计形状 + 行反量化噪声 <5% | ✅ |
| `vectorwise_quant/dequant/mm_dequant`（rowwise 族，64×256） | 往返 <2% + 矩乘反量化 vs fp32 <5% | ✅ |

## 3. blockwise dynamic 8-bit（CUB 路径）

| 用例 | 判据 | 结果 |
|---|---|---|
| fp32，blocksize 256/1024 | 最近码 oracle 逐元素一致 | ✅ mism=0 |
| fp16/bf16，blocksize 256/1024 | 平票带 <0.5%、vs_ref <0.15 | ✅ mism≤0.2%（上游/厂商同款平票语义，AGENTS §7.6） |
| verify T3 全矩阵 | fp16/bf16/fp32 × blocksize 64–4096 | ✅ 21/21（verify_mars.py） |

## 4. 4-bit NF4/FP4（软件量化存储）

| 用例 | 判据 | 结果 |
|---|---|---|
| NF4 oracle（blocksize 64/128/256） | 码表最近码 maxdiff <1e-3 | ✅ maxdiff≈9.7e-4 |
| NF4/FP4 往返 | 相对误差 <25%（4-bit 预期噪声） | ✅ 11% / 16.3% |
| `quantize_nf4/fp4`、`dequantize_nf4/fp4` 包装 | shape/往返 | ✅ |
| `gemv_4bit`（1-D 快速路径，64×256） | vs 反量化→linear | ❌ **KNOWN-FAIL**：rel≈0.90；厂商参考 wheel 同调用 rel≈2.6e-4 → 本作原生内核缺陷（AGENTS §7.9）；2D 主路径不受影响 |
| `matmul_4bit` 2D 路径（经 `Linear4bit`/`LinearNF4`/`LinearFP4`） | vs fp32 参考 <15% | ✅ 14.6% / 9.8% / 14.6%（与厂商参考一致） |

## 5. 其他 kernel

| 用例 | 判据 | 结果 |
|---|---|---|
| `estimate_quantiles`（4096×512 含 outlier） | vs torch.quantile corr>0.999、maxdev<15% 值域 | ✅ corr=0.99987 |
| `spmm_coo`（128×256，nnz=512，hcSPARSE） | vs torch 稠密 mm rel<1e-2 | ✅ |
| `transform`/`extract_outliers`（col 别名契约，64×128） | row↔col 往返精确 + 列选取一致 | ✅ rel=0 |
| legacy `quantize/dequantize`（全局 absmax，1024） | 上游契约 mean diff <0.0135 | ✅ |
| `quantize_no_absmax/dequantize_no_absmax`（quantile 码表） | 上游契约 mean diff <0.0075 | ✅ |
| `mm_cublas`/`bmm_cublas`/`matmul`（64×256×128，fp16） | vs torch.mm/bmm rel<5% | ✅ ~1.1%（fp16 累加差） |
| `get_paged`/`fill`/`prefetch_tensor`（managed memory，1024×64） | 填充一致 | ✅ |
| embedding 查表（经 `Embedding8bit`，128×64） | vs 原始查表 rel<0.4% | ✅ |

## 6. 汇总

- test_ops.py：**36 PASS / 1 KNOWN-FAIL / 37**（KNOWN-FAIL=gemv_4bit，厂商实证本作缺陷）
- verify_mars.py：**45/45 PASS**
- 判据说明：INT8 GEMM 逐位 oracle（int8 部分和精确可表示）；量化 kernel 独立码表
  oracle；fp 路径 fp32 参考 + 量化噪声容差。厂商参考 wheel 仅作契约级对照
  （SDK 代不同，不保证位级；本轮缺陷取证全部经厂商对照定性）。