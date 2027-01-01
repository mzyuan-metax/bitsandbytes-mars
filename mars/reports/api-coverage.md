# 函数 API 覆盖清单（api coverage）— bitsandbytes-mars

> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）总数 = **84/121 = 69.4%**
> （2027-01-01 清单重估：`gemv_4bit` / `matmul_4bit` 1-D 路径经门控 fallback
> 修复转支持 ⬆️，依据在案记录 AGENTS.md §7.9，本批为纯文档更新、无真机重跑）
> （功能模块分组：functional 44/54、nn 9/13、optim 25/39、顶层 6/6、
> triton 0/5、research 0/4；triton/research 为有意禁用/硬件门控，见不支持清单）
> 测试入口：`mars/tests/test_api.py` + `mars/tests/test_optim.py`
> （+ `verify_mars.py`）；运行条件见文件头与 `AGENTS.md` §6。
> 「支持（间接）」= 与已验证项共享同一实现机制（同代码路径/同 kernel），
> 未逐项独立对拍，原因逐条注明。

## 支持清单

### bitsandbytes.functional（44/54）

| 分组 | 支持项（验证方式） |
|---|---|
| 码表构造（5/6） | `create_dynamic_map` / `create_linear_map` / `create_fp8_map` / `create_quantile_map`（A1：256 码/单调/零点）、`estimate_quantiles`（O10 vs torch.quantile corr=0.99987） |
| blockwise 8-bit（2/2） | `quantize_blockwise` / `dequantize_blockwise`（O7+verify T3：oracle 对拍，全 dtype/blocksize） |
| 4-bit（9/9） | `get_4bit_type`、`quantize_4bit` / `dequantize_4bit`、`quantize_nf4/fp4` / `dequantize_nf4/fp4`、`QuantState`（O8+verify T4：码表 oracle + 往返）、`gemv_4bit`（**转支持 ⬆️ 2026-12-26**：mars 门控 fallback，test_gemv_4bit 192/192，AGENTS §7.9） |
| legacy 量化（4/4） | `quantize` / `dequantize`（全局 absmax，O13 上游契约）、`quantize_no_absmax` / `dequantize_no_absmax`（O13） |
| INT8（10/12） | `int8_vectorwise_quant` / `int8_vectorwise_dequant`（O5）、`double_quant` / `int8_double_quant`（O6）、`igemm` / `batched_igemm` / `igemmlt` / `int8_linear_matmul`（O1–O3 逐位一致）、`int8_mm_dequant`（O4） |
| 布局转换（3/3） | `transform` / `nvidia_transform`（col 别名契约，O14+verify T8）、`extract_outliers`（O14） |
| 稀疏（2/8） | `spmm_coo`（O11 vs torch 稠密）、`COOSparseTensor`（O6/O11 消费） |
| rowwise 族（3/3） | `vectorwise_quant` / `vectorwise_dequant` / `vectorwise_mm_dequant`（O12） |
| paged 内存（3/3） | `get_paged` / `fill` / `prefetch_tensor`（A8 managed memory 一致） |
| 优化器更新 kernel（3/5） | `optimizer_update_32bit` / `optimizer_update_8bit` / `optimizer_update_8bit_blockwise`（经 optim 套件 e2e：AdamW32bit vs torch 1.2e-4、8-bit 族收敛） |

### bitsandbytes.nn（9/13）

`Linear8bitLt`（A4 threshold=0/3.0 含 outlier 注入，vs fp32 ~4%）、`Int8Params`（A4b
设备/dtype 契约）、`Params4bit`（A5b 量化状态）、`Linear4bit` / `LinearNF4` /
`LinearFP4`（A5 vs fp32 10–15%，4-bit 噪声）、`Embedding8bit` / `Embedding4bit` /
`EmbeddingNF4`（A6 vs 原始查表）。

### bitsandbytes.optim（25/39）

- 32-bit 族（7/9）：`Adam32bit` / `AdamW32bit` / `Adagrad32bit` / `SGD32bit` /
  `RMSprop32bit`（U1 vs torch 同名优化器损失轨迹 <5e-2）、`LAMB32bit` / `Lion32bit`
  （U2 收敛判据）。
- 8-bit 基础族（8/9，支持-间接）：`Adam` / `AdamW` / `Adagrad` / `SGD` / `RMSprop` /
  `LAMB` / `Lion` / `AdEMAMix` —— 与对应 `*8bit` 变体共享同一 `Optimizer8bit`
  blockwise 更新机制（同代码路径/同 kernel），经 `*8bit` 变体间接覆盖。
- 8-bit 族（9/9）：`Adam8bit` / `AdamW8bit` / `Adagrad8bit` / `SGD8bit` /
  `RMSprop8bit` / `LAMB8bit` / `LARS8bit` / `Lion8bit` / `AdEMAMix8bit`
  （U4 收敛判据；AdEMAMix8bit 慢收敛为算法特性，厂商参考轨迹一致）。
- Paged（1/12）：`PagedAdamW32bit`（U6 managed memory e2e 收敛）。

### 顶层导出（6/6）

`matmul`（MatMul8bitLt，O15c）、`mm_cublas` / `bmm_cublas` / `matmul_cublas`
（O15a/b vs torch.mm/bmm ~1%）、`MatmulLtState`（e2e 消费）、`matmul_4bit`
（2D batch 路径 A5；1-D 输入路由 `gemv_4bit`，**转支持 ⬆️ 2026-12-26**，见下节）。

## 转支持记录（⬆️）

| 项名 | 初判日期/状态 | 转支持日期 | 根因 | 适配方案 | 验证结果 |
|---|---|---|---|---|---|
| `gemv_4bit`（functional 1-D 快速路径）与 `matmul_4bit`（顶层 1-D 输入） | 2026-12-24 判不支持（本作数值错误 rel≈0.90，KNOWN-FAIL test_ops O9） | 2026-12-26 | fused 内核 `kgemm_4bit_inference_naive` = htcc 工具链级误编译（kernels.cu 与上游逐字节一致；厂商工具链同源码正确 rel≈2.6e-4）——非源码适配缺陷 | mars 门控 fallback（`_is_hpcc_runtime()` → `dequantize_4bit` + torch matmul；stride 规则遵上游契约布局）；附带修复 1-D 输出形状别名 | test_gemv_4bit 全配置 192 passed / 0 failed（修复前 192 failed）；直探针 rel 1.7e-4~1.9e-3（AGENTS §7.9 在案记录；详见 mars/docs/KNOWN-ISSUES.md 与 PORT-HISTORY.md） |

## 不支持清单（37）

| API | 原因 |
|---|---|
| `LARS32bit` / `LARS`（基础 8-bit） | **上游缺陷**：`str2optimizer32bit` / `str2optimizer8bit_blockwise` 注册表无 `'lars'` 条目 → `KeyError: 'lars'`；上游 0.45.2 与厂商参考 wheel 同款报错（实证） |
| `AdEMAMix32bit` | **上游缺陷**：2 步内发散至 NaN；厂商参考 wheel 同款 NaN（实证，上游算法问题非移植缺陷） |
| `create_normal_map` | 环境缺 scipy（可选依赖，上游以 ImportError 守护）；本轮 SKIP |
| `mm_dequant` | 上游已废弃包装（deprecated）；契约由 `int8_mm_dequant` 覆盖 |
| `spmm_coo_very_sparse` | 本轮未覆盖（research 稀疏路径） |
| `coo2csr` / `coo2csc` / `coo_zeros` / `CSRSparseTensor` / `CSCSparseTensor` | 本轮未覆盖（稀疏转换工具组；主稀疏契约 `spmm_coo` 已验证） |
| `percentile_clipping` / `histogram_scatter_add_2d` | 本轮未逐项对拍（内部辅助 kernel，经 8-bit 优化器 e2e 间接执行） |
| `EmbeddingFP4` / `StableEmbedding` / `Embedding` | 本轮未覆盖（EmbeddingFP4 与已验证 EmbeddingNF4/LinearFP4 同基类；StableEmbedding/Embedding 为上游研究变体） |
| `OutlierAwareLinear` | 抽象基类（`forward_with_outliers`/`quantize_weight` 需子类实现 + OutlierTracer 初始化；非独立可测面） |
| `SwitchBackLinearBnb` | **上游缺陷**：forward 引用 `bnb.matmul_mixed`，上游 0.45.2 亦未导出该符号（实证 AttributeError）|
| `PagedAdam` / `PagedAdam8bit` / `PagedAdam32bit` / `PagedAdamW` / `PagedAdamW8bit` / `PagedLion` / `PagedLion8bit` / `PagedLion32bit` / `PagedAdEMAMix` / `PagedAdEMAMix8bit` / `PagedAdEMAMix32bit`（11 项） | 本轮未覆盖（Paged managed memory 机制已由 `PagedAdamW32bit` e2e 验证；各类为独立实现，未逐项对拍） |
| `bitsandbytes.triton.*`（5 模块：rowwise/mixed dequantize matmul、quantize rowwise/columnwise/global 等） | **有意禁用**：hcTriton 兼容性未验证（int8 tl.dot 等缺口族），经守护返回不可用并退化为 no-op stub；原生 hcBLASLt 路径为主路径，功能无损失（AGENTS §7.3） |
| `bitsandbytes.research.*`（`LinearFP8Mixed` / `LinearFP8Global` / `MatMulFP8Mixed` / `MatMulFP8Global`） | **硬件门控 + 本轮未覆盖**：FP8 研究路径，本平台无 FP8 硬件张量核入口；上游标记研究用途（AGENTS §7.5/§7.8） |

## 备注

- 内部/基础设施符号（`check_matmul`、`get_row_absmax`、`get_colrow_absmax`、
  `dequant_min_max`、`is_on_gpu`、`get_ptr`、`pre_call`/`post_call`、
  `get_tensor_stream`、`get_transform_func`/`get_transform_buffer`、`arange`、
  `elementwise_func`、`GlobalPageManager`、`CUBLAS_Context`、`Cusparse_Context`、
  `AnalysisAdam`、`PytorchLARS`、`MockArgs`、`Optimizer8bit`、`Optimizer2State`、
  `pipeline_test`、`get_special_format_str`）不计入用户面分母。
- 上游 `tests/` 套件（pytest）保留原位未改动；本清单为 Mars 栈真机实测口径。