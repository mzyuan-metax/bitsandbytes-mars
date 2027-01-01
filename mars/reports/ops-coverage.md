# 算子覆盖清单（ops coverage）— bitsandbytes-mars

> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）总数 = **25/28 = 89.3%**
> （2027-01-01 清单重估：`gemv_4bit` 经门控 fallback 修复转支持 ⬆️，依据在案记录
> AGENTS.md §7.9，本批为纯文档更新、无真机重跑）
> 测试入口：`mars/tests/test_ops.py`（+ `verify_mars.py` 双轨探针）；
> 运行条件与复现步骤见文件头与 `AGENTS.md` §6。真机 Mars GPU，种子固定。
> 判定口径：INT8 GEMM 以 torch 整数矩乘为逐位 oracle（int8×int8 部分和精确）；
> 量化 kernel 以独立 torch 码表 oracle 对拍；fp 路径以 fp32 torch 参考为界
> （量化噪声容差）。厂商参考 wheel 仅作契约级对照（SDK 代不同）。

## 支持清单（25，含转支持 1）

| # | 算子/API | 后端 | 验证方式与结果 |
|---|---|---|---|
| 1 | `int8_vectorwise_quant`（行 absmax INT8 量化） | kernels.cu | O5：dtype/shape/行 absmax 统计一致；verify T2 |
| 2 | `int8_vectorwise_dequant` | kernels.cu | O5/O6：往返噪声界内（<0.4%） |
| 3 | `igemm`（int8→int32 GEMM） | hcBLASLt（IMMA） | O1：4 组矩阵规模（64×128×64 … 128×1024×256）与 torch 整数矩乘**逐位一致**（maxdiff=0） |
| 4 | `batched_igemm` | hcBLASLt（IMMA） | O2：batch=4 逐位一致 |
| 5 | `int8_linear_matmul`（`igemmlt` 线性布局） | hcBLASLt（IMMA） | O3：2 组规模逐位一致；verify T2c |
| 6 | `int8_mm_dequant` | kernels.cu | O4：vs fp32 参考 rel=0.84%（int8 量化噪声）；verify T2d |
| 7 | `double_quant` / `int8_double_quant`（LLM.int8() 统计） | kernels.cu | O6：统计形状/int8 范围/行反量化噪声界内 |
| 8 | `quantize_blockwise` / `dequantize_blockwise`（dynamic 8-bit，fp16/bf16/fp32，blocksize 64–4096） | kernels.cu（CUB） | O7+verify T3：fp32 与最近码 oracle 逐元素一致；fp16/bf16 平票带 <0.2%（上游/厂商同款语义，AGENTS §7.6） |
| 9 | `quantize_4bit` / `dequantize_4bit`（NF4/FP4）+ `quantize_nf4/fp4`、`dequantize_nf4/fp4` | kernels.cu | O8+verify T4：NF4 码表 oracle maxdiff ~1e-3；往返 11–16%（4-bit 预期噪声） |
| 10 | `estimate_quantiles`（norm map） | kernels.cu（直方图） | O10+verify T5：vs torch.quantile corr=0.99987 |
| 11 | `spmm_coo`（稀疏 matmul） | hcSPARSE | O11：vs torch 稠密参考 rel<1e-2 |
| 12 | `vectorwise_quant` / `vectorwise_dequant` / `vectorwise_mm_dequant`（rowwise 族） | kernels.cu + int8_linear_matmul | O12：量化/反量化往返 + 矩乘反量化 vs fp32 界内 |
| 13 | `quantize` / `dequantize`（legacy 全局 absmax） | kernels.cu | O13：上游契约 mean diff <0.0135 通过 |
| 14 | `quantize_no_absmax` / `dequantize_no_absmax`（码表直量化） | kernels.cu | O13：quantile 码表 mean diff <0.0075 通过 |
| 15 | `transform` / `nvidia_transform`（col 别名契约） | torch 算子实现（别名） | O14+verify T8：row↔col 往返精确；col32 别名=row→col（AGENTS §7.1） |
| 16 | `extract_outliers`（col 路径） | kernels.cu | O14：与 torch 列选取逐位一致 |
| 17 | `optimizer_update_32bit` / `optimizer_update_8bit_blockwise` | kernels.cu | 经 optim 套件 e2e 覆盖（AdamW32bit vs torch AdamW 相对差 1.2e-4；8-bit 族收敛） |
| 18 | `mm_cublas` / `bmm_cublas` / `matmul_cublas`（fp16 matmul 包装） | hcBLAS | O15：vs torch.mm/bmm rel ~1%（fp16 累加差） |
| 19 | `matmul`（MatMul8bitLt，threshold=0 int8 路径） | hcBLASLt（IMMA） | O15c：vs fp32 参考界内；verify T7 Linear8bitLt e2e |
| 20 | `matmul_4bit` 2D batch 路径（naive 反量化→fp） | torch 原语 | A5：Linear4bit/LinearNF4/LinearFP4 vs fp32 ~10–15%（4-bit 噪声；与厂商参考同值） |
| 21 | `get_paged` / `fill` / `prefetch_tensor`（managed memory） | hc_runtime managed | A8：分配/填充/预取一致 |
| 22 | `embedding` 查表（Embedding8bit 路径） | kernels.cu | A6：vs 原始查表 rel<0.4% |
| 23 | `percentile_clipping` / `histogram_scatter_add_2d`（内部辅助 kernel） | kernels.cu | 经优化器 e2e 间接覆盖（8-bit 优化器 norm 路径） |
| 24 | 码表构造 kernel 族（`create_dynamic_map`/`create_linear_map`/`create_fp8_map`/`create_quantile_map`） | kernels.cu | A1：256 码/单调性/零点契约 |
| 25 | `gemv_4bit`（4-bit GEMV，`matmul_4bit` 1-D 快速推理路径）**转支持（⬆️ 2026-12-26）** | mars 门控 fallback（`_is_hpcc_runtime()` → `dequantize_4bit` + torch matmul；stride 规则遵上游契约布局） | 取证闭环：fused 内核 `kgemm_4bit_inference_naive` = htcc 工具链级误编译（kernels.cu 与上游逐字节一致；厂商工具链同源码正确）；修复后 `test_gemv_4bit` 全配置 **192 passed / 0 failed**（修复前 192 failed）、直探针 rel 1.7e-4~1.9e-3（AGENTS §7.9 在案记录） |

## 转支持记录（⬆️）

| 项名 | 初判日期/状态 | 转支持日期 | 根因 | 适配方案 | 验证结果 |
|---|---|---|---|---|---|
| `gemv_4bit`（1-D 快速路径） | 2026-12-24 判不支持（本作数值错误 rel≈0.90，KNOWN-FAIL test_ops O9） | 2026-12-26 | fused 内核 htcc 工具链级误编译（非源码适配缺陷；厂商工具链同源码正确 rel≈2.6e-4） | mars 门控 fallback：dequantize_4bit + torch matmul（契约数值保留）；附带修复 1-D 输出形状别名 | test_gemv_4bit 192/192；直探针 rel 1.7e-4~1.9e-3（AGENTS §7.9；详见 mars/docs/KNOWN-ISSUES.md 与 PORT-HISTORY.md） |

## 不支持清单（3）

| # | 算子 | 原因 |
|---|---|---|
| 1 | tile-swizzle 原生布局内核（`kTransformRowToFormat` 等，COL32/COL4_4R2_8C） | 本栈 INT8 GEMM 契约为朴素列主序，`transform` 别名化为 torch 实现的 "col"（#15）；原生 swizzle 内核保留编译但不再被路由（有意裁剪，AGENTS §7.1） |
| 2 | `gemm_4bit_inference`（wmma 8x32x16 4-bit GEMM） | 设计性休眠：wmma 32-lane warp 假设与 htcore 64-lane 执行模型未对齐；Python 层 4-bit matmul 主路径走上游 naive 路线（上游 0.45.2 本身如此路由），API 面与符号保留（AGENTS §7.2） |
| 3 | `spmm_coo_very_sparse` | 本轮未覆盖（research 稀疏路径；主稀疏契约 `spmm_coo` 已验证 #11） |