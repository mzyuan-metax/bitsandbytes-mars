# KNOWN-ISSUES — bitsandbytes-mars

> 已知问题台账（现象 → 规避/处置 → 状态）。与 `mars/reports/` 四态清单、
> AGENTS.md §7 互相引用。

## 已解决（转支持）

| # | 项 | 现象 | 根因 | 处置 | 状态 |
|---|---|---|---|---|---|
| KI-1 | `gemv_4bit` 数值错误 | 1-D 快速路径 rel≈0.90（fp16+bf16 同错、确定性、配对别名模式） | fused 内核 `kgemm_4bit_inference_naive` = htcc 工具链级误编译（kernels.cu 与上游 0.45.2 逐字节一致；厂商工具链同源码正确 rel≈2.6e-4） | mars 门控 fallback（`_is_hpcc_runtime()` → dequantize_4bit + torch matmul，stride 规则遵上游契约）+ 1-D 输出形状别名修复（2026-12-26，a330feb） | **已解决（转支持 ⬆️）**：test_gemv_4bit 192/192；工具链误编译族已登记 SDK 迭代清单 |

## 上游缺陷（厂商参考同款，记录不修）

| # | 项 | 现象 | 定性 |
|---|---|---|---|
| KI-2 | `LARS32bit` / `LARS`（基础 8-bit） | `KeyError: 'lars'` | 注册表缺条目（上游 0.45.2 与厂商 wheel 同款报错）；`LARS8bit`（static 注册表有 lars）可用但 trust-ratio 裁剪下收敛慢（算法特性） |
| KI-3 | `AdEMAMix32bit` | 2 步内发散 NaN | 上游算法问题（厂商 wheel 同款）；`AdEMAMix8bit` 可用（慢收敛） |
| KI-4 | `SwitchBackLinearBnb` | AttributeError | forward 引用上游未导出的 `bnb.matmul_mixed`；主 int8 契约 `Linear8bitLt` 不受影响 |

## 有意裁剪 / 门控

| # | 项 | 说明 |
|---|---|---|
| KI-5 | tile-swizzle 原生布局内核 | 本栈 INT8 GEMM 契约为朴素列主序，`transform` 别名化为 torch 实现；原生 swizzle 内核保留编译不再路由 |
| KI-6 | `gemm_4bit_inference`（wmma 4-bit） | 设计性休眠：wmma 32-lane 假设与 htcore 64-lane 执行模型未对齐；上游 0.45.2 本身即走上游 naive 路线 |
| KI-7 | `bitsandbytes.triton.*` | 有意禁用（守护返回不可用 + no-op stub）；原生 hcBLASLt 主路径功能无损失 |
| KI-8 | `bitsandbytes.research.*`（FP8） | 硬件门控：本平台无 FP8 硬件张量核入口；NF4/FP4 为软件存储格式不受影响 |

## 未覆盖面（非缺陷）

- Paged 优化器仅 `PagedAdamW32bit` e2e 验证，其余 11 变体同机制未逐项对拍。
- 稀疏转换工具组（`coo2csr`/`coo2csc`/`coo_zeros`/`CSRSparseTensor`/`CSCSparseTensor`/
  `spmm_coo_very_sparse`）未对拍；主稀疏契约 `spmm_coo` 已验证。
- `create_normal_map` 需 scipy（可选依赖，ImportError 守护，测试按 SKIP）。
- `EmbeddingFP4`/`StableEmbedding`/`Embedding`/`OutlierAwareLinear` 等研究/抽象面未逐项覆盖。
