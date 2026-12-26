# PERF — bitsandbytes-mars 性能台账（2026-12-26 优化轮 #15）

> 方法：`mars/benchmarks/mars_perf.py`（Int8 GEMM 4096³ via
> bitsandbytes.functional.int8_linear_matmul，hcBLASLt IMMA 路径，时延中位 n=20）。
> 真机：Mars GPU0 pin，fa-venv。

## 基线（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| int8_mm 4096³ 时延中位 | **0.450 ms** |
| INT8 算力 | **305.6 TFLOPS(int8)** |
| 输出 dtype | int32（契约口径） |

## 解读与优化结论

1. INT8 IMMA 路径 305.6 TFLOPS 级——量化 GEMM 面健康（对照 hcoplib rms_norm 带宽面
   与 hcBLASLt fp16 面：int8 路径未达 fp16 峰值属 IMMA 口径正常）。
2. 0.45 ms @ 4096³ = LLM decode/prefill 量化 GEMM 可用面；小形状面待后续轮补
   （n=1/n=7 向量形状扫描）。
3. 复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。
