# PORT-DIFF — 上游 bitsandbytes 0.45.2 → Mars HTHPCC 差异清单

> 移植形态：**上游源码直移 + 构建系统适配（非符号重写）**——不适用 convert CLI 的
> scan/apply/verify。Python API 面与上游 0.45.2 对齐；少量适配点带
> "Mars HTHPCC adaptation" 注释。

## 1. 构建系统（主要差异面）

| 项 | 上游 | Mars 适配 |
|---|---|---|
| 构建入口 | CMake + setup.py（NVIDIA 路径，原样保留） | 新增 `build_mars.sh`：cu-bridge（nvcc→cucc→htcc）编译原生库 + wheel 打包 |
| CUB | NVIDIA CUB | SDK hccub（`compat/cub` 符号链接 → `$HPCC_PATH/include/hccub`；保留 `namespace cub`，上游 include 不变） |
| cuBLAS/cuBLASLt | NVIDIA | SDK 适配头/链接翻译 → hcBLAS/hcBLASLt（INT8 GEMM 落 IMMA 路径） |
| cuSPARSE | NVIDIA | SDK 适配 → hcSPARSE |
| 链接 | `-lcudart -lcublas -lcublasLt -lcusparse` | cu-bridge 追加 `-fgpu-rdc --hpcc-link -lToolsExt_cu -lruntime_cu -lhcToolsExt`；上述 `-l` 经适配落到 hc 运行时与库 |
| .so 命名 | `libbitsandbytes_cuda116.so` | 同名保留（cuda116 来自 Mars torch `torch.version.cuda="11.6"` CUDA 兼容口径，cextension.py 据此加载） |

## 2. Python 面适配点（带 "Mars HTHPCC adaptation" 注释）

| 文件 | 适配 |
|---|---|
| `bitsandbytes/triton/triton_utils.py` | torch 构建探测守护（hpcc 栈构建差异） |
| `bitsandbytes/functional.py` | `gemv_4bit` mars 门控 fallback（`_is_hpcc_runtime()` → dequantize_4bit + torch matmul；htcc 工具链误编译规避，2026-12-26，见 KNOWN-ISSUES KI-1） |
| `bitsandbytes/autograd/_functions.py` | 适配注释点（运行时探测口径） |
| `csrc/kernels.cu` 等原生源码 | 适配注释点（与上游 0.45.2 数值语义一致；gemv_4bit 取证确认 kernels.cu 逐字节一致，缺陷在工具链侧非源码侧） |
| `setup.py` | Mars 构建路径适配 |

## 3. 门控/裁剪面（行为差异）

- `bitsandbytes.triton.*`：有意禁用（守护 + no-op stub；原生路径为主，功能无损失）。
- `bitsandbytes.research.*`（FP8）：硬件门控（本平台无 FP8 硬件张量核入口）。
- tile-swizzle 原生布局内核 / `gemm_4bit_inference`（wmma）：保留编译不路由（设计性，
  上游 0.45.2 主路径亦不依赖）。

## 4. 无差异面

- 上游 `tests/` pytest 套件原样保留未改动。
- 原生库为纯 ctypes 共享库，**不链接 torch**（与上游形态一致）。
- 量化 kernel 数值语义与上游一致（fp16/bf16 blockwise 平票带 <0.2% 与厂商参考包
  逐位一致，属上游/参考同款语义，非差异）。
