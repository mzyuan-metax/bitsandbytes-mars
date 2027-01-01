# bitsandbytes-mars

[中文版](README_CN.md)

## 1. Overview

`bitsandbytes` is a lightweight PyTorch quantization kernel library: 8-bit optimizers, matrix multiplication (LLM.int8()), and 8/4-bit quantization primitives — `nn.Linear8bitLt` / `Linear4bit`, the 8-bit optimizer family under `bitsandbytes.optim`, and blockwise quantization (dynamic 8-bit maps, NF4/FP4).

This repository is its source port to the Mars HTHPCC stack: CUDA kernels are compiled through the cu-bridge toolchain (nvcc→cucc→htcc), INT8 GEMM is served by hcBLASLt, and the Python API surface stays aligned with upstream.

> Upstream source: [bitsandbytes-team/bitsandbytes](https://github.com/bitsandbytes-team/bitsandbytes) (MIT License).

### Version

| Branch | Upstream version | Status | Highlights |
|---|---|---|---|
| `main` | 0.45.2 | Active — latest port line | Full INT8 / 8-bit optimizer / NF4-FP4 API surface; native kernels via cu-bridge |
| `0.45.2` | 0.45.2 | Version branch | Same upstream baseline |

> Version line and release identifiers (incl. SDK version): see tags and [AGENTS.md](AGENTS.md); this section records upstream versions only.

## 2. Features

**Supported**:

1. INT8 matrix multiplication (LLM.int8() contract): `int8_vectorwise_quant` / `int8_double_quant` / `igemm` / `int8_linear_matmul` / `int8_mm_dequant`; INT8 GEMM runs on hcBLASLt (IMMA path), and the int32 accumulation result is bitwise identical to torch integer matmul.
2. End-to-end `nn.Linear8bitLt` / `nn.Int8Params` / `nn.Params4bit` / `nn.Linear4bit` (including the outlier sparse-decomposition path, threshold>0).
3. 8-bit optimizer family: Adam/AdamW/Adagrad/AdEMAMix/LAMB/LARS/Lion/RMSProp/SGD in 8-bit (blockwise and static) and 32-bit variants, plus Paged variants (per-entry caveats in the known-limitations list below).
4. Blockwise quantization: `quantize_blockwise` / `dequantize_blockwise` (dynamic 256-entry codebook, fp16/bf16/fp32, blocksize 64–4096); NF4/FP4 4-bit: `quantize_4bit` / `dequantize_4bit` / `get_4bit_type` (software dequantization path; computation happens in the fp domain).
5. `estimate_quantiles` (norm map / quantile codebook statistics).
6. Layout transform API (`transform` / `nvidia_transform` / `extract_outliers`): tensor-core tile layouts (col32/col_turing/col_ampere) are aliased to plain column-major "col" on this stack; transforms are implemented with torch ops, and the output is directly consumable by INT8 GEMM.
7. Sparse matmul (`spmm_coo` via hcSPARSE) and the research-module API surface.

**Not supported / known limitations** (per-item reasons in `mars/reports/`):

1. `gemv_4bit` (1-D fast path of 4-bit GEMV): the fused kernel is numerically wrong under this stack's compiler (source identical to upstream; toolchain-level issue); on the Mars runtime it is gated to a dequantize + fp-matmul fallback and verified (AGENTS.md §7). The `Linear4bit` 2-D main path and 4-bit quantization/dequantization are unaffected.
2. Native tile-swizzle layout kernels (COL32/COL4_4R2_8C etc.): this stack's INT8 GEMM contract is plain column-major, so the related APIs are aliased to "col" (details and deviations in AGENTS.md).
3. wmma 4-bit GEMM kernel (`gemm_4bit_inference`): kept compiled (API surface complete), but the Python-level 4-bit matmul main path routes through the upstream naive dequantize → fp matmul (same as upstream behavior).
4. Triton-based int8 matmul modules (`bitsandbytes.triton.*`): marked unavailable on this stack (hcTriton compatibility unverified; the native path is the main path, no functional loss).
5. `LARS32bit` / `LARS` (8-bit base): upstream optimizer-registry entries missing (`KeyError: 'lars'`; upstream defect, a vendor reference build fails identically); `AdEMAMix32bit`: upstream algorithm diverges (vendor reference identical); `SwitchBackLinearBnb`: upstream does not export `matmul_mixed` (upstream defect).
6. Layout transforms support 2-D tensors only (3-D/ld layouts unimplemented; upstream marks this API group deprecated).
7. No INT4 (AWQ/GPTQ/W4A16) or FP8 quantization surface upstream — the corresponding Mars GPU hardware capabilities have no entry point in this package (recorded as-is; not a porting gap).

## 3. Capabilities

1. LLM.int8() INT8 inference (`Linear8bitLt`/`Int8Params` + outlier sparse decomposition).
2. QLoRA-style 4-bit weight-quantized inference (`Linear4bit`/`Params4bit`, NF4/FP4).
3. Blockwise dynamic 8-bit quantization primitives.
4. 8-bit / 32-bit optimizer training (`bnb.optim.*`).
5. Sparse matmul (`spmm_coo`).

**Test coverage** (measured on real Mars GPU; lists in `mars/reports/`, per-item data and method in [AGENTS.md](AGENTS.md) §6, test code reproducible with one command from `mars/tests/`):

| Category | Coverage | List |
|---|---|---|
| Ops | 25/28 = 89.3% (incl. `gemv_4bit` converted to supported via gated fallback) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 84/121 = 69.4% (incl. `gemv_4bit` / `matmul_4bit` 1-D converted to supported) | [api-coverage.md](mars/reports/api-coverage.md) |

1. Functional test loop: `mars/tests/run_all.sh` runs the full loop in one command — ops 37 + function API 20 + optimizers 20 + dual-track probe 45 = 122 items (117 pass / 2 skip / 3 known-fail / 0 fail; tally as recorded in AGENTS.md §6.1).
2. Known-fail items are documented defects verified against a vendor reference package; the `gemv_4bit` item is fixed via a Mars-gated fallback (AGENTS.md §7).

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints in [mars/PROMPT.md](mars/PROMPT.md)):

```text
Set up, build, install, and functionally verify bitsandbytes-mars on a Mars HTHPCC machine; execute in order, report each step, stop on failure:
1. Environment: check the Mars GPU driver and HTHPCC SDK (ht-smi; /opt/hpcc); export HPCC_PATH=/opt/hpcc for runtime;
2. Source: git clone https://github.com/mzyuan-metax/bitsandbytes-mars.git && cd bitsandbytes-mars;
3. Build: point CUDA_HOME at the cu-bridge wrapper dir and set CUCC_TARGETS to the target arch (see AGENTS.md §4), then run bash build_mars.sh;
4. Install: pip install dist/bitsandbytes-*.whl;
5. Run demo and verify: python verify_mars.py && bash mars/tests/run_all.sh (all green = pass).
```

## 5. Build

Prerequisites: Mars HTHPCC SDK (with cu-bridge toolchain), Mars PyTorch, and build dependencies (see §8 Requirements); full build/verify/run steps in [mars/QUICK_START.md](mars/QUICK_START.md), environment setup in [AGENTS.md](AGENTS.md) §4, [mars/ENV.md](mars/ENV.md) and [mars/PROMPT.md](mars/PROMPT.md).

```bash
bash build_mars.sh    # cu-bridge native build + wheel (artifacts in dist/ and bitsandbytes/)
```

## 6. Verification

```bash
python verify_mars.py       # dual-track probe (vs torch reference + quantization oracle)
bash mars/tests/run_all.sh  # full functional tests (ops / function API / optimizers, one command)
```

> Runtime requires `HPCC_PATH`; test conditions and per-item data in [AGENTS.md](AGENTS.md) §4–§6.

## 7. Run (Demo)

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

> More demos (4-bit linear, 8-bit optimizer training): [mars/PROMPT.md](mars/PROMPT.md) §5.

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software**: HTHPCC SDK ≥ 3.10.2.6 (minimum constraint; cu-bridge toolchain + hcBLAS/hcBLASLt/hcSPARSE/hccub); Mars GPU driver.
3. **Key dependencies** (exact versions in the dependency file; offline install via `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch (Mars build) | 2.13.1 | The native library is a pure ctypes shared library; it does not link torch |

> Dependency file (single source of truth): [mars/DEPS.md](mars/DEPS.md); install script: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release Status

Each version is released as a tag with a prebuilt wheel attached; see the [Releases](../../releases) page. License and citation: see [LICENSE](LICENSE) (MIT License); if this work helps your research, please cite the original LLM.int8() paper.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.