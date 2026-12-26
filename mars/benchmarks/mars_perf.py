#!/usr/bin/env python3
"""bitsandbytes-mars perf baseline (INT8 GEMM via hcBLASLt IMMA path)."""
import statistics
import time

import torch
import bitsandbytes.functional as F

M = K = N = 4096
A = torch.randint(-128, 127, (M, K), device="cuda", dtype=torch.int8)
B = torch.randint(-128, 127, (K, N), device="cuda", dtype=torch.int8)

for _ in range(5):
    out = F.int8_linear_matmul(A, B)
torch.cuda.synchronize()
ts = []
for _ in range(20):
    t0 = time.perf_counter()
    F.int8_linear_matmul(A, B)
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000)
t = statistics.median(ts)
tflops = 2 * M * K * N / (t / 1000) / 1e12
print(f"int8_mm_ms_median={t:.3f} int8_TFLOPS={tflops:.1f} out_dtype={out.dtype}")
print("BNB_PERF_OK")
