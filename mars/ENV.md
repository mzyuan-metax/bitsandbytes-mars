# ENV — 真机环境快照（bitsandbytes-mars）

> 环境快照供复现参考；无 IP/凭据/运维信息。

| 项 | 值 |
|---|---|
| GPU | Mars GPU（htcore 架构；构建目标 `CUCC_TARGETS=htcore1000`） |
| SDK | Mars HTHPCC SDK 3.10.2.6（`/opt/hpcc`：htcc / cu-bridge / hcBLAS / hcBLASLt / hcSPARSE / hccub / hc_runtime） |
| 编译器包装 | `$HOME/fa-cudir`（bin/nvcc、bin/gnu → cucc → htcc） |
| Python | 3.12（cp312 wheel 实测） |
| torch | Mars 版 2.13.1（`torch-2.13.1+torch2.13.1.hpcc3.10.2.6` wheel；`torch.version.cuda="11.6"` CUDA 兼容口径 → .so 文件名 cuda116） |
| 运行时门槛 | `HPCC_PATH` 必须先于 import torch 设置（Mars torch `USE_HPCC` 门控，AGENTS.md §5.5） |
| 资源纪律 | 构建 `MAX_JOBS=16`；测试 GPU flock 排队（共享机） |

## 构建/验证对应关系（2026-12-24 功能测试闭环口径）

真机既有 wheel（site-packages，`0.45.2+bitsandbytes0.45.2-hpcc3.10.2.6`）与当时
HEAD 源码树逐文件一致（diff 仅 AGENTS.md 文档差异），未重建；.so 与构建树 md5 一致。
换 SDK / torch 世代须重跑 `verify_mars.py` + `mars/tests/run_all.sh` 全套并复核
`CUCC_TARGETS`。
