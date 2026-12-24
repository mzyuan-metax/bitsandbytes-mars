# PROMPT — bitsandbytes-mars 完整提示词

> 本文件是 README「提示词」节的完整版（结构化文档）。内联精简版见 README。
> 目标：在 Mars HTHPCC 真机环境完成 bitsandbytes-mars 的环境检测、编译、
> 安装与功能验证。

## 1. 环境检测

```bash
# SDK 与工具链
ls /opt/hpcc/bin/htcc /opt/hpcc/tools/cu-bridge 2>/dev/null && echo SDK-OK
ht-smi | tail -14                      # GPU 空闲情况（共享机先查再跑）
# 运行时门槛：Mars torch 需要 HPCC_PATH（USE_HPCC 门控）
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
```

## 2. 获取源码

```bash
git clone https://github.com/mzyuan-metax/bitsandbytes-mars.git
cd bitsandbytes-mars
```

## 3. 编译（cu-bridge 构建链）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir        # nvcc/gnu -> cucc 包装器目录
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000         # 目标 GPU 架构
export MAX_JOBS=16

bash build_mars.sh
# 产物：bitsandbytes/libbitsandbytes_cuda116.so + dist/bitsandbytes-*-cp312-cp312-linux_x86_64.whl
```

完整环境变量说明与已知坑见仓库根 `AGENTS.md` §4/§5。

## 4. 安装

```bash
pip install dist/bitsandbytes-*.whl
```

离线（air-gapped）机器：依赖安装见 `mars/scripts/install_deps.sh`
（`pip install --no-index --find-links <wheelhouse>`）。

## 5. 运行 Demo

```python
import torch, bitsandbytes as bnb
linear = bnb.nn.Linear8bitLt(4096, 4096, bias=False).cuda()
linear.weight = bnb.nn.Int8Params(
    torch.randn(4096, 4096, dtype=torch.float16, device="cuda"),
    requires_grad=False).cuda()
out = linear(torch.randn(8, 4096, dtype=torch.float16, device="cuda"))
```

8-bit 优化器训练：

```python
import torch, bitsandbytes as bnb
model = torch.nn.Linear(1024, 1024).cuda()
opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-3)
```

## 6. 功能验证

```bash
# 双轨验证探针（vs torch 参考 + 独立量化 oracle）
python verify_mars.py
# 完整功能测试（算子/函数 API/优化器，一键）
bash mars/tests/run_all.sh
```

运行条件：Mars GPU；`HPCC_PATH` 必须 export（缺失时优化器路径 ImportError）；
共享机经 GPU 锁排队（`flock -w 7200 <lock> <cmd>`）。测试覆盖清单见
`mars/reports/`，逐项数据见 `AGENTS.md` §6。