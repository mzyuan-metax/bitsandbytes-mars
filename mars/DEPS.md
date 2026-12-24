# bitsandbytes-mars 依赖清单（单一事实源）

混合项目（CUDA C++ 原生库 + Python 包），依赖清单以本文件为准；上游依赖声明
（`pyproject.toml` / `setup.py` / `environment*.yml`）保留在原位。

## 运行依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.12（cp312 wheel 实测） | 解释器 |
| torch（Mars 版） | 2.13.1（`torch-2.13.1+torch2.13.1.hpcc3.10.2.6` wheel） | 原生库为纯 ctypes 共享库，**不链接 torch**；torch 仅为 API 面消费方与参考算子来源。运行需 `HPCC_PATH` 环境变量（Mars torch `USE_HPCC` 门控，见 AGENTS.md §5.5） |
| numpy | 任意可用版本 | 上游可选依赖 |

## 构建依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Mars HTHPCC SDK | ≥ 3.10.2.6 | `/opt/hpcc`：htcc 编译器、cu-bridge 工具链、hcBLAS/hcBLASLt/hcSPARSE/hccub、hc_runtime |
| cu-bridge 包装目录 | `$HOME/fa-cudir` | `nvcc`/`gnu` → `cucc` 包装器（构建期 `CUDA_HOME` 指向） |
| gcc/g++ | 系统版本 | 宿主侧 `.cpp` 编译 |
| cmake / ninja / setuptools / wheel / packaging | 任意可用版本 | `build_mars.sh` 打包路径 |

构建环境变量与完整步骤见仓库根 `AGENTS.md` §4；构建入口 `build_mars.sh`
（cu-bridge 编译 `csrc/` 原生库 + `pip wheel` 打包）。

## 安装脚本

离线（air-gapped）真机安装见 `mars/scripts/install_deps.sh`
（`pip install --no-index --find-links <wheelhouse>`）。