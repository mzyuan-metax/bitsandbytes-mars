# mars/ 目录说明 — bitsandbytes-mars

本目录为 bitsandbytes-mars 移植项目规范目录（总规范见本地技能 `mars-hpcc-github`，
技能不随仓推送、仅名字登记）。

## 文件索引

| 文件/目录 | 内容 |
|---|---|
| `README.md` | 本文件（目录说明 + 维护技能） |
| `QUICK_START.md` | 详细编译 / 验证 / 运行步骤（根 README 对应节只留代码块） |
| `ENV.md` | 真机环境快照（无 IP/凭据） |
| `PERF.md` | 性能台账（INT8 GEMM 基线 305.6 TFLOPS(int8) @4096³） |
| `PROMPT.md` | 完整移植提示词与约束 |
| `DEPS.md` | 依赖单一事实源（运行/构建依赖 + 安装脚本入口） |
| `README.orig.md` | 上游 README 备份（原样保留） |
| `docs/` | 逐项文档：PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK + 索引 |
| `reports/` | 四态覆盖率清单（ops-coverage / api-coverage） |
| `ops/` | 算子明细测试报告 |
| `benchmarks/` | 基准脚本与原始结果（`mars_perf.py`） |
| `tests/` | 功能测试套件（一键 `bash mars/tests/run_all.sh`） |
| `scripts/` | 依赖安装脚本（`install_deps.sh`，离线感知） |

## 项目类型取舍说明

- `models/`：不适用（本仓为量化库，非推理/训练框架，无模型明细面）。
- `samples/`：不适用（本轮无独立 demo 案例；使用示例见根 README「运行 Demo」节
  与 `Linear8bitLt`/`Linear4bit`/优化器 e2e 测试用例）。
- `plugins/`：不适用（无扩展插件实现面）。

## 维护技能

`mars-hpcc-github`（目录/发布规范）、`mars-hpcc-bitsandbytes`（项目专属）、
`mars-hpcc-offline-build`（离线真机构建）、`mars-hpcc-audit`（审计门禁）。
