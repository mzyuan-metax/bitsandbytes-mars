# 版本移植记录（PORT-HISTORY）— bitsandbytes-mars

> 上游 bitsandbytes 0.45.2 → Mars HTHPCC。上游源码直移 + 构建系统适配（非符号重写）。
> Mars 版本标识：`bitsandbytes0.45.2-hpcc3.10.2.6`（AGENTS.md §1 唯一载体）。

## 版本线记录

| 日期 | 项 | commit/tag | 内容 | 验证结论 |
|---|---|---|---|---|
| 2026-12-21 | v0.45.2 发布 | 1e0f328（孤儿单提交）/ tag v0.45.2 | 上游源码直移 + 构建系统适配（build_mars.sh：cu-bridge 编译 + wheel）；纯 ctypes 共享库形态 | Release v0.45.2（tag/Release 已发布） |
| 2026-12-24 | 功能测试闭环 | 9d4e774 + 903c9a9 | mars/tests/ 三套件（ops 37 / api 20 / optim 20）+ verify_mars.py 双轨探针 + run_all.sh 一键 runner + 四态清单 + mars/ 项目文件 | 117 PASS / 2 SKIP / 3 KNOWN-FAIL / 0 FAIL（122 项）；算子 24/28、API 82/121（当时口径） |
| 2026-12-26 | INT8 GEMM 性能基线 | d796aba | mars/PERF.md + mars/benchmarks/mars_perf.py | int8_mm 4096³ 0.450 ms = 305.6 TFLOPS(int8)（hcBLASLt IMMA） |
| 2026-12-26 | gemv_4bit 取证闭环 + fallback 修复 | a330feb | fused 内核 htcc 工具链级误编译定性（kernels.cu 与上游逐字节一致）；mars 门控 fallback（dequantize_4bit + torch matmul）+ 1-D 输出形状别名修复 | test_gemv_4bit 192/192（修复前 192 failed）；4bit 回归 243/243；清单转支持 ⬆️（reports/） |
| 2027-01-01 | README 规范化 | aabe3c5 | 根 README 十节规范化 + README_CN.md 中文版 | 文档批（audit 通过） |
| 2027-01-01 | 收尾文档批 | 本批 | AGENTS §6.1 分支等价表述按远端实况修正；reports 清单重估（gemv_4bit 转支持，按在案记录）；mars/ 缺项补建（README/QUICK_START/ENV/docs 四件套） | 纯文档，零真机；audit 全树通过 |

## 分支状态（2027-01-01 远端实况）

`main` = 最新迭代线（含 d796aba/a330feb/aabe3c5 增量）；`0.45.2` 版本分支停在
903c9a9（2026-12-24 功能测试闭环时点）。2026-12-24 时点两分支树等价（当时同指
1e0f328 基线）；**此后 main 增量未回填 0.45.2 分支，现不再树等价**。版本分支不自动
回填、tag 不动。

## 转支持记录（⬆️）

| 项名 | 初判 | 转支持 | 根因 | 方案 | 验证 |
|---|---|---|---|---|---|
| `gemv_4bit`（1-D 快速路径）/ `matmul_4bit` 1-D | 2026-12-24 不支持（rel≈0.90 数值错误） | 2026-12-26 | fused 内核 htcc 工具链级误编译（非源码缺陷） | mars 门控 fallback | test_gemv_4bit 192/192（AGENTS §7.9） |

## 反哺去向

- 2026-12-26 gemv_4bit 取证闭环 → 项目技能 `mars-hpcc-bitsandbytes`（工具链误编译
  定性方法：kernels.cu 逐字节比对 + 厂商工具链同源码对照；门控 fallback 模式）。
- 测试运行坑（源码树 shadow / flock 排队 / API 用法契约）→ 项目技能在案。
