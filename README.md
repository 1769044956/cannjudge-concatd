# CANNJudge ConcatD — Ascend C 实现、版本与实验记录

本仓库整理 **CANNJudge「第十一届华为ICT大赛｜昇腾AI算子开发赛道（决赛）」ConcatD** 的完整工程框架、里程碑代码版本、实验记录和给接手 AI 的交接文档。

题目页：<https://cannjudge.cn/public/ictcompetition/concatd>  
提交页：<https://cannjudge.cn/public/ictcompetition/concatd/submit>

> 仓库当前为 public，便于交接和复现；如果竞赛代码不应公开，请在 GitHub 仓库 Settings 中改为 private。

## 目录

```text
.
├─ official-template/          # 官方下载的空工程完整框架（38 文件，含 TODO）
├─ versions/
│  ├─ copybuf-selected/        # 当前推荐的稳定版本（copybuf）
│  ├─ flat32-high/             # 历史单次最高 69.87 的 flat32 源码
│  ├─ cap16-tile64/            # 稳定基线 cap16 + 64K tile
│  └─ quotient/                # quotient 方向历史版本
├─ docs/
│  ├─ HANDOFF.md               # 给接手 AI 的完整交接文档（先读这个）
│  ├─ RESULTS.md               # 最终 copybuf 选型、哈希与结果
│  ├─ judge_experiments.csv    # 约 150 行历史提交/实验记录
│  ├─ FINAL_RESULT_*.md        # 各阶段最终结果
│  ├─ OVERNIGHT_RESULTS.md     # flat32 夜间 16 轮采样
│  └─ evidence/                # 关键 submission 的 JSON 证据
├─ .gitignore
└─ README.md
```

## 先读什么

1. [`docs/HANDOFF.md`](docs/HANDOFF.md)：目标、约束、架构、已尝试/未尝试方向、提交 SOP、风险。
2. [`docs/RESULTS.md`](docs/RESULTS.md)：为什么选 copybuf，而不是偶然 69.87 的 flat32。
3. [`docs/judge_experiments.csv`](docs/judge_experiments.csv)：完整实验轨迹。

## 推荐版本与历史成绩

| 目录 | 版本 | 说明 |
|---|---|---|
| `versions/copybuf-selected` | **copybuf** | **当前首选**；历史最佳 68.55；旧账号最后实测 64.52/66.24，Pass |
| `versions/flat32-high` | flat32 | 历史单次最高 69.87（rank31），但夜间中位数仅约 66.3，波动大 |
| `versions/cap16-tile64` | cap16+64K | 68.63 / rank36，稳定基线阶段 |
| `versions/quotient` | quotient | 67.03 / rank47，历史备选 |
| `official-template` | 官方空工程 | 完整 38 文件框架，含 TODO，不含实现 |

## 结论摘要

- ConcatD 的正确性已通过平台 50 点测试，多个版本 **Pass**。
- 历史最高单次：flat32 **69.87**（新账号 `6aec...`，提交 `6af61df46bd0f9be37707560`）。
- 旧账号历史最佳 flat32：**69.25**（提交 `6af54cc16bd0f9be37cb4d20`）。
- copybuf 历史最佳：**68.55**（提交 `6af6a5596bd0f9be37651dce`）。
- 同代码不同窗口波动 3~5 分；`latest` 会覆盖最高成绩。
- 当前最稳妥选择仍是 **copybuf**；不要只据一次 69.87 判断 flat32 更优。

## 环境

- Ascend 910B / CANN 9.1.0
- 竞赛平台远程编译、50 点判题
- 本地不保证有 NPU；历史工作主要依赖远程判题
- 构建说明见 `official-template/README.md`；每个版本目录都是完整工程

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4
DEVICE_ID=0 bash build.sh -j4 -e
```

## 提交注意

- 平台页面当前代码可能不是仓库里的源码，不要直接点提交。
- 平台使用 latest，失败实验会覆盖最高分；实验失败后恢复 `copybuf-selected`。
- 每日约 50 次额度、两次提交约 115 秒冷却。
- 更完整的操作流程、源码校验方式和风险见 [`docs/HANDOFF.md`](docs/HANDOFF.md)。

## 来源

这些文件来自本地 `D:\华为ICT大赛` 的 ConcatD 工作目录；`docs/HANDOFF.md` 是 2026-12-13 整理的交接文档，平台实测截至 2026-11-24。平台账号、排行榜、TBest 可能已变化，接手后先现场核对。
