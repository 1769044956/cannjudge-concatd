# ConcatD Overnight Baseline Results (2026-11-13 05:05)

## 夜间 16 轮 flat32 基准

- 最高：**69.87 / 第31**
  - 时间：2026-11-13 04:11:18
  - submission: `6af61df46bd0f9be37707560`
  - public 68.9530 / hidden 69.9719
- 该成绩超过旧账号历史最高 **69.25**
- 当前 latest：**68.48 / 第44**
  - submission: `6af628f96bd0f9be37818d06`
  - public 71.2476 / hidden 68.1725
- 区间：64.52 ~ 69.87
- 中位数约 66.3；均值约 66.8
- 后 5 轮出现 bsk 版本提示，但 submission 和分数均已落盘

## 结论

- 夜间窗口确实出现过 69.87 的 flat32 样本，说明 69.25 不是代码上限；
- latest 模式无法保留 04:11 的 69.87，后续低样本覆盖成 68.48；
- 三个新方向均已验证失败，最终代码仍是 flat32。

## 相关文件

- `overnight_submissions.log`
- `judge_experiments.csv`
- `result_overnight_base_*.json`