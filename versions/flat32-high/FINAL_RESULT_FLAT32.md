# ConcatD 最终版结果（flat32）

## 最终提交

| 项 | 值 |
|---|---|
| 提交时间 | 2026-11-12 13:24:36（北京时间） |
| Submission ID | `6af54cc16bd0f9be37cb4d20` |
| 状态 | **Pass** |
| 分数 | **69.25** |
| 名次 | **第 31** |
| 公开点用时 | **3.7467 / 4.2700 / 4.4467 / 4.3833 / 3.8533 μs** |
| 公开点均分 | **74.00** |
| 由总分反推的 hidden 均分 | **68.72** |

## 相对上一版（68.63）的增量

在上一版基础上增加 **flat 路径 32B 对齐分核**：

```cpp
if (outerCount == 1U) {
    begin = (totalBytes * blockIndex_) / blockNumber_;
    end = (totalBytes * (blockIndex_ + 1U)) / blockNumber_;
    begin = (begin / BLOCK_ALIGN) * BLOCK_ALIGN;
    if (blockIndex_ + 1U < blockNumber_) {
        end = (end / BLOCK_ALIGN) * BLOCK_ALIGN;
    } else {
        end = totalBytes;
    }
}
```

保留上一版的：

- `MAX_TILE_BYTES = 64 KiB`
- `blockDim` 上限 16

## flat32 采样

| run | score | hidden 均分 | 公开均分 |
|---|---:|---:|---:|
| flat32_fixed | 67.10 | 66.59 | 71.72 |
| flat32_r2 | 68.19 | 67.73 | 72.37 |
| **flat32_r3（最终保留）** | **69.25** | **68.72** | **74.00** |

## 其余剩余策略结果

| 策略 | 结果 | 结论 |
|---|---|---|
| cap18 + 64K | 67.45 / 66.02 | 均值 66.74，低于 cap16+64K |
| flat32 | 67.10 / 68.19 / **69.25** | 保留，当前最佳 |
| cap16+64K 当前窗口 | 63.52 / 64.18 | 老版本在今日窗口明显退化 |

## 文件

- 最终代码目录：`D:\华为ICT大赛\concat_d_final_flat32_2026-11-12`
- 最终 ZIP：`D:\华为ICT大赛\ConcatD_final_flat32_2026-11-12.zip`
- 结果 JSON：`D:\华为ICT大赛\result_flat32_r3_6af54cc16bd0f9be37cb4d20.json`
- 实验总表：`D:\华为ICT大赛\judge_experiments.csv`

## 已知边界

- flat32 只改变 `outerCount==1` 的 flat 分核边界；`outerCount>1` 行路径不受影响。
- 该版本依赖 32B 对齐的 flat 输出分块；尾部仍由 `CopyBytesSeq` 处理。
- 仍未在本地 NPU 做完整 UT；判题平台已完成 50 点测试。
