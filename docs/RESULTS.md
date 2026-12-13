# ConcatD 最优稳定版整理（2026-11-24）

## 选型

最终选择 **copybuf** 版本，而不是偶然出现 69.87 的 flat32 样本。

原因：

- flat32 历史最高 69.87 是单次波动样本，后续多次重提不稳定；
- copybuf 是后续交叉验证中唯一稳定高于实时 flat32 的版本；
- 本地 copybuf 7 个文件已与历史高分判题回传源码逐文件比对一致。

## 源码

- 最终目录：`D:\华为ICT大赛\ConcatD_final_copybuf_verified_2026-11-24`
- 上游目录：`D:\华为ICT大赛\concat_d_final_copybuf_2026-11-13`
- 核心文件：
  - `op_host/concat_d_def.cpp`
  - `op_host/concat_d_infershape.cpp`
  - `op_host/concat_d_tiling.cpp`
  - `op_kernel/concat_d.cpp`
  - `op_kernel/concat_d.h`
  - `op_kernel/concat_d_tiling_data.h`
  - `op_kernel/concat_d_tiling_key.h`

## 今日判题结果

| 版本 | 提交 ID | 状态 | 分数 | 名次 | 公开点耗时 |
|---|---|---|---:|---:|---|
| copybuf（首次） | `6b04efac85ad43bbe04cf305` | Pass | 66.24 | 99 | 4.023 / 4.323 / 4.683 / 4.397 / 4.093 |
| flat32（交叉验证） | `6b04f17985ad43bbe0515052` | Pass | 64.40 | 123 | 4.077 / 4.467 / 4.637 / 4.390 / 4.023 |
| copybuf（最终恢复 latest） | `6b04f2dd85ad43bbe054bfb0` | Pass | 64.52 | 122 | 3.847 / 4.534 / 4.710 / 4.574 / 4.170 |

结论：

- 两版本功能都 Pass；
- copybuf 两次实测分别 66.24 / 64.52，仍略高于本次 flat32 的 64.40；
- 平台分数存在窗口波动，最终 latest 保留 copybuf，且为 Pass。

## 历史最佳

- copybuf 历史最佳：68.55（`6af6a5596bd0f9be37651dce`，rank 45）
- flat32 历史最高：69.87（单次波动样本，不作为稳定选择）

## 提交说明

本次没有直接把页面现有错误代码提交。实际流程：

1. 将本地 copybuf 7 个文件写入页面自身的 localStorage 草稿；
2. 刷新进入 ConcatD 答题页，让编辑器加载该草稿；
3. 只点击一次提交按钮；
4. 判题结果 Pass。

页面当前 latest 对应 copybuf。
