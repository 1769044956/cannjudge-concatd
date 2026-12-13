# ConcatD 交接文档（给接手 AI）

> 仓库版：本文件由本地交接文档转换，路径已尽量改为仓库内相对路径。  
> 仓库目录：`official-template/`、`versions/copybuf-selected/`、`versions/flat32-high/`、`versions/cap16-tile64/`、`versions/quotient/`、`docs/`。  
> 如仍有 `D:\` 路径残留，它指的是原始本地工作区，请使用仓库对应目录替代。  
> 原始实测/核对日期：2026-11-24；文档整理：2026-12-13。平台状态随时会变化。

> 生成日期：2026-12-13  
> 最后实测/核对：2026-11-24  
> 题目：CANNJudge「第十一届华为ICT大赛｜昇腾AI算子开发赛道（决赛）」ConcatD  
> 题目页：https://cannjudge.cn/public/ictcompetition/concatd  
> 提交页：https://cannjudge.cn/public/ictcompetition/concatd/submit
>
> 注意：本文记录的是历史实测结果；平台 latest、账号、排行榜和 TBest 随时会变化，接手后请先以现场状态重新确认基线。

---

## 0. 一页摘要

### 目标

用 Ascend C 实现与内置 TBE ConcatD 等价的算子，在 Ascend 910B / CANN 9.1.0 上通过平台 50 个测试点，并尽可能提高题目分数。

### 当前最优稳定选择

选择 **copybuf 版本**，不是单次出现 69.87 的 flat32。

- 最终整理目录：`versions/copybuf-selected`
- 历史 copybuf 最佳：**68.55，rank 45**（提交 `6af6a5596bd0f9be37651dce`）
- 旧账号最后一次确认：copybuf **Pass 64.52，rank 122**（提交 `6b04f2dd85ad43bbe054bfb0`）
- 同一 copybuf 当天另一次：**Pass 66.24，rank 99**（提交 `6b04efac85ad43bbe04cf305`）
- flat32 交叉验证：**Pass 64.40，rank 123**（提交 `6b04f17985ad43bbe0515052`）

### 最重要的结论

1. **分数波动很大**：同一份代码在不同窗口可以差 3~5 分；`latest` 模式会用新提交覆盖旧成绩，不能靠一次高分保留。
2. **69.87 是 flat32 的单次波动样本**，不是稳定最优；夜间 16 轮 flat32 区间 64.52~69.87，中位数约 66.3，均值约 66.8。
3. **copybuf 是目前更稳定的选择**：相对 flat32 的核心改动只有在 `CopyBytesSeq` 中增加真正的 MTE2/MTE3 双缓冲流水线，针对长且 32B 对齐的连续拷贝。
4. **没有在本地 NPU 做过完整 UT/Profiling**；正确性和性能主要靠远程判题平台。
5. **11/16 03:00–04:30 的“夜间冲刺”实际提交的是页面错误代码**，产生了约 30 个 Wrong Answer，不是有效的 copybuf 夜间冲刺样本。接手后不要重犯。

---

## 1. 评分与目标

平台评分口径（来自最终结果文档）：

```text
单测试点得分 = 100 / (1 + log(t / TBest) / log(1.5))
题目得分 = 50 个测试点平均
```

其中 `t` 是本测试点耗时，`TBest` 是平台动态最佳耗时。  
因此：

- 5 个公开点只占 10% 权重，45 个 hidden 点占 90%；
- 优化 hidden 的平均耗时比优化单个公开点更重要；
- 分数对 `t/TBest` 敏感，平台负载和 TBest 更新会造成明显波动；
- “一次最高分”不等于最优代码，必须看多次采样的中位数/稳健性。

精度要求：

- float：1e-4
- half：1e-3
- int：0

ConcatD 是纯数据搬运算子，正常实现不涉及数值计算近似。

---

## 2. 题目语义与支持范围

输入：

- `input_values`：**动态输入列表（DYNAMIC）**；
- `concat_dim`：属性，支持负数归一化；
- 输入格式：ND；
- 数据类型（OpDef 已注册 11 种）：
  - `float16 / float / bfloat16`
  - `int8 / int16 / int32 / int64`
  - `uint8 / uint16 / uint32 / uint64`

输出：

- `output_data`，与输入同 dtype；
- 除 `concat_dim` 外，各维必须一致；
- `concat_dim` 维长度为所有输入该维长度之和；
- rank 支持到 8；
- 0 维输入按长度 1 的一维输入处理（infershape 中处理）；
- 最多 12 个动态输入（`concatd::MAX_INPUTS=12`，与 64B tiling cache line 绑定）。

内核不需要关心具体 dtype 的数值语义，只按字节搬运；dtype 只影响：
- 元素字节数；
- 对齐/尾部拷贝分支；
- tiling key（half/bf16 与其它类型两类）。

---

## 3. 平台、账号与现实约束

### 3.1 目标环境

- Ascend 910B（`ascend910b`）
- CANN 9.1.0
- AIV 核（Ubuntu/CANN 容器由平台提供）

### 3.2 账号

历史上使用过两个账号，成绩不要混为一谈：

| 账号 | user_id | 说明 |
|---|---|---|
| 旧账号 `z18321993937` | `6ae81fd51dac5d235b8f1c49` | 当前用户最后要求使用的账号；有 flat32 69.25 历史成绩 |
| 新账号 `hal25` | `6aec0d791dac5d235b34d065` | 有 copybuf 68.55、flat32 69.87 等历史样本 |

重要：**同一代码在两个账号/窗口上的分数不可直接比较**。平台排行榜/TBest/负载都会影响。交接时先确认当前登录账号，再比较分数。

### 3.3 现实约束

- 本地没有稳定可用的 NPU/A2 编译环境；CodeArts/CANN 环境曾关闭；
- 主要依赖 CANNJudge 远程编译、50 点判题；
- 平台对 `latest` 取最新提交：实验失败会覆盖最高分；
- 每天有提交次数限制（约 50 次/账号/天）；
- 两次提交之间有约 115 秒冷却；
- 页面编辑器是 Monaco，键盘全选/粘贴在某些会话中不稳定；
- 页面当前草稿/代码可能是错误的，不能直接点提交。

---

## 4. 当前实现架构

### 4.1 Host 侧

文件：

- `op_host/concat_d_def.cpp`
- `op_host/concat_d_infershape.cpp`
- `op_host/concat_d_tiling.cpp`

要点：

1. **OpDef**
   - 动态输入 `input_values`；
   - 11 种 dtype；
   - 输出 dtype 与输入一致；
   - 属性 `concat_dim`。

2. **InferShape**
   - 使用 `GetComputeNodeInputNum()` 和 dynamic input shape；
   - 校验 rank、非 concat 维一致性；
   - neg axis 归一化；
   - 0 维输入视为长度 1；
   - 输出在 concat 维求和。

3. **Tiling**
   - 计算：
     - `outer = product(dims before concat_dim)`
     - `inner = product(dims after concat_dim)`
     - `inputRowBytes[i] = axisDim[i] * inner * dtypeBytes`
     - `outputRowBytes = sum(inputRowBytes)`
   - 平台 UB/coreNum 缓存；
   - 分核：
     - `totalBytes <= 8 KiB`：单核；
     - `< 32 KiB`：按 8 KiB/core 逐步增加；
     - 其他：先用全部 AIV 核，再限制上限 **16 核**；
   - UB tile：
     - `usableUb = ubSize - 8 KiB`
     - `tileBytes = usableUb/2`，上限 **64 KiB**，下限 1 KiB，32B 对齐；
   - 小 shape 会把 tile 缩到刚够用，降低 buffer 初始化成本；
   - tiling struct 压到 **64B 单 cache line**：
     - `tensorNum`
     - `tileBytesAndRank`（低 24 位 tile bytes，高 8 位 rank）
     - `outerCount`
     - `inputRowBytes[12]`
   - tiling key 只有 half/bf16 与其它两类（因为 kernel 是 dtype-independent 字节搬运）。

### 4.2 Kernel 侧

文件：

- `op_kernel/concat_d.cpp`
- `op_kernel/concat_d.h`
- `op_kernel/concat_d_tiling_data.h`
- `op_kernel/concat_d_tiling_key.h`

入口顺序：

1. `FastScalarConcat`（编译期开关 `ENABLE_SCALAR_FAST_PATH=false`，默认关闭）；
2. `FastMteConcat`（短/中 shape 单核快速路径）；
3. 通用 `ConcatDKernel`。

#### FastScalarConcat

- 极短输出（<=256B）可选标量路径；
- 但历史 A/B 显示它不如少量 MTE 事务，因此默认关闭。

#### FastMteConcat

条件：

- `GetBlockNum()==1`
- `outerCount==1`
- 总字节 `<=8 KiB`
- tensorNum 合法
- descriptor offset 合法

特点：

- 不使用 TPipe/TQue；
- 直接在 UB 固定偏移 `8 KiB` 建立 raw buffer；
- 一次性读取 tiling 和 descriptor 地址表；
- 如果所有段/源地址/输出地址都 32B 对齐，走**一次连续的 DataCopy（Gather 所有段 + 一次写输出）**；
- 否则按段 `DataCopyPad`；
- 对窄 dtype/非 32B 段，按每段 32B slot 处理。

#### 通用 ConcatDKernel

- 解析 tensor-list descriptor，得到每输入地址表；
- 两种主路径：
  - `wholeOutput_`：outer==1、单核、所有段能装进一个 tile → `ProcessWholeOutput()`，一次 MTE2→MTE3；
  - 否则按 row/flat 分核。

- **flat 路径（`outerCount==1` 或 outer 小于核数）**
  - 按总字节分核；
  - `outerCount==1` 时，分核边界按 **32B 对齐**；
  - `ProcessFlatRange()` 跨输入段顺序复制，尾部用 `CopyBytesSeq`。

- **row 路径（`outerCount>1`）**
  - 按行分核；
  - 每个输入段分别搬：
    - 完全对齐的 row/stride → `ProcessRowsAligned()`；
    - 偶数地址/字节 → `ProcessRowsTyped<uint16_t>()`；
    - 其它 → `ProcessRowsTyped<uint8_t>()`；
  - 使用 `DataCopyExtParams` 的 block count/stride 完成多行 gather/scatter；
  - `TQueBind<VECIN,VECOUT,2>` 双缓冲。

#### copybuf 相对 flat32 的唯一核心改动

`CopyBytesSeq` 增加**长且 32B 对齐范围的实际 MTE2/MTE3 双缓冲流水线**：

```text
Alloc -> load first -> EnQue
while remaining:
    Alloc -> load next -> EnQue
    DeQue previous -> store previous -> Free previous
DeQue last -> store -> Free
```

而旧实现是每个 tile 都：

```text
Alloc -> load -> EnQue -> DeQue -> store -> Free
```

因此旧实现第二个 queue buffer 并没有真正和上一个 store 重叠。  
copybuf 的改动集中在：

- `op_kernel/concat_d.h` 的 `CopyBytesSeq`；
- 约 +58/-3 行；
- 只对 `bytes > tileBytes_` 且源/目标地址 32B 对齐的长拷贝启用；
- 尾部和未对齐部分保持原逻辑。

**这解释为什么 copybuf 更适合大/长连续搬运，而小 shape/短尾可能没有明显收益。**

#### 关键常量

| 常量 | 值 | 说明 |
|---|---:|---|
| `MAX_INPUTS` | 12 | 与 64B tiling cache line 绑定 |
| `QUEUE_DEPTH` | 2 | TQueBind 双缓冲 |
| `BLOCK_ALIGN` | 32B | UB/GM 对齐 |
| `MAX_TILE_BYTES` | 64 KiB | 稳定版本的 tile 上限 |
| `MIN_TILE_BYTES` | 1 KiB | 最小 tile |
| `SCALAR_MAX_BYTES` | 256B | 标量路径上限（默认禁用） |
| `FAST_MTE_MAX_BYTES` | 8 KiB | FastMte 上限 |
| blockDim 上限 | 16 | 平台调优后稳定值 |

---

## 5. 已验证结果与分数波动

### 5.1 关键提交

| 版本 | 账号 | Submission ID | 状态 | 分数 | 名次 |
|---|---|---|---|---:|---:|
| copybuf 历史最佳 | 新账号 | `6af6a5596bd0f9be37651dce` | Pass | **68.55** | 45 |
| flat32 历史最高（单次） | 新账号 | `6af61df46bd0f9be37707560` | Pass | **69.87** | 31 |
| flat32 旧账号最佳 | 旧账号 | `6af54cc16bd0f9be37cb4d20` | Pass | **69.25** | 31 |
| copybuf 当天首次 | 旧账号 | `6b04efac85ad43bbe04cf305` | Pass | **66.24** | 99 |
| flat32 交叉验证 | 旧账号 | `6b04f17985ad43bbe0515052` | Pass | **64.40** | 123 |
| copybuf 最终恢复 latest | 旧账号 | `6b04f2dd85ad43bbe054bfb0` | Pass | **64.52** | 122 |

### 5.2 公开点耗时（平台 time 字段）

copybuf 当天首次：

```text
4.023 / 4.323 / 4.683 / 4.397 / 4.093
```

flat32 交叉：

```text
4.077 / 4.467 / 4.637 / 4.390 / 4.023
```

copybuf 最终：

```text
3.847 / 4.534 / 4.710 / 4.574 / 4.170
```

这些 time 是平台口径；历史文档里有时写“μs”，但实际按平台 time 字段理解，不要拿去做本地单位换算。

### 5.3 flat32 夜间 16 轮

来自 `OVERNIGHT_RESULTS.md`：

- 最高：69.87 / rank31
- 当前 latest：68.48 / rank44
- 区间：64.52 ~ 69.87
- 中位数：约 66.3
- 均值：约 66.8

结论：69.87 是尾部样本，不代表稳定代码上限；`latest` 会覆盖它。

### 5.4 同日 copybuf 波动

- 66.24（rank99）
- 64.52（rank122）

同一份 copybuf 代码当天就波动 1.7 分，因此建议用**多次采样的中位数**比较版本，而不是只看一次最高分。

---

## 6. 已尝试的方向

### 6.1 保留/成功方向

| 方向 | 结果/结论 |
|---|---|
| 64B compact tiling | 降 host→kernel 参数传输成本，保留 |
| dtype-independent 字节搬运 | 11 种 dtype 统一，正确性通过 |
| 32B align flat 分核 | flat32，历史最高 69.25/69.87；保留为交叉版本 |
| cap16 + tile64K | 稳定基线；cap8/24 不安全；保留 |
| FastMte 单核快速路径 | 短/中 shape 减少 TPipe/队列/tiling 参数开销，保留 |
| AllAlign 行路径 | 对 32B 对齐行/stride 直接用 DataCopy；保留 |
| `ProcessWholeOutput` | outer1、单核、全部段装下时一次搬运；保留 |
| `CopyBytesSeq` copybuf 双缓冲 | 当前选中稳定版本；长连续段 MTE2/MTE3 overlap；核心改动 |
| 11 种 dtype | 全部注册并通过 50 点功能测试 |

### 6.2 失败/淘汰方向

这些方向已有足够负结果，除非有新证据，不要重复：

| 方向 | 结果/结论 |
|---|---|
| `MAX_INPUTS 12→32` | 61.37；hidden 没有 13+ 输入收益，结构变大反而慢 |
| `scalar64`（<=64B 标量） | 约 63.61 两次均值；无稳定收益，淘汰 |
| `fast16`（8K→16K raw） | 65.36 两次均值；无稳定收益，淘汰 |
| `tile48` | 63.29；单独无效 |
| `tile80` | 65.67；过大，淘汰 |
| `cap8` | 一次 66.29，二次 TLE；不安全 |
| `cap12` | 63.49；不如 cap16 |
| `cap18` | 67.45/66.02，均值低于 cap16+64K |
| `cap20` / `cap24` | 65.77 / TLE；不如 cap16，24 不安全 |
| `outer1` 单独单核 48K | 66.09 / 61.42；不稳定 |
| `fullub 176K 单缓冲` | TLE |
| `AllAlign 关闭` | 68.72 / 63.68，波动大；无稳定收益，默认保留开启 |
| `MicroAPI` 探针 | Compile Error；910B/CANN9.1 无 `AscendC::MicroAPI`，arch35 SIMT/vector gather 不可移植 |
| `qdepth3` | 65.79 量级，未见超过稳定基线 |
| `copybuf_fast16` | 65.64，未超过 copybuf |
| `copybuf_ladder` | 61.77，失败 |
| `copybuf_tpipe` | 64.79，失败 |
| `flat512` / `flatall` / `wideflat` / `smallouter8` / `keyflat` / `rowtyped` / `inputsplit` / `packed_rows` / `quotient` / `noalign` / `qr_packed32` | 一轮或少量采样，普遍 61~67 或波动大；详见 `judge_experiments.csv` |

### 6.3 部分有效但未定论

| 方向 | 结论 |
|---|---|
| flat32 | 功能正确，历史单次最高 69.87；夜间中位数仅约 66.3，是否“稳定优于 copybuf”取决于窗口，不能只看最高一次 |
| copybuf | 功能正确，历史 68.55；同日 66.24/64.52；目前选为最终稳定版 |
| AllAlign | 半开/半关都没稳定差异，保留开启 |
| cap16/64K | 历史多次 Pass，但具体分数受窗口影响；作为安全 baseline |
| `FastScalar` | 默认关闭；极小 shape 可能仍有边界收益，但历史 A/B 不利 |

---

## 7. 尚未尝试/值得探索的方向

按优先级建议：

### 7.1 首先做“稳定基线”，不要立刻改算法

- 把 copybuf 在目标账号上重复提交 5~10 次；
- 记录每次 score、rank、5 个公开点 time、hidden 反推均分；
- 用中位数和分布判断，而不是一次最高分；
- 建立“当前窗口的 copybuf 基线”，否则后面的实验无法比较。

### 7.2 copybuf 参数与路径

- `CopyBytesSeq` 双缓冲的触发阈值：
  - 当前仅 `bytes > tileBytes_ && 32B aligned`；
  - 可测试更小/更大的阈值、不同 chunk 大小；
  - 小 shape 是否切换到原串行路径以减少设置成本。
- 双缓冲深度：
  - 当前 TQueBind depth=2 + 显式流水；
  - 可考虑 3 buffer 的显式 pipeline（不是简单 qdepth3）。
- 长连续段、多输入段、跨段尾部三种情况的 MTE2/MTE3 overlap 是否都能受益。
- 对齐 32B 但非 64B/128B 的地址是否影响 burst 效率；可测试更宽对齐条件。

### 7.3 tiling/路径选择

- 现在路径主要由 `outerCount`、`totalBytes`、对齐、tile 容量决定；
- 未做**shape-aware tiling key**：
  - 不同 rank/axis/outer/rowBytes/输入数选择不同 kernel 分支；
  - 例如小 outer、flat 大连续段、多行小段分别专用。
- `blockDim` 目前上限 16、按总字节粗分；
  - 可按 `rowBytes`、段数、outerCount、core 数做更细的动态选择；
  - 但 cap8/24 已有 TLE 负结果，新增 cap 必须验证 hidden 稳定性。
- 输入数 12 是 64B cache line 约束；
  - 13~16 个输入是否有收益未验证；max32 已证明结构变大无益，但 12→16 的小步还没有系统实验。
- 为每输入地址表/偏移做更激进的预计算，减少 GM descriptor 读取；
  - 注意 tiling 只能保持 64B；需要额外 metadata 时评估一次额外 GM load 的收益。

### 7.4 非对齐/尾部和窄 dtype

- `DataCopyPad` 目前是通用尾部；
- 对 1B dtype（int8/uint8）和奇数长度，测试是否可用更宽的 uint16/uint32 对齐块 + 尾部；
- 行 stride 非 32B 对齐时，typed pipeline 的选择阈值可调。
- 多输入最后一段/尾部短拷贝的启动开销，可能影响小 shape。

### 7.5 性能观测与本地工具

- 若有 A2/CANN 环境：
  - 跑完整 UT；
  - 用 profiling 看 MTE2/MTE3 利用率、scalar/instruction 开销、UB bank conflict；
  - 对 5 个公开点和不同 hidden shape 分桶。
- 若没有环境：
  - 只做单变量实验，每次保留 diff/commit；
  - 每次至少 3 次提交，避免把波动当收益。

### 7.6 不建议优先尝试

除非有新证据，否则不要先做：

- MicroAPI / arch35 SIMT / vector gather；
- cap8、cap24、fullub 176K；
- tile80；
- max inputs 32；
- scalar64、fast16；
- qdepth3、copybuf ladder/tpipe；
- 直接提交页面当前代码或未校验草稿。

---

## 8. 风险与操作陷阱

### 8.1 评分/提交

- `latest` 覆盖旧成绩：实验前记录当前 best 的 submission id；失败后要恢复已验证 Pass 版本。
- 同代码分数会变：不要用单次 69.87 证明代码更优。
- TBest 动态变化：同样 4.0s 在不同时间分数不同。
- 隐藏点 45 个，公开点 5 个；不要只盯公开点。
- 每日额度和 115s 冷却；批量实验前规划提交次数。

### 8.2 账号

- 旧账号 `z18321993937`（id `6ae81...`）与新账号 `hal25`（id `6aec...`）历史分数不要混用。
- 先确认当前登录账号，再提交。

### 8.3 页面/编辑器

- 当前页面代码可能是错误的；**不要直接点击页面现有的“提交代码”**。
- Monaco 全选/粘贴可能只选到末行，且校验可能假通过；不要凭一次粘贴成功判断源码正确。
- 可靠做法：
  1. 本地 7 文件先与一次成功判题的 `files` 回传逐文件比对；
  2. 使用页面自身 localStorage 草稿加载（key 形式 `cannjudge_editor_<problemId>_<userId>`）；
  3. 刷新答题页确认草稿加载；
  4. 再点击一次提交；
  5. 判题后从提交详情下载/比对源码。
- 页面编辑器的失败尝试不要算作有效实验。

### 8.4 代码

- tiling struct 限制 64B；新增字段会破坏 cache line/输入数假设。
- `DataCopy`/`DataCopyPad` 的 UB 目标需要 32B 对齐；窄 dtype 任意字节数容易踩坑。
- 32B 对齐分核边界在 `outerCount==1` 才使用；尾部仍走 `CopyBytesSeq`。
- 旧 copybuf 之前有“假双缓冲”：Alloc→EnQue→DeQue→store→Free 每个 tile 串行；copybuf 才是显式 overlap。
- 大 tile 可能 TLE；cap8/24 已验证不安全。

---

## 9. 复现与提交 SOP

### 9.1 本地准备

1. 从最终目录复制一份只读基线：
   `versions/copybuf-selected`
2. 新实验复制到独立目录，禁止直接改基线。
3. 若要构建：

   ```bash
   source /path/to/cann/set_env.sh
   bash build.sh -j4
   DEVICE_ID=0 bash build.sh -j4 -e
   ```

   CPU UT/API UT 按 README 要求配置；当前历史工作大多没跑完整本地 NPU UT。

### 9.2 提交前检查

- 确认题目是 **ConcatD**，不是 CtcLossV2/PadV3Grad；
- 确认账号；
- 本地 7 文件与历史 Pass 回传源码一致；
- 页面草稿为本次源码；
- 不点击页面当前错误代码的提交按钮；
- 记录实验目录、diff、版本名。

### 9.3 提交后记录

至少保存：

- submission `_id` / ID；
- status（Pass / Wrong Answer / Compile Error / TLE）；
- score / rank；
- 5 个公开点 time；
- 如果是实验，记录源码目录和改动摘要。

建议追加到：

```text
docs/judge_experiments.csv
```

### 9.4 实验失败后的恢复

- 立即用已验证 copybuf 重新提交，确保 latest 是 Pass；
- 不要留下错误版本作为平台最新；
- 若失败版本导致 hidden TLE，优先恢复 copybuf/基线，不要继续叠加。

---

## 10. 文件与证据索引

### 最终源码

- [ConcatD_final_copybuf_verified_2026-11-24](versions/copybuf-selected)
- [RESULTS.md](docs/RESULTS.md)

### 最终 7 文件 SHA256

```text
op_host/concat_d_def.cpp          5e0d9a41e307bef7200f7a324494806685c877b0aba322e96f28e621d6fdf200
op_host/concat_d_infershape.cpp   bd91d506323ed290ed1562b7788d9e3b72d9a6262bc34d0eb0add0032a21c48d
op_host/concat_d_tiling.cpp       8480d344559d0e395186681272ec5c9f571a1a1cfc0a4f4a735fb1c14fe7958e
op_kernel/concat_d.cpp            9a1846bc33d0579947dae52e207f5cbe663841ad8cbc2afafe85f1b00b8122f2
op_kernel/concat_d.h              d0aac985bdc4931f8934e1f59dd728d7ec91b805c766d2907e5a2eba52f99ae3
op_kernel/concat_d_tiling_data.h  61824d8aab3145b97bfdeab339d8db4d87bbaebc36e4d2b01af269a7e4cfcd81
op_kernel/concat_d_tiling_key.h   ca9550414f163ea13c3dc3b70101c9a8e8b139f78e2aa81c8d445c7622d42f42
```

### 历史结果文档

- [judge_experiments.csv](docs/judge_experiments.csv)：约 150 行提交/实验记录
- [FINAL_RESULT_2026-11-12.md](docs/FINAL_RESULT_cap16_tile64.md)：fix10/cap16/64K 阶段总结
- [FINAL_RESULT_2026-11-12_flat32.md](docs/FINAL_RESULT_flat32_69.25.md)：flat32 69.25 总结
- [OVERNIGHT_RESULTS.md](docs/OVERNIGHT_RESULTS.md)：flat32 夜间 16 轮
- [concat_d_final_copybuf_2026-11-13\FINAL_RESULT_FLAT32.md](docs/RESULTS.md)：copybuf 版历史结果模板
- [ConcatD_final_copybuf_verified_2026-11-24\RESULTS.md](docs/RESULTS.md)：最终选型/提交结果

### 关键结果 JSON

- `result_overnight_base_041118_6af61df46bd0f9be37707560.json`：flat32 69.87 单次
- `result_flat32_r3_6af54cc16bd0f9be37cb4d20.json`：old 账号 flat32 69.25
- `result_copybuf_r2_6af6a5596bd0f9be37651dce.json`：copybuf 68.55
- `result_*copybuf*` / `result_flat32*`：其他历史采样

### 上游源码目录

- `concat_d_final_copybuf_2026-11-13`：copybuf 原始完整工程
- `concat_d_final_flat32_2026-11-12`：flat32 交叉版本
- `concat_d_final_2026-11-12`：cap16+64K 阶段版本

---

## 11. 给接手 AI 的第一步建议

1. **不要先写代码**；先登录正确账号，确认 ConcatD 页面和当前 latest。
2. 打开最终目录，核对 7 个 SHA256；若不一致，先用最终目录重新覆盖。
3. 用 copybuf 做 3~5 次基线提交，记录分数分布/中位数；不要被一次高分诱导。
4. 只在独立实验目录做一个变量：
   - 优先 copybuf pipeline 阈值/深度；
   - 次选 shape-aware tiling 选择；
   - 再次选尾部/1B dtype。
5. 每次实验至少 3 个样本；若中位数没有提高，回退。
6. 任何失败实验后，恢复 copybuf 到 latest，再继续。
7. 不要重试已证伪方向，尤其是 cap8/cap24/fullub/MicroAPI/tile80/max32。
8. 如果平台账号/分数/页面状态与本文不同，以**现场状态**为准，并在实验 CSV 中记录新的基线。

---

## 12. 当前结论一句话

**ConcatD 的正确性和主要性能路径已经打通；copybuf 是当前最稳妥的高分版本，历史最佳 68.55，flat32 只有单次 69.87 的窗口高点。剩余提升空间主要在 copybuf 流水线参数、shape-aware tiling 和非对齐尾部，而不是继续换更大的 tile、更多输入或重复失败的多核 cap。**