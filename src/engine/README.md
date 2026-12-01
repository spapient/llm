# engine — 推理引擎骨架：请求接入 → 调度 → 分页 KV → 采样 → 输出

连续批处理与分页 KV 的中性编排契约。本层只定义请求生命周期、调度策略、块表 /
引用计数与采样管线的可执行闭环；真实前向发射（logits 产出）、设备侧 KV 读写与
detokenize 回填写执行边界，留 P2 接入。组件对照 vLLM / SGLang anatomy：请求处理器
（`Tokenizer`）、调度器（waiting / running 队列与策略）、KV 缓存管理器（块池、块表、
引用计数）、模型执行器（`DevicePipeline`）、输出处理器（`Sampler`）。

## 文件职责（扁平布局，按职责命名）

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `mod.rs` | 引擎门面：请求接入、KV 块数预算推导、单步编排骨架；产出 [`EngineOutput`](./mod.rs) 契约 | `Engine`、`EngineOutput` |
| `request.rs` | 请求与生命周期状态机：prompt / 输出、调度元信息、完成判定 | `Request`、`RequestState` |
| `scheduler.rs` | 连续批处理调度：running decode / waiting prefill 分组，批大小与 token 预算双约束，策略排序 | `Scheduler`、`Batch`、`SchedulerConfig`、`SchedulePolicy` |
| `paged_kv.rs` | PagedAttention 块池：逻辑块 → 物理块块表、引用计数、fork 共享、OOM 语义 | `PagedKvManager`、`PagedKvConfig`、`ReqEntry` |
| `sampler.rs` | 采样管线：温度缩放 → softmax → top-k → top-p 核 → 重归一化 → 抽取；贪心与 nucleus 两种实现 | `Sampler`、`GreedySampler`、`TopPSampler`、`SamplingConfig`、`sampler_for` |
| `tokenizer.rs` | 文本 ↔ token id 契约；具体 BPE / 词表实现为适配点 | `Tokenizer` |

## 不变量（构造入口收敛，错误走 `Result` / `FrameError`）

- 块表由 [`PagedKvManager`](./paged_kv.rs) 按请求 id 托管，`Request` 上不重复保存，
  避免双份状态漂移；`ReqEntry` 内聚块表与已填充 token 数，同步不跨结构。
- 物理块引用计数：fork 共享 +1，释放 -1，归零才归还空闲池；源释放后目标仍持有的
  块不得提前回收。块按需分配，末块未填充部分是唯一内部碎片。
- 调度器三态分立：`waiting` / `running` / `finished`；入队即达完成条件的请求不进
  批次，直接交接 `finished`；已完成的 running 请求移出 running 并回收其 KV。
- 预算双重约束：`max_batch` 限批内请求数，`token_budget` 限新 token 数；KV 空闲块
  为 0 时新请求留 waiting，不产生半截分配。
- 采样截断顺序对齐 vLLM / HF：温度先于截断，top-k 先于 top-p；核内至少保留 argmax，
  概率质量下溢 / 非有限时回退贪心；`TopPSampler` 持确定性 xorshift64 状态，同种子可复现。
- [`PagedKvConfig::block_bytes`](./paged_kv.rs) 连乘经 `checked_mul`，溢出返回错误不回绕；
  块数预算 `estimate_blocks` 以 `block_bytes > 0` 为前提，空块字节报 `InvalidState`。

## 抽象边界

- `Sampler`、`Tokenizer` 均 `Send + Sync`；`sampler_for` 按配置选实现，`Engine` 不直接
  引用具体采样器类型；新增采样策略在工厂登记，主干编排不动。
- 调度策略经 `SchedulePolicy` 枚举派发：`Fcfs` / `Priority` / `CacheAwareLongestPrefix`；
  策略只决定 waiting 排序键，准入预算与状态迁移逻辑共用同一道循环。
- `PagedKvManager` 只暴露块 / 槽位映射与引用计数语义，不持有设备张量；真实 KV 张量
  存储与设备副本属执行层。

## 冻结边界（P2，本层不落地）

前向发射产出 logits、设备侧 KV 块读写、采样后 detokenize 回填到输出文本、`WaitingForMem`
显存压力迁移路径、`Aborted` 取消 / 抢占、采样种子由 `SamplingConfig` 透传、重复 / 频率 /
存在惩罚与 min-p logits-processor，均属执行层与上层装配；本层只产出可调度、可分配、
可采样、可审计的中性骨架。
