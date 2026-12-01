# engine 推理引擎骨架层 — 三轮自主反思优化与复评报告

> 对象：`src/engine/`（请求接入、连续批处理调度、分页 KV、采样管线、分词契约、门面骨架）。
> 取证 → 落地 → 闸门复核，三轮自主反思；评分只对层内可验证项给分，冻结的 P2 执行面在
> 子系统总分封顶，不为凑满分抬分。

## 1. 基线快照（优化前取证）

| 项 | 基线 |
| --- | --- |
| 文件 | `mod.rs` 193 · `paged_kv.rs` 197 · `request.rs` 59 · `sampler.rs` 349 · `scheduler.rs` 254 · `tokenizer.rs` 11；`README.md` 空（0 字节） |
| 规模 | 生产 **818** 行 / 测试 245 行；**19 条 `rstest!`**（paged_kv 4、sampler 10、scheduler 5），0 裸 `#[test]` |
| testkit 锁定公共面 | `paged_kv::{PagedKvConfig, PagedKvManager}`、`sampler::{GreedySampler, Sampler, SamplingConfig, TopPSampler}`；`PagedKvManager::new/alloc/free/available`、`Sampler::sample`、`TopPSampler::new/default` 签名不可破坏 |
| 内部面（无外部调用） | `Engine/EngineOutput/Request/RequestState/Scheduler/Batch/SchedulerConfig/SchedulePolicy/Tokenizer/sampler_for`，属 P2 冻结门面与内部骨架 |
| 已具备 | 连续批处理 prefill/decode 分组；批大小 + token 预算双约束；三种调度策略；分页块表 + 引用计数 + fork 共享；温度/softmax/top-k/top-p 核内重归一化与确定性 RNG；类型化 `FrameError` 错误路径 |

### 基线缺口（取证结论）

1. **结构冗余**：`Batch.all` = `decode.clone()` + `prefill`，纯重复派生字段；`BlockPool` 是只包一层 `free` 队列 + `refcount` 哈希表的薄包装，与 `PagedKvManager` 无职责分界。
2. **死占位语句**：`Engine::step()` 内残留 `let _ = &batch;`、`let _ = req.sampling.clone();` 等前向/采样未落地的占位死语句；批内 `is_finished` 回收与 `take_finished()` 回收双路径并存（`free` 虽幂等，但状态机待前向落地后理顺）。
3. **配置装配重复**：`with_default_kv` 与 `estimate_blocks` 各自重复列出 `PagedKvConfig` 的六字段拼装。
4. **状态机标注缺位**：`WaitingForMem`、`Aborted` 变体在全仓零引用，未标注为预留迁移路径，易被误读为已实现状态。
5. **测试覆盖薄**：`Request` 生命周期（total_tokens / 按输出长度完成 / 追加 token）无用例；`Priority` 策略排序无锁定用例。
6. **文档缺位**：README 空白；职责表、不变量、抽象边界、冻结面只散在代码注释里。

## 2. 三轮迭代记录

### round1 — 结构精简与死代码清除

- **`Batch.all` 删除**：`Batch` 仅保留 `prefill: Vec<u64>`、`decode: Vec<u64>`；`schedule()` 末尾不再组装派生 `all`；`step()` 遍历改走 prefill + decode 分组。
- **`BlockPool` 内联**：空闲块队列与引用计数表收进 `PagedKvManager`，字段直为 `free` / `refcount` / `entries` / `config`；`new()` 用 `(0..num_blocks).collect()` 初始化空闲池，消除一层无职责分界的薄包装。
- **配置装配去重**：抽私有 `kv_config(&EngineConfig, heads, head_dim, layers, dtype, num_blocks)` 助手收口 `PagedKvConfig` 六字段拼装；`with_default_kv` 与 `estimate_blocks` 均走该助手（`block_bytes` 不依赖 `num_blocks`，预算估算传 0）。
- **step 死占位清理**：移除 `let _ = &batch;`、`let _ = req.sampling.clone();`；批内不可达的 finished 回收分支删除（finished 请求已由调度器移出 running 并入 `finished` 列表，由 `take_finished()` 统一回收）；前向/采样边界以注释标注 P2。

### round2 — 抽象校准与测试补强

- **状态机语义标注**：`RequestState::WaitingForMem`、`Aborted` 标注为显存压力 / 取消抢占预留变体，明确当前骨架尚未写入迁移逻辑（P2），与已实现的 `Waiting/Running/Finished` 区分。
- **测试补强**（全量 `crate::rstest!`，0 裸 `#[test]`）：
  - `Request`：`total_tokens = prompt + output`；未达 `max_new_tokens` 不完成；追加到输出长度达上限即完成。
  - `Scheduler`：`Priority` 策略按优先级降序准入（高优先级先入 prefill）。
- **抽象边界复核**：`Sampler` / `Tokenizer` 保持 `Send + Sync` 对象安全；`sampler_for` 工厂按配置选实现，`Engine` 不引用具体采样器类型；策略枚举只决定 waiting 排序键，准入预算与状态迁移共用同一道调度循环。

### round3 — 反思复核与文档收口

- 全仓检索旧符号残留：`batch.all`、`BlockPool`、`.pool.` 在生产代码 0 命中；`docs/glm.md` 符号目录移除 `BlockPool`、内聚条目改名 `ReqEntry` 并校正行号；历史快照报告（architecture-audit）保留时点原状不改写。
- README 落地：定位、六文件职责表、六条不变量、抽象边界、P2 冻结面。
- 全量闸门复核（见 §4），clippy / fmt / check 净，0 failed。

## 3. 标杆对照

| 能力 | vLLM | SGLang | 本层现状 |
| --- | --- | --- | --- |
| 连续批处理 | 每 decode 步退役结束请求、准入 waiting；`waiting/running` 双队列 | 迭代级批组成，结束请求同步释放块 | running decode / waiting prefill 分组，结束请求入 `finished` 列表回收 KV |
| 调度策略 | FCFS / priority 策略 | cache-aware 默认，按 radix 前缀命中路由 | `Fcfs` / `Priority` / `CacheAwareLongestPrefix` 三策略；cache-aware 按 `prefix_match_len` 降序 |
| 分页 KV | 空闲块队列 + 块表 + 引用计数，PagedAttention | RadixAttention 前缀树复用 KV | 逻辑块 → 物理块块表、引用计数、fork 共享、OOM 语义；前缀树复用未建模（仅标量排序键，P2） |
| 预算约束 | `max_num_batched_tokens` 分块 prefill | 批大小 / token 预算准入 | `max_batch` 限请求数、`token_budget` 限新 token 数；空闲块为 0 留 waiting；chunked prefill 未建模（P2） |
| 采样 | 温度 / top-k / top-p / min-p / 惩罚项 | 同系 logits-processor | 温度 → softmax → top-k → top-p 核内重归一化；贪心回退；种子确定性可复现；min-p / 重复 / 频率 / 存在惩罚未建模（P2） |

**主动规避的标杆缺点**：
- 不在骨架内引入设备张量存储；`PagedKvManager` 只托管块表与引用计数，真实 KV 张量落执行层，避免编排层与后端存储耦合。
- 不把采样 RNG 状态散到请求上；`TopPSampler` 内部持原子状态，工厂按配置装配，引擎门面不绑定具体采样器。
- 策略排序与准入预算分两段但共用同一 waiting 遍历，不为每种策略复制一道预算循环；新增策略只补排序臂。
- 块字节连乘全程 `checked_mul`，溢出显式报错不回绕；核内截断保留 argmax 兜底，概率下溢不空集。

## 4. 闸门证据（round3 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error、0 warning |
| `cargo clippy --workspace --all-targets` | engine 子系统 0 warning、0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **450** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| engine `rstest!` | **21** 条（paged_kv 4、request 1、sampler 10、scheduler 6），0 裸 `#[test]` |
| engine 代码量 | 生产 **800** 行 / 测试 284 行 / README 49 行；基线生产 818 行（**生产代码 −18 行**），测试 +39 行为覆盖投资 |

> 注：基线 lib 448 passed；本轮新增 request 生命周期 1 条、Priority 策略 1 条后 450 passed，0 failed。
> 并发在途的 device/reference/testkit 瞬时报错经复核属其它层中间态，不属 engine 范围，未介入。

## 5. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| 架构 | 9.3 | 8.5 | `Sampler/Tokenizer` trait 边界、策略枚举派发、三态调度器、KV 块表所有者四层分立清晰；`BlockPool` 薄包装内联后职责无重叠。扣 0.7：`Engine` 门面混合持有 config/scheduler/kv/pipeline/sampler/tokenizer/weights/next_id；前缀复用仅标量排序键，radix 树未建模；`SamplingConfig.max_new_tokens` 与 `Request.max_new_tokens` 双份。 |
| 质量 | 9.3 | 8.5 | 块字节 `checked_mul` 溢出报错，OOM/NotFound/InvalidState/UnsupportedDtype 类型化；核内下溢、非有限、空核均回退贪心；`free` 引用计数归零才归还。扣 0.7：`step()` 骨架不产真实 token；`WaitingForMem/Aborted` 预留未写入迁移；采样种子未由配置透传。 |
| 命名规范 | 9.7 | 9.5 | `BlockPool` 内联后以 `ReqEntry` 内聚块表与填充进度；`prefill/decode` 分组语义明确；工厂 `sampler_for` 对齐惯用法；模块/类型/字段蛇形一致。扣 0.3：`SamplingConfig.max_new_tokens` 与请求侧 `max_new_tokens` 命名同指一量双份。 |
| 可维护性 | 9.3 | 8.8 | 配置装配收进 `kv_config` 助手；README 职责/不变量/边界齐备；clippy/fmt 净；死占位语句清除后公共面无空转方法。扣 0.7：`Engine` 的 pipeline/sampler 为 P2 占位字段，靠 `#[allow(dead_code)]` 标注；双份 max_new_tokens 需在装配层保持一致。 |
| 可扩展性 | 9.2 | 8.5 | 新采样策略在 `sampler_for` 登记；新调度策略补枚举排序臂；KV 管理器设备无关。扣 0.8：策略排序内联在 match 臂，无注册表/插件注入；前缀树、chunked prefill、min-p/惩罚项属 P2。 |
| 可测试性 | 9.0 | 8.5 | 21 条用例覆盖块向上取整/fork 引用计数/OOM、贪心平局/核内截断/top-k/温度地板/种子可复现/秩拒绝、分组/批上限/token 预算/完成交接/两种策略排序、请求生命周期。扣 1.0：无 property 测试；fork 后写时复制未解码用例；Engine 门面前向边界未测（P2）。 |
| 性能 | 8.8 | 6.5 | 层内为元数据编排，一次性 O(n)；waiting 线性扫描排序；nucleus 多次收集 Vec（词表规模小，热路径属执行层）。子系统扣 2.3：真实设备 KV 读写、前向发射、采样 logits 取数均属 P2 冻结边界，层内不可验证吞吐。 |
| **综合** | **9.23** | **8.25** | 生产代码在去包装、删死语句、装配去重后更紧，测试覆盖补齐生命周期与策略分支；距满分差距集中在 P2 前向/设备执行面、前缀树与 logits-processor，非本层可在不越界前提下闭合。 |

## 6. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：前缀 KV radix 树复用（命中/插入/淘汰）；`Engine` 门面拆分配置持有、执行器、输出处理器；消除 `SamplingConfig.max_new_tokens` 与 `Request.max_new_tokens` 双份。
- **质量 → 10**：前向发射产出 logits 并回填采样结果；`WaitingForMem` 显存压力迁移与 `Aborted` 取消/抢占状态写入调度器；采样种子由 `SamplingConfig` 透传。
- **性能 → 10**：设备侧分页 KV 块读写与前缀复用；chunked prefill 按 `max_num_batched_tokens` 分块；waiting 按策略索引化准入；nucleus 收集复用缓冲。
- **可扩展性 → 10**：策略 / 采样器注册表与工厂注入；新后端 KV 存储适配器；min-p、重复/频率/存在惩罚接入 logits-processor 链。
- **可测试性 → 10**：调度与块表 property 测试；fork 后写时复制解码用例；跨后端同批 KV 一致性对拍；Engine 门面端到端一步前向→采样→回收用例。

## 7. 参考来源

- vLLM 解剖：调度器 waiting/running 队列、KV 缓存 free_block_queue 与策略：<https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html>
- vLLM PagedAttention 与连续批处理能力清单：<https://docs.vllm.ai/en/v0.7.3/>
- vLLM 调度配置：`max_num_batched_tokens` 与 chunked prefill：<https://docs.vllm.ai/en/latest/api/vllm/config/scheduler/>
- SGLang RadixAttention 前缀树 KV 复用与 cache-aware 调度（arXiv 2312.07104）：<https://arxiv.org/pdf/2312.07104>
- SGLang cache-aware 路由：按前缀命中最长的 worker 调度：<https://docs.sglang.io/advanced_features/dp_dpa_smg_guide.html>
