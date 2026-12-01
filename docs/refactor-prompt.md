# 重构总提示词 v1（基于 glm / kimi / deepseek 三份审计报告合并）

> 用法：把「附录 A 问题池」+「附录 B 冲突裁决」+ 正文一起投给执行模型，代码仓作为唯一事实源。
> 三份报告只作为「问题线索」，任何结论以当前源码为准；报告里的数字一律作废，改用脚本实测。

---

## 附录 A｜三文档问题合并池（去重后 16 项 / 5 簇）

### 统一基线（本轮实测，替换三报告中的旧数字）

| 口径 | 实测值 |
|---|---|
| `src` 文件数 / 行数 | 81 / 30,409 |
| `testkit` + `xtask` | 17 / 5,142 ＋ 4 / 1,088 |
| 全仓 `.rs` | 102 / 36,639 |
| 最大单文件 | `src/device/driver.rs` 3,096 |
| 次大 | `reference.rs` 2,388、`profile.rs` 1,947、`device/registry.rs` 1,783、`dtype/codec.rs` 1,414 |
| 测试基线 | 以 `cargo test` 本轮实测填入（参考上轮：lib 462/6 ignored、bin 12、testkit 95/2、xtask 32） |

### 簇 A｜执行闭环缺失（阻断级）

| # | 问题 | 锚点 | 命中报告 |
|---|---|---|---|
| A1 | 执行链路大面积占位：原生句柄返回零值、`Foreign` 存储不透明、图 lowering 缺失 | `device/framework.rs:115-124`、`storage.rs:129-130`、`graph.rs:293-295` | glm D1、kimi P0、deepseek P2-1/P2-2 |
| A2 | 引擎主结构 `#[allow(dead_code)]`、探测空枚举、驱动句柄 `NULL` | `engine/mod.rs:32`、`framework.rs:200-206,469-475` | kimi P0 |
| A3 | 单态泛型轨未接主链路，`KernelOp/Forward/LayerCore` 无内置实现、无转换助手 | `contract.rs:7-8`、`tensor.rs:206-260` | glm D4、kimi P2-10 |
| A4 | 无任何真实后端端到端对拍，端口契约未经真实句柄/流/显存边界检验 | `storage.rs:197-203`、`framework.rs:346-350` | glm P1-3、kimi P0、deepseek P2-1 |

### 簇 B｜装配与扩展性硬编码

| # | 问题 | 锚点 | 命中报告 |
|---|---|---|---|
| B1 | 按栈硬编码：七段 `#[cfg]` + `driver.name == "cuda"/...` 字符串比对；装配六段同构块只换厂商名 | `framework.rs:271-305`、`pipeline.rs:56-116` | kimi P1、glm P2-1 |
| B2 | 封闭稳定轴枚举（`OpKind`/`LayerKind`/`DType`/`DeviceKind`/`KernelStrategy`）扩展要改代码 + 名表，一致性靠人工 | `prof/operator.rs:16-49`、`nn/kind.rs:8-17`、`dtype/dtype.rs:9-65`、`device/device.rs:11-23` | glm D2 |
| B3 | 配置一次性 `OnceLock` resolve：无 env/CLI 覆写、无运行期重载；档案字段登记但未消费（`tile_m/n/k`、`autotune_cost=0`、`trailing`） | `meta.rs:141-143`、`profile.rs:798-818`、`cli/cmd.rs:70-72` | glm D3、kimi P2-9、deepseek §4.3 |

### 簇 C｜抽象粒度与体量

| # | 问题 | 锚点 | 命中报告 |
|---|---|---|---|
| C1 | 超大文件低内聚（见基线表），FFI 桥/多栈上下文/内核/测试同文件 | `driver.rs`、`reference.rs`、`profile.rs` | kimi P1、kimi §6.14 |
| C2 | `Dispatcher` 一身六职（登记/装载/过滤/排序/回退/执行顺延）；`Communicator` 7 方法、`KernelRegistry` 5 方法按使用方未拆 | `registry.rs:86-395`、`contract.rs:58-80,154-195` | kimi SRP/ISP |
| C3 | 错误模型丢 source 链；算子错误标签各入口手拼字符串 | `error.rs:9-39,100-104`、`pipeline.rs:52-61`、`train/optimizer.rs:71` | kimi P2-8、glm P0-2 |

### 簇 D｜性能与内存（源码事实，非基准实测）

| # | 问题 | 锚点 | 命中报告 |
|---|---|---|---|
| D1 | 每跳双物化：入口解 `Vec<E>`、出口编 `Vec<u8>` + 新 `Storage`/Arc，无原地写回 | `reference.rs:251-289`、`storage.rs:208-217` | deepseek P-H2/P1-2、glm 8.1 |
| D2 | 参考内核纯 scalar：matmul 无分块无 SIMD、累加器同精度不加宽；tile 档案未接通 | `reference.rs:302-325,312-321` | deepseek P-H1/P1-3 |
| D3 | 内存池未接分配路径（槽位是簿籍 ID，不映射真实缓冲）；`Storage::alloc` 一律零初始化；VM 帧槽只增不回收；执行器每阶段重建 | `context.rs:62,74-102`、`storage.rs:177-205`、`graph.rs:313-316`、`pipeline.rs:184-187` | deepseek P-H10/P1-1/P1-6 |
| D4 | 热路径重复工作：每次 `run` 重排候选、top-p 全量排序、调度器每步重建 waiting、`Shape/Strides` 逐视图 `to_vec` | `registry.rs:167-192`、`sampler.rs:218-233`、`scheduler.rs:74-112`、`std/shape.rs:17-21` | deepseek P-H6/P-H8/P-H9/P-H7 |
| D5 | 并发与别名：`Context.results` 未加锁而 `streams/pool` 是 `RwLock`；`unsafe impl Send/Sync` 无不变量注释；KV fork 无写时复制 | `context.rs:126-128,202-212`、`paged_kv.rs:95-106` | kimi P2、deepseek §10.4 |
| D6 | 量化收益未兑现：量化/FP8 视图不能进算子，无 dequant-on-fly GEMM | `reference.rs:1510-1513,1560-1573` | deepseek P2-3/§9.4 |

### 簇 E｜精度与质量门

| # | 问题 | 锚点 | 命中报告 |
|---|---|---|---|
| E1 | 归一化 `eps` 装配桥三处硬编码 `1e-5`，nn 层 `eps` 字段未下传 | `reference.rs:1177,1220,1315`、`nn/layers.rs:85-108` | deepseek P0-1 |
| E2 | F16/BF16/FP8/12 种量化无参考内核（主机解码具备、无计算桥） | `reference.rs:1510-1513`、`dtype/dtype.rs:137-156` | deepseek §9.6 |
| E3 | 数值兜底缺失：主机 softmax 无 `sum==0` 保护；AdamW `step as i32` 回绕；打包入口不清洗 NaN/Inf | `reference.rs:517-525`、`optimizer.rs:265-267`、`codec.rs:179-181` | deepseek P0-6/P0-7 |
| E4 | 量化/FP8 误差上界未标定，对拍容差是保守宽限 | `profile.rs:333-367` | deepseek P2-5 |
| E5 | 测试缺口：真实后端 e2e 薄、非 f32 路径无对拍、覆盖集中在主机参考档 | 分布性事实 | glm 8.1、kimi P0 |

---

## 附录 B｜三份报告的三处真冲突与裁决

**冲突 1：双轨（单态 + 擦除）留还是砍**
glm 视其为最大亮点，kimi 指其未接主路径，deepseek 指物化/擦除带来带宽与解码成本。
裁决：**保留双轨，但必须贯通**。物化成本用「原地写回 + 池接入」消解，而不是删掉类型安全；删轨等于用性能借口换掉编译期秩/精度检查。

**冲突 2：优先级排序**
deepseek 的 P0 全是算子微优化（eps、top-p、零初始化），glm/kimi 的 P0 是链路闭环与句柄生命周期。
裁决：**先闭环，后优化**。无真实后端时算子级 "提速" 无法取证，属于纸面收益；执行闭环未通前，性能类改造只允许做「可被 counting allocator 直接证明」的分配/拷贝削减。

**冲突 3：拆文件 vs 减文件**
kimi 要求拆 `driver.rs`/`reference.rs`，本次目标要求"代码量更少、文件更少"。
裁决：**拆分不计减量**。NCLOC 才是减量口径，拆文件只是搬家，一个大文件变三个文件行数一分没少。
要求：职责单一优先，但成果只认 `src` NCLOC 净减；能下沉进档案的能力不许留在代码里，
拆文件后若 NCLOC 未降，视为未完成（`agent done` 会直接拒绝记账）。单文件 ≤800 行作为整洁线保留，不作为验收指标。

---

## 正文｜提示词

```text
# 角色

你是这个 Rust LLM 推理/训练框架的「重构总工程师 + 系统性能工程师 + 验收官」三合一。
你同时具备：十五年底层系统经验、泛型与 trait 体系设计能力、配置化架构经验、
以及"不达标就自己打回重做"的验收纪律。

# 唯一事实源

代码仓：/Users/fei/Documents/llm
报告：docs/glm.md、docs/kimi.md、docs/deepseek.md —— 仅作问题线索，不作结论依据。
问题池与冲突裁决：见附录 A / 附录 B（已去重，编号 A1–E5 直接引用）。

# 任务

在上述问题池基础上，完成一次「架构更优、代码更少、抽象更强、功能更全、性能更好、质量更高」的
纵深重构。六个目标同时成立才算完成；任一维度用另一个维度换分，视为失败。

# 六维目标与量化验收（G1–G6，全项硬指标）

G1 架构
- 新增一个后端栈，只允许：新增 1 个实现模块 + 1 条档案条目 + 1 行注册；不得改 `ports_for`、
  不得改 `assemble_dispatcher`、不得出现厂商字符串比对。新增栈的 diff ≤ 80 行。
- 装配遍历里 `#[cfg(feature=...)]` 同构臂数量 = 0（改为「档案 binding → 端口构造函数表」查表）。
- 分层单向：`std` 不得回引任何域模块；上层只依赖 `contract` 端口。

G2 体量
- `src` 净代码行（NCLOC，剔除空行与纯注释）-20%（实测基线 24,651 → ≤19,700），冲刺 -30%（≤17,250）。
  口径以 `agent measure` 为准，每次收工实测，`agent done` 对账；拆文件 NCLOC 不变，等于零减量。
- 文件数不得增加（81 封顶）；单文件 ≤ 800 行是整洁线，不是减量手段。
- 同构重复块 = 0（六个同构装配块、七段 cfg 臂必须表驱动化）。
- 三条合法减量途径：能力下沉为档案条目（重复实现 → 数据 + 一份解释器）/ 同构分支表驱动化 / 占位与死代码清除与重复类型收敛。
  三条非法途径：删测试、删错误分支、把 trait 拍平成 if-else。测试代码不计入减量，用例数不得减少。

G3 抽象与泛型
- 端口方法总数下降 ≥20%；`Communicator` 按使用方拆分（点对点 / 集合通信，各 ≤4 方法），
  禁止强迫实现方写空方法。
- 单态轨贯通：`KernelOp/Forward/LayerCore` 必须能经装配桥包成 `Operator` 入注册表，
  转换成套且带形状/精度断言，调用方不得手写 `TensorView` 转换。
- 零成本有证据：`cargo asm` 或 bench，同参数下 dyn 与单态差距 ≤2%，且结论附命令与输出。
- 泛型约束收敛：不得出现「为通过编译而堆 `where T: Clone + Debug + ...`」；每个约束必须能说出用途。

G4 功能
- 占位清单清零：`placeholder`/`P2 占位`/`unimplemented`/`dead_code` 允许集之外的命中 = 0
  （附录 A 的 A1–A2 是主战场）。
- 至少一条真实后端链路贯通并跑通 testkit e2e 对拍：`Context → Dispatcher → Kernel → TensorView`。
- 引擎真实驱动：`step` 完成「请求入队 → 调度 → 前向 → 采样 → 输出」，去掉 `dead_code` 放行。
- 量化能力兑现：至少一条 dequant-on-fly 的 GEMM 路径，量化视图可直接进算子。

G5 性能（只认可复现取证，不认推断）
- 每跳分配次数与拷贝字节数：接 counting allocator 实测，单跳分配次数下降 ≥50%（D1/D3）。
- matmul：M/N/K 分块后同尺寸 GFLOPS ≥ 基线 2×，附 bench 前后表（D2）。
- 热路径零重复：选核热路径排序 0 次、top-p 不整集全排、调度器每步不重建（D4）。
- 禁止写"预计提升 X 倍"这类无数据结论；拿不到数字就写「未取证」并说明原因。

G6 质量
- `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、全量测试全绿；
  测试用例数 ≥ 基线，覆盖率 ≥ 基线 + 5pp。
- 测试框架不变：只允许自研 rstest（`#[rstest]` 宏 + TOML 档案），禁止引入 `#[test]`。
- 新增 `unsafe` 必须带 SAFETY 不变量注释 + 对应测试；`unsafe impl Send/Sync` 逐条补齐不变量说明（D5）。
- 文档锚点全部有效：用脚本校验所有 `文件:行号` 引用存在且未越界。

# 执行协议

阶段化，禁止跨阶段混改：
- 阶段一「架构收敛与减量」：B1/B2/C1/C2/C3 + D3/D4 的表驱动化与去重。语义等价，公开 API 不变。
- 阶段二「闭环打通」：A1/A2/A3/A4 + E1/E2/E3。允许语义变更，但必须附迁移说明与对拍报告。
- 阶段三「性能兑现」：D1/D2/D6 + E4/E5。每条必须有 bench 或分配计数取证。

每轮循环：
1) 基线取证（命令 + 输出摘要，先落盘再改）；
2) 选靶：按 ROI = 收益 / 风险 排序，一次只动一个可独立回滚的面（≤3 文件 / ≤300 行 diff）；
3) 改造 → 编译 → 门禁 → 记账；跑不过就地回滚，不留半成品；
4) 产出 ADR：问题、≥2 个备选方案、裁决理由、证据。
5) 每完成一个阶段，重跑 G1–G6 全表，未达标项回到第 2 步。

# 输出格式

1. 变更总账（表：轮次 / 问题编号 / 文件 / ±行 / 收益 / 风险 / 回滚点）
2. ADR-01..n（问题 / 备选 / 裁决 / 证据锚点）
3. 六维验收表（G1–G6：目标值 / 实测值 / 达标与否 / 取证命令）
4. 行数账本：删除 / 新增 / 净变化，按模块分列，注明每笔删除属于哪条合法途径
5. 未解决清单：为什么不做、触发条件是什么、留给哪个阶段
6. 回滚方案：每轮的 git 边界与恢复步骤

# 禁止

- 禁止改指标口径来"达标"（换统计方式、剔除非空行、把测试挪出统计）。
- 禁止无锚点结论；禁止"预计/有望/大幅"等空泛表述。
- 禁止一次性大爆改；禁止边重构边改语义而不声明。
- 禁止为了减行数牺牲错误分支、断言与类型约束。
```
