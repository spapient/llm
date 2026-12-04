# 模块模式蓝图：重构前的边界判定与模式分配

- 日期：2026-12-04
- 依据：`docs/audit/2026-12-04-p0-survey.md` + 本轮档案/装载链取证
- 原则：**先判定“是不是问题”，再选模式**。被保护的结构不许为了降 LOC 而改动；只有证据成立的结构负债才进批次。

---

## §1 非问题保护清单（重构中不得当作负债删除）

| # | 项 | 证据 | 为什么不是问题 |
|---|---|---|---|
| N1 | `reference.rs` 4,770 行生产代码 | 逐算子 fwd/grad 实现 | 数值 oracle，是全仓对拍的金标准；公式本体不能合并成“一个通用函数” |
| N2 | 测试占比 37.6%（23.3k code） | src 内测试 + testkit | 安全证据网；只允许收敛表内重复用例，不许压测试数量与覆盖 |
| N3 | marker 族 trait：`Zero/One/Numeric/Arithmetic/Comparable/Float` | `src/std/scalar.rs` | 类型类契约，单实现是设计形态，不是薄壳 |
| N4 | 生产段 60 处 `unsafe` | 全在 device 桥 FFI 边界 | 跨语言边界的必要封装；收敛方向是减边界宽度，不是消 unsafe |
| N5 | 每栈 6 处 `cfg(feature)` | cuda/musa/opencl/vulkan/sycl | 已由档案驱动，不是 match 笛卡尔积 |
| N6 | `FrameError` 单一出口 | `src/std/error.rs` | Q2 要求；负债在 462 行映射分派，不在枚举本身 |
| N7 | 预留契约：`KernelOp`、`LayerCore`、`BackendTensorLike`、`TilePrimitiveKernel` | 仅文档/关联类型引用 | 规划轨的前向契约，无消费者是阶段性事实，按路线图落地后再评估 |
| N8 | 4 个设计性空档案 | §2 | 装载链未接线，空是当前设计状态，不是“漏填” |
| N9 | `Forward` 的 stub 实现 | `src/tensor/tensor.rs:196` | 测试桩，保留；审计曾因口径缺陷误判为零实现（§3） |

---

## §2 档案接线状态（12 已接线 / 4 孤儿）

装载事实源：`src/meta.rs` `ArchivePaths`。

### 已接线（缺字段才会制造代码分支，可回填）

| 档案 | 段 | 状态 | 备注 |
|---|---|---|---|
| `device/{device,framework,operators,registry,driver,firmware}.toml` | 七栈能力/内核/驱动/固件 | 已填 | 后续回填走档案，不回代码写 match |
| `format.toml` | 魔数/版本/对齐/命名 | 已填 | 三格式差异继续进档案 |
| `weight.toml` | 分片/适配/账本 | 已填 | 适配规则未全量接仓内档案，列 P2 |
| `profile.toml` | `[precision]/[parallel]/[quant]/[engine]` | 已填 | **引擎预算在此**，`EngineConfig` 由该段装配 |
| `llm.toml` | 顶层覆写段 | 仅注释，无业务段 | 有意留空：缺段即保留基线，不是漏填 |
| `nn/nn.toml` | `[model]` + 1 条 `[[layer]]` | 稀疏 | 层蓝图待回填；回填前装配链不能读 |
| `nn/module.toml` | 族登记 | 已填 | — |
| `testkit/*` | 门禁/夹具/快照 | 已填 | 测试基座配置化完成 |

### 孤儿档案（不接 loader，填了也是死文件）

| 文件 | 判定 | 处置 |
|---|---|---|
| `.cargo/engine.toml` | `ArchivePaths` 未声明；引擎预算已在 `profile.toml [engine]` 段 | **不要新建**；否则与 profile 段双份事实（S3）。引擎配置随 profile 段走 |
| `.cargo/tensor.toml` | 无 `TensorConfig` 结构、无装载引用 | 留空；需要张量布局/精度默认值时先定结构再接 loader |
| `.cargo/tile/tile.toml` | `src/tile/config.rs` 注释明示“三层合并与 lowering 回退属 P2，本层不接文件装载” | 留空，按路线图接 |
| `.cargo/tile/dsl.toml` | 同上；IR 绑定名/形参/语句留 IR 内 | 留空，按路线图接 |

**结论：当前没有“填了空档案就能减代码”的可执行项。** 代码减量来自 §4 的结构收敛；档案回填是能力装配轮的事，顺序不能反。

---

## §3 审计口径修正（P0 清单的两处误报）

1. **trait 实现数口径**：采集器用 `impl <泛型> Trait for` 形态计数，漏掉 `impl Trait<Args> for X`（泛型参数挂在 trait 名后）。`Forward` 实际有 `StubModule` 实现；N9 已列入保护。P1 修采集器正则，重跑 R 值与单实现清单，再决定哪些 trait 可内联。
2. **职责混杂 78 文件**：启发式几乎命中所有文件，不可作负债依据；P1 改为“按变化原因打标签”的手工口径。

---

## §4 模块模式蓝图

模式只在“证据成立”时引入；每个模块先列**保留项**，再列目标模式与动作。

| 模块 | 现状（行/文件） | 目标模式 | 落地动作 | 预期减量 | 风险 | 保留项 |
|---|---|---|---|---:|---|---|
| `device/` | 7,429 / 6，`driver.rs` 3,586 | **Strategy + Adapter + Registry 表** | 七槽（probe/handle/firmware/alloc/upload/download/gemm）抽象为一张 ABI 表；每栈只填符号名与错误码映射；trait 留一处 | −1,790（乙档） | 高：七栈真机对拍全绿才可合并 | FFI 边界 unsafe 不拆；栈特有特性不进通用 trait |
| `nn/` | 6,188 / 10 | **Composite + Builder + Visitor** | 层树走 Composite；spec→assembly 走 Builder；参数/梯度遍历走 Visitor；不新增平行层抽象 | −480 | 中 | `Layer` 擦除契约；Mamba 状态递归 |
| `reference.rs` | 6,190 单文件 | **元算子模板（Template Method）+ 算子表** | 四类元算子（一元/二元/归约/矩阵）公式模板；每算子只填参数；50 个 `_typed` 壳宏化 | −2,170 含 typed −520 | **高**：数值 oracle，逐算子对拍容差内才可并 | 数学公式本体（N1）；反传公式不通用化 |
| `format/` | 4,858 / 5 | **Repository + Strategy(codec) + 共享布局** | 三格式共享 header 解析/tensor-table/dtype-map；格式差异进 Strategy 档案 | −930 | 中 | 自有 L2MF 格式的安全/自描述语义 |
| `train/` | 4,647 / 9 | **Strategy（优化器/损失/调度）+ Observer（GradNode）** | 优化器/损失/调度策略表；GradNode 反传保持 Observer 不换递归 | −560 | 中 | autodiff 图根与保存输入视图现状 |
| `weight/` | 4,374 / 9 | **Builder 链（CoR）+ Repository** | lazy→remote→adapter→naming 四段链式；命名规则进档案 | 并入档案回填 | 中 | 分片/账本/ Merkle 完整性 |
| `cli/` | 3,887 / 8 | **Command + Dispatcher 表** | 9 命令登记为表项（名/参数/处理器/档案）；输出与错误统一 | −790 | 低 | transport 回路的双格式入口 |
| `dtype/` | 2,396 / 4 | **Value Object + Strategy(codec) + 声明宏** | 变体声明宏化；编解码策略表；算法本体保留 | 并入 dtype 宏化 | 低 | 量化编解码精度语义 |
| `engine/` | 2,324 / 8 | **Facade + Pipeline Stage + State 机** | engine 门面编排各 Stage；请求生命周期 State；采样/调度 Strategy | 随装配轮 | 中 | SSM 状态通道与 KV 几何未判定前不预埋 Transformer 概念 |
| `compress/` | 1,670 / 6 | **Strategy + Chain** | 编解码策略表；并行参数档案化 | 并入档案 | 低 | 块量化分组不变量 |
| `tile/` | 1,157 / 5 | **Builder + Interpreter** | IR 语句 Builder；lowering/档案属 P2 | P2 | 低 | 档案不先填（N8） |
| `prof/` | 1,042 / 5 | **Registry + Port** | 能力表；契约 Port；不新增平行抽象 | 0 | 低 | 预留契约（N7） |
| `tensor/shape/storage` | 801 / 622 / 959 | **Value Object + View** | 只收敛同构视图构造 | 小 | 低 | 视图共享内存语义 |
| `api/` | 499 / 6 | **Port/Contract**（已在用） | 维持依赖倒置，不反向接线 | 0 | — | 契约边界不动 |
| `data/` | 477 / 4 | **Iterator + Repository** | 批次迭代器；数据集仓储 | 小 | 低 | 稀疏/远程读取口径 |
| `alloc/` | 332 / 3 | **Allocator Strategy** | 池策略表；不混业务 | 小 | 低 | 池回收语义 |
| `std/` | 5,088 / 16 | **Leaf Utility（不硬套模式）** | 按叶子工具拆分；json/sha2/zip/crc 是否换 crate 单独立政策决策 | −1,990（仅破例档） | 中：零依赖政策 | 不允许为套模式在叶子层加 trait |
| `profile.rs` | 1,103 | **拆三族：Portrait / Archive / Train** | 中立画像 / 档案聚合 / 训练配置分 struct；合并/resolve 链随装配轮改造 | 结构负债 | 中高 | 传参链波及面已评估（D126） |

### 明确不引入的模式

- 不在 std 叶子层加 Strategy/Visitor（没有第二实现，引入即负债）。
- 不为 nn 建“抽象层之上的抽象层”：Composite 只做树组织，不做二次调度。
- 不用宏折叠掩盖重复（F10 假复用）；宏只用于声明与壳展开，不藏算法分支。

---

## §5 批次顺序（每轮 diff ≤400 行，对拍全绿才保留）

| 批次 | 内容 | 预期 ΔL | 前置条件 |
|---|---|---:|---|
| P1-0 | 修采集器：impl 泛型形态计数、职责混杂口径 | 0 | 本轮即可 |
| P1-1 | `_typed` 50 个 → 单宏展开 + 逐算子对拍 | −520 | 无 |
| P1-2 | `storage.rs` RwLock 5 处 → PoisonError map_err | −20 | 无 |
| P1-3 | `header` 973 行 / `magic_matches` 840 行表驱动 | −800 | 三格式样本 0 差异 |
| P1-4 | 双份事实：后端名/精度名两族 schema 生成 | −700 | 生成物幂等 |
| P1-5 | 单实现 trait 复核后内联 14（marker 族保留） | −700 | P1-0 口径修正完成 |
| P2-6 | cli 命令表化 | −790 | 无 |
| P2-7 | device 七栈 ABI 表合一 | −1,790 | 七栈真机窗口 |
| P3-8 | reference 元算子模板 | −2,170 | P1-1 完成、对拍基线固化 |

预算对齐 P0：甲档 −3.3k（P1-1～P1-5）；乙档 −10.0k（含 P2-6/7、P3-8）；丙档另计依赖政策与测试表驱动。

---

## §6 证伪条件（任一触发即回滚该轮）

- 任一算子对拍超容差；七栈少任一栈真机绿。
- 用例数 / 覆盖率下降；clippy 出新增 warning。
- 抽象引入后实现数或消费点 <2（C4 准入失败）。
- 生成物不可复现、档案 diff 非空。
- 触及 §1 保护清单中的项。

---

## §7 批次回填与后蓝图轮次（实测，2026-12-04）

§5 批次的逐项结论以 `docs/refactor-log.tsv` 为准（P1-0～P3-8 全部闭环）。reference 模块在 P3-8 之后的四轮收口：

| 轮次 | 内容 | reference.rs 行数 | 提交 |
|---|---|---|---|
| P3-8 前 | 手写实现基线 | 7,162 | — |
| R91 P3-8a | 反传元模板 `ref_grad!`：27 个 adjoint → 配置行 | 6,572 | `f4982bf` |
| R93 P3-9 | 前向元模板 `ref_kernel!`：31 个前向内核 → 配置行，删除 `ref_binary!` / `ref_unary!` / `unary_activation!` 三族 | 6,025 | `a1ac0cc` `2cceb40` |
| R94 P3-9b | 算子成对编排（纯移动）：71 条目 → 32 个算子组 | 6,007 | `803e8f2` |
| R95 P3-9c | `HostScalar` 契约上提（默认方法）+ `top_k` / `split_bounds` 助手 | 5,946 | `9cdf42b` |

合计 −1,216 行（−17.0%）；手写 `impl ReferenceKernel` 25→3、`fn run_typed<E` 26→4。P3-8 预算 −2,170，实测为其 56%：预算按“全部同形外壳”估算，差额是复核后保留的手写项——量化 / FP8 矩阵乘（dtype 特化、覆写 `name()`）、Embedding / RoPE 反传（公式本体不通用化，§1 N1），不计为负债。

reference 之后按候选表逐模块推进（模式见 §4）：

| 轮次 | 模块 | 内容 | 行数 | 提交 |
|---|---|---|---|---|
| R96 P4-1 | `train/loss.rs` | 损失门面解析收敛：域名单一事实源（`LossKind::domain()`）、回归 / 散度叶子只解析一次、配置逐项断言；`unreachable!` 4→0 | 1,344→1,304（生产代码行 737→688） | `812f002` |
| R97 P4-2 | `prof/module.rs` | 契约对齐：`collect_parameters` 梯度槽置空、`import_grads` 跳过冻结参数、形状对账助手；骨架折叠经证伪否决 | 354→391（生产代码行 151→147，测试 +31） | `b327519` |
| R98 P4-3 | `train/optimizer.rs` | 配置面收敛：`require(ok, owner, field, rule)` 顺序断言、快照共用捕获 `capture(kind, state, into)`、键并集由两族白名单派生；NaN 超参改拒绝 | 925→932（生产代码行 523→481，测试 +44） | `75ae73c` |
| R99 P4-4 | `nn/spec.rs` `profile.rs` | 否定式数值校验放行 NaN 的全仓巡检收口（3 处改正向判定，非 NaN 行为逐位不变） | 判定各一行（+2 行注释） | `5a1d2aa` |
| R100 P4-5 | `meta.rs` `std/toml.rs` `profile.rs` 等 8 文件 | 路径契约归一（四个装载入口 `impl AsRef<Path>`，20 处调用方变通清零）+ 基线覆写口径上提 `meta::overlay_table`；修 `llm.toml` 他属段打断画像装配 | 8 文件生产代码行 4111→4053（Δ−58，测试 +6 例） | `1c1a1d4` |
| R101 P4-6 | `nn/assembly.rs` | 层蓝图构造收敛：8 个 `*_spec` 构造函数的 10 字段 `LayerSpec` 字面量折到 `layer_spec(kind, name, attrs, params, children)`，`inputs` / `outputs` / `op_chain` 三个恒定字段只在构造函数出现一次；补一条全树契约用例锁住恒定字段（变异检查暴露的既有覆盖缺口） | 生产代码行 493→449（Δ−44，测试 +1 例） | `17b526e` |
| R102 P4-7 | `std/reduce.rs` 等 5 文件 | 主机 f32 归约族合并：`argmax` ×2（`train/metric.rs` / `engine/sampler.rs`）与 `softmax` ×2（`engine/sampler.rs` / `train/loss.rs`）上提到 std 纯叶子模块 `std::reduce`，调用方只留各自的错误口径；数值配方逐位沿用，4016 组语料位级对拍 16,062 条一致 | 生产代码行 935→923（Δ−12，测试 +3 例） | `6d46f2a` |

`train/loss.rs`：近重复质量 252→153（同文件近重复对 9→6）。教训：首版按“规则表 + 分类解析帧”落地只减 8 行——规则表被 rustfmt 展开成 5 行一块，解析帧的结构体 + impl + 签名开销抵消了它去掉的重复；按分段实测重写后才 −40。对拍 4,249 条里 150 条差异全部是 NaN 口径修复，对应基线三处真缺陷：NaN 超参静默通过校验、NaN 温度下 `js_div` 返回 0.0 / `kl_div` 返回 NaN、`huber_grad` 对 NaN delta panic。剩余 6 对是门面 fwd / grad 骨架与“前向求和 vs 反传逐元素写入”的叶子（返回类型不同，帧化无净收益），计为保留项。

`prof/module.rs`：近重复质量 122→27。三个遍历方法（`import_grads` / `import_tensors` / `load`）同形是树遍历骨架的自然形状，折成“带上下文的树折叠 + 闭包”净收益约 0 行且多一层间接，按 F8 否决，计为保留项（与 §4 对 `prof/` 的“预期减量 0、不新增平行抽象”一致）。测绘发现两处文档承诺与实现不符并按文档改实现：汇集参数集时带入层实例旧梯度（反传累加会叠加到已有梯度，手工训练环会跨步重复计梯）、`import_grads` 未保护冻结参数的梯度槽。两个模块的共同结论：先按 §1 判定是不是问题——真缺陷往往在“文档承诺 vs 实现”的缝里，而不在近重复分数高的地方。

`train/optimizer.rs`：近重复质量 100→23。又一处同类缺陷：`validate` 用否定式比较（`<= 0` / `< 0`），`lr` / `eps` / `weight_decay` 为 NaN 时静默通过——与 R96 的 loss 同根，改成正向谓词后 NaN 自然被拒。该模式随后全仓巡检收口（R99）：生产段正则扫出 52 条否定式数值比较候选，逐条定性后仅 `nn/spec.rs` 的 eps 与 `profile.rs` 的两处浮点超参属此类，均已改正向判定；`scheduler.rs` 的区间 `contains` 本就拒 NaN。此后新增配置校验的约定：浮点超参一律写正向谓词（`x > 0.0` / 区间 `contains` / `is_nan() || …`），不写 `!(x > 0.0)` 与裸否定式 `x <= 0.0`——前者触发 clippy `neg_cmp_op_on_partial_ord`，后者放行 NaN。三项“不是问题”的定性同样入档：`step` 内 `run_one` 的多行调用是 rustfmt `call_width` 的排版结果，为格式造壳助手无净收益；全仓 20 个 `from_table` 仅 4 处严格同质，声明宏收益不抵宏体量；SGD 动量首步 / AMSGrad 的 vmax 取最大时机与 PyTorch 的细微差异属公式本体（N1），不在重构范围，列 P2 欠账。rustfmt 教训（第二次）：规则表数组里超过 `call_width`（60 列）的元组会被拆成 5 行，顺序断言 + 短局部名才落得住。

`meta.rs` / `std/toml.rs` 等 8 文件（R100）：跨文件 `load_shipped` 只是表症，根因在装载原语的入参类型——`load_table(path: &str)` 逼出 20 处调用方变通（`to_str` 非 UTF-8 守卫 13、`to_string_lossy` 5、`unwrap_or_default` 1、同目录跳过 1），三种写法各抄一遍。四个装载入口统一为 `impl AsRef<Path>` 后变通清零，对 `&str` 调用方源码兼容；`meta::overlay_table(base, overlay, section)` 成为“基线 + `llm.toml` 同名段覆写”的唯一口径。预期外的收获：随仓 `llm.toml` 没有任何段，两处覆写分支是死分支；而一旦按 `serve.toml` / `tokenizer.toml` 头注释的说明写入 `[serve]` / `[tokenizer]`，`ProfileConfig::load_shipped` 即报 `llm archive: unknown key`——画像层对整张 `llm.toml` 根表做白名单，与文档承诺的覆写功能互斥。修法是画像层叠加前剔除他属段（`profile.toml` 仍严格，拼写漂移照旧拒绝）。两条新约定：①装载入口的路径入参一律 `AsRef<Path>`，调用方不得为“路径转字符串”写守卫；②`llm.toml` 是多档案共用根表，新增他属段时在 `profile.rs` 的 `LLM_FOREIGN_SECTIONS` 登记（漏登记会在装配期大声报错，不会静默）。否决：给 `apply_profile_layer` 加白名单参数（16 个调用点 14 个在测试里）；给 `ArchivePaths` 挂 section 选择器 trait（2 个使用者，F8）。方法教训：隔离副本必须按当前 HEAD 重建——旧副本残留 2 个已消失的文件，其上采集的快照多出约 1,200 行；变异检查的锚点没跟上 rustfmt 重排时断言会拦住，此时其后跑出的“通过”是未变异结果，作废重做。

`nn/assembly.rs`（R101）：候选表上的“下一批”`cli/wire.rs` 取证后否决——两份 `decode(26)` 的公共骨架（`split_head` / `line_tokens` / `decode_payload` / 消费字节数）早已是助手，剩下的同形是解析器的自然形状：首行解析实质不同，纸面折成 `decode_head(bytes, start)` 是 52→48+10 行、净约 −4 且多一层间接。连带项 `transport.rs` 三个 DTO 的编解码（约 86 行）引 `Wire` trait + 8 个原语 impl 后净约 0；`autodiff` 的 `record` 对折 push 助手净 −1；`basic.rs` 的 Embedding 前向对 32 行里约一半是 trait 方法签名（rustfmt 每参一行），普通函数助手净 +4，方法片段宏净 −27 但撞 F10——四项按“无净收益不推”与“不用宏折叠掩盖重复”否决并带数字入档。榜单之外另有两类真重复：一类是主机 f32 归约族（见候选表，R102 已闭环），另一类就是本轮落地的层蓝图构造——8 个构造函数各抄一遍 10 字段字面量，其中 `inputs` / `outputs` / `op_chain` 三个字段 8 处取值全同，是“单一事实源”问题而非近重复分数问题。`layer_spec(kind, name, attrs, params, children)` 落地后每个构造函数只剩自己的差异（3–4 行），全树字段值经隔离副本对拍不变（四组架构的 Debug dump 规范化后逐字节一致：115 节点 / 8 族 / 156 参数规格）。预期外的收获：变异检查把 `inputs` 改成 2 时 1,161 个用例全绿——`LayerSpec::validate` 对 `inputs` / `outputs` 只查非零，全仓对这两个字段的生产读取点仅此一处，“`stack_spec` 产物全树单入单出、`op_chain` 为空”从未被用例锁定；补一条契约用例后该变异被抓到（其余变异 children 清空 / name 置空 / params 丢弃 / outputs 2 分别被 10 / 15 / 16 / 1 例抓到）。新约定：单入单出族的层蓝图条目一律经 `layer_spec` 构造，不在各族构造函数里手写 `LayerSpec` 字面量。方法教训三则：①含 `HashMap` 的结构，其 Debug 文本带随机迭代序，逐字节比对不是稳定 oracle，须规范化（按条目排序）并自检（打乱后结果不变）后才能当等价证据；②变异本身要先确认已写入且能编译，编译不过的变异结果作废；③近重复扫描的相似度阈值会漏掉“操作序列相同、变量名不同”的重复（`softmax` 两份），也会报出“同形但属于自然形状”的伪候选（`decode` 对）——榜单只用来定位，是不是问题仍按 §1 判定。更正（R102）：本段“隔离副本对拍”当时因两个副本共用 `CARGO_TARGET_DIR` 而无效——post 副本运行的是 pre 的二进制，属于自己比自己；已在 R102 用单目录两阶段重做，结论不变，证据以 R102 段为准。

`std/reduce.rs`（R102）：主机 f32 序列的 `argmax`（`train/metric.rs`、`engine/sampler.rs`）与 `softmax`（`engine/sampler.rs`、`train/loss.rs`）是同一数值配方的四份复制件——`argmax` 函数体逐字相同，`softmax` 两份因变量名不同未被扫描器报出（R98 教训的又一例）。落点是 std 纯叶子模块：`std` 是最底层叶子，`train` / `engine` 单向依赖，不产生环；不做泛型（元素类型只有 f32 一种，抽象后实现数 <2）；`reference.rs` 的泛型张量 `softmax`（形状与 NaN 口径不同）、`device/driver.rs` 的后端内核（N1）、采样器测试区的 oracle（N2，只把一行文档注释改指向新位置）都不并入。调用方只留各自的错误口径：`metric` 保留 `expect` 与不变量注释，`sampler` 保留同名薄包装（`None → InvalidState`，5 个调用点不动），`loss` 的 4 个裸名调用点不动。净减只有 −12 行（生产代码行 935→923）：删的是四份 9–14 行的小定义，调用方胶水必须保留——本轮的收益是定义点 4→2、数值配方不再各自漂移，行数不是它的度量。行为证据：4016 组确定性语料（16 组特殊输入 + 4000 组随机）上，pre 三处定义与合并实现位级比对 16,062 条全部一致，空输入口径各自保留（`metric` panic / `sampler` Err / `reduce` 返回 `None` 交调用方处置）。契约用例 3 条（`reduce` 两条 + 采样器包装一条），变异 13 个抓住 10。新约定：主机 f32 序列的 `argmax` / `softmax` 一律用 `std::reduce`，不在各模块留本地副本。方法教训四则：①隔离副本不得共用 `CARGO_TARGET_DIR`——cargo 指纹记录的是首个副本的路径与 mtime，后一个副本会被判为 fresh 并直接复用前一个副本的测试二进制（`cargo test --no-run` 显示两者可执行文件同一路径）；可靠做法是单目录、分阶段顺序执行，每阶段用 `-- --list` 的阶段独有测试名断言二进制身份，并确认第二阶段发生重编译。②取证数据流要丢弃 stdout：测试器的通过进度点“.”会落进合并后的数据行（本轮误报 2 处差异）；读取器须断言各来源条数与下标连续、数据中不含进度点，比对器另做篡改自检。③位级钉死要押在能区分实现的输入上，且只用不依赖 libm 舍入的输出（下溢零、次正规尾、`exp(0) = 1`）：首版押在 `[-100, 0, 100]` 上抓不住“最大值初值 −inf 改 0”（该输入最大值为正），换到 `[-1e30, -inf]` 才抓住；`[-1, -2, -0.5]` 这类依赖 `expf` 末位的结果不钉，否则 macOS / glibc / UCRT 的 1 ulp 差异会在真机造成假红。④变异检查反过来暴露契约输入过短：所有输入长度 ≤3 时，“丢掉下标 3”的变异全量 1,164 条无一抓到，补一条 5 元素输入后抓住。存活的 3 个变异如实入档：`sum <= 0.0` 分支除空输入外不可达（`exp` 非负、最大值处差值为 0），原样保留自既有实现以保持纯合并；除法改乘倒数、求和逆序只改末位舍入。审计 D 指标不反映这类去重（四份小定义在扫描口径之外，pre / post 同为 2,182）；`A.traits.*_names` 的名单顺序是 HashMap 迭代序噪声，比对须按集合。

### 下一批候选（蓝图后取证：近重复扫描 + 同名定义点普查）

| 候选 | 近重复分 | 形态 | 状态 |
|---|---:|---|---|
| `cli/transport.rs` ↔ `engine/tokenizer.rs` | 54→36 | 跨文件 `load_shipped`（0.94） | 已闭环 R100（跨文件对消失，根因修在 `load_table` 签名；`transport.rs` 余 36 为 `decode` 对） |
| `cli/wire.rs` | 52 | `decode(26)` ×2（0.74）；连带 `transport.rs` DTO 编解码约 86 行 | 否决（R101 取证）：公共骨架已是助手、首行解析实质不同，折 `decode_head` 净≈−4 且多一层间接（F8）；DTO 编解码引 `Wire` trait 净≈0（F8） |
| `nn/assembly.rs` | 24 | `rmsnorm_spec ~ embedding_spec`（0.88） | 已闭环 R101（8 份 `LayerSpec` 字面量 → `layer_spec` 构造函数，生产代码行 Δ−44） |
| `nn/basic.rs` / `train/autodiff.rs` | 20 / 20 | `forward_one_tracked` ×2（0.92）、`record ~ record_leaf`（0.76） | 否决（R101 取证）：前者一半是 trait 方法签名，普通助手净 +4、方法片段宏撞 F10；后者 push 助手净 −1（F8） |
| 主机 f32 归约族：`train/metric.rs` ↔ `engine/sampler.rs` 的 `argmax`；`train/loss.rs` ↔ `engine/sampler.rs` 的 `softmax` | 11（`softmax` 两份因变量名不同未被扫描器报出） | `argmax` 函数体逐字相同（0.81）；`softmax` 操作序列一致 | 已闭环 R102（四份定义 → `std::reduce` 单一事实源，定义点 4→2，生产代码行 Δ−12；`reference.rs` 泛型版、后端内核（N1）、测试 oracle（N2）未并入） |
| `device/registry.rs` | 198 | `from_table` ×4（0.89–0.92，各 11 行） | 否决（R103 取证，F8）：骨架已由 `reject_unknown` / `validate_meta` / `table_array` / `parse_X` 收敛，剩余 6 行是每类型最小胶水；trait 化 ≈ +1、闭包自由函数 ≈ +7、宏撞 F10 |
| `device/driver.rs` / `profile.rs` / `dtype/codec.rs` | 70 / — / 78 | 同构度高 | 并发会话活跃区，暂避（`device/driver.rs` 现被 resident-kernel 线在途修改） |
| `format/container.rs` / `storage.rs` | 105 / 67 | — | **下一批**（复测边界：两者近期无提交、无在途改动；接手前再以 `git status` / `git log` 确认）。`storage.rs` 的 `from_host_f32 ~ from_host_u16`（0.95）纸面净≈0，需另找 `format/container.rs` 的具体对 |
| `testkit/gate.rs` | 26 | `load` ×2（0.97，各 12 行） | 纸面净≈0（初判 F8，未逐对取证）：`load` 可做成 trait 默认方法，但 `resolved()` 的 `OnceLock` 缓存放不进泛型默认方法 |
| `train/optimizer.rs` | 23 | `from_table` ×2（0.82，各 11–12 行） | 纸面净≈0（初判 F8）：与 R96 / R98 已否决的规则表解析帧同类 |
| 同名定义点普查（`read_f32` ×5 等） | — | 三种语义（张量视图 / 字节块 / 权重条目）+ 一处与 `test.rs` 夹具逐字相同的测试副本 | 非同族，不动（N2）；`xtask/audit.rs` 报出的 0.99 是扫描器函数跨度重叠的伪影 |

候选排序只反映“同形证据强度”；落每批前须先按 §1 判定是不是问题（公式本体、测试桩、marker trait、FFI 不动）。
