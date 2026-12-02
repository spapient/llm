# 第四方复核：16（实为 21）项取证 + 共识盲区 + 改造判决

> 唯一事实源为当前工作树源码（HEAD 526d995，仅 docs/ 有改动，src 自三报告以来未变）。三报告与
> `refactor-prompt.md` 附录 A 一律按待验证假设处理。证据级别：【事实】源码直见；【推断】由代码推导、
> 无运行/bench 佐证；【未体现】源码无对应物。**全局口径：凡带锚点的陈述与 §0 脚本计数默认【事实】**，
> 仅对非直见结论显式标【推断】/【未体现】。锚点为仓库相对路径 `路径:起-止`，全部经文末脚本三重校验。
>
> **二次回测（同日晚）**：首次取证后源码有演进（含 shape 模块提升为顶层 `crate::shape`）。§1/§2/§4 保留首次
> 取证快照；**当前状态以 §0.1 二次回测表为准**，表内新锚点按回测时工作树取行号，旧快照锚点失效处已就地标注。

## 0 基线与口径

| 命令（均在 /Users/fei/Documents/llm 实跑） | 输出摘要 | 结论 |
|---|---|---|
| `find src testkit xtask -name '*.rs' \| wc -l` | 81 / 17 / 4，合计 102 | 与报告一致 |
| `wc -l`（物理行） | src 30409 / testkit 5142 / xtask 1088，合计 36639 | 与报告一致 |
| 自写字符级扫描器（Python，处理 `//`、`/* */`、字符串/字符字面量） | NCLOC：src 24700 / testkit 4151 / xtask 690，合计 29541；与 awk 状态机结果逐字节相同 | **NCLOC 定义**：物理行剔除纯空白行与纯注释行（含块注释）后，含≥1 个代码字符的行；行尾注释计代码 |
| 超 800 行文件 `wc -l \| awk '$1>800'` | **9 个**：driver 3096、reference 2388、profile 1947、registry 1783、codec 1414、format/container 1125、format/stream 1022、nn/layers 885、framework 855 | C1 只点名 3–5 个，实测 9 个 |
| `grep placeholder src` | 2 处：src/device/framework.rs:469、src/engine/mod.rs:101 | 均为常量/函数名，非 `todo!` |
| `grep unimplemented\|todo! src` | 0 | 无 panic 占位宏 |
| `grep allow(dead_code) src` | 2 处：src/engine/mod.rs:32、src/cli/cmd.rs:70 | 与报告一致 |
| `cargo fmt --check` / `clippy --workspace --all-targets -- -D warnings` | 退出 0，无输出 | 门禁干净 |
| `cargo test --workspace` | lib 462 通过/6 ignore，bin 12，testkit 95/2 ignore，xtask 32；**合计 601 通过、8 ignore、0 失败** | 全绿 |
| `cargo run -p xtask`（10 个 required 阶段） | 全过；dupes 自报精确重复 10.1%、近似 1.7%（基数 17440 NCLOC） | 三报告均未引用 xtask 自带重复率 |
| `rstest!` 登记点（剔除 macro_rules） | **509**（报告写 507，已过时 +2）；裸 `#[test]` 仅存在于宏定义 src/test.rs:25,39 | 业务代码无裸测试，符合 rstest 约定 |
| `cargo check --features opencl` / `--all-features` | 均退出 0 | 特性矩阵**今天能编译**，但 CI（ci.yml + xtask xtask/src/stage.rs:94 裸 `cargo check --workspace`）从不带 feature，腐化无门禁 |

口径修正：G2 写「src NCLOC -20%（30409→≤24300）」，其分母 30409 是**物理行**而非 NCLOC；真实 NCLOC=24700，
距 24300 仅 400 行余量，按正确口径该目标几乎已触底，不能再用物理行数冒充 NCLOC 设标。【事实】

元问题：附录 A 标题称「16 项」，表内实际编号 A1–A4(4)+B1–B3(3)+C1–C3(3)+D1–D6(6)+E1–E5(5)=**21 行**。
本复核对全部 21 个编号逐一裁决。【事实】

## 0.1 二次回测状态（源码演进后复核，当前口径以此表为准）

| # | 关联条目 | 首次裁决 | 二次回测现状 | 当前锚点 | 证据 |
|---|---|---|---|---|---|
| R1 | 盲1 / 判决#1 capability seam | 擦除 seam 恒 None，TensorCore 候选被误拒 | **已修复**：`Context` 固有 `capability()`，`impl ExecutionContext` 覆写并转发；链路 Context→ExecutionContext→`run_named`→资格谓词贯通；缺能力拒绝与带 TensorCore 命中双向测试守护 | src/context.rs:62-66,75-77；src/registry.rs:304,309,371；src/context.rs:96-102；src/registry.rs:747,767 | 【事实】 |
| R2 | E3 / 判决#8 NaN·Inf 守卫 | codec 无有限性预检，NaN 经饱和 `as i32/u8` 静默归 0 | **已修复**：打包前 `ensure_finite` 预检，非有限直接返不变量错误 | src/dtype/codec.rs:86,477 | 【事实】 |
| R3 | 盲18 / 判决#3 feature CI | 特性代码零门禁，组合腐化失保 | **部分落地**：已增非阻塞观测阶段 `check-all`（`continue-on-error`），注释标明稳定绿后转阻塞；**阻塞门禁仍未卡 feature 组合** | xtask/src/stage.rs:96-103；.github/workflows/ci.yml:54-66 | 【事实】 |
| R4 | 盲7 / 判决#6 fork 计数泄漏 | 不防 dst 覆盖、不防 src==dst | **部分修复**：两类计数泄漏已加防护并返 `InvalidState`；**CoW 写时复制仍未实现，按 P2 标注** | src/engine/paged_kv.rs:96-116（97-100 src==dst，102-105 dst 已存在）；模块头注释 6、95 | 【事实】 |
| R5 | 盲17 / 判决#2 门控清单漂移 | Drop cfg 漏 vulkan/rocm；门控表漏子特性 | **已修复**：Drop cfg 七栈齐（含 vulkan/rocm）；`feature_enabled` 臂与 `KNOWN_GATED_FEATURES` 对账枚举同源覆盖 11 特性；`backends-all` 为聚合组合，刻意不进平台门控表 | src/storage.rs:139-148；src/device/framework.rs:550-566,569-581 | 【事实】 |
| R6 | E1 / 盲3 / 判决#7 eps 接线 | 内核忽略可配 eps，写死 1e-5 | **部分落地**：散落字面量已收口为单一 `DEFAULT_NORM_EPS`；层结构 eps 进 attrs 并经档案解析；**属性→内核接缝透传仍属 P2（类型化缓冲/属性通道未通）** | src/reference.rs:454,1253,1296,1391；src/nn/layers.rs:90,94,579 | 收口【事实】；接缝未通【推断】/P2 |
| R7 | D3 / 盲5 / 盲8 / 盲13 / 判决#9 休眠子系统 | pool/results/stream 零消费 + 文档反向承诺 | **已修复**：三套休眠设施已从 `Context` 撤除（无 pool/results/stream 字段）；storage 文档改为如实标注「复用池属 P2，骨架期不经池中转」；槽位 generation 等随设施一并撤除 | src/context.rs:13-17；src/storage.rs:1-4 | 【事实】 |
| R8 | 盲16 rocm 半接线 | 有 ports 臂、无工厂/装配，能开设备登记不了内核 | **仍成立（P2 空桩）**：rocm 有 probe/driver/firmware/ports 臂；native 桥未接，`host_unregister` 体内空操作桩并显式注释；工厂导出与 pipeline 装配块仍缺 | src/device/driver.rs:431,443-452；src/device/framework.rs:550-566 | 【事实】 |

> 回测未重审的其余条目（A1–A4、B1–B3、C1–C3、D1/D2/D4/D5/D6、E2/E4/E5 等）维持 §1 首次裁决；
> 其物理行号为首次快照口径，源码后续有增长，引用时以符号与当前行号为准。

## 1 复核裁决表

| 编号 | 裁决 | 主锚点（≥2） | 影响面 / 报告错在哪 |
|---|---|---|---|
| A1 执行闭包未闭环 | 成立（限默认构建） | src/device/framework.rs:115-122；src/storage.rs:129-130,197-203；src/graph.rs:293-301；src/engine/mod.rs:167-169 | 默认 `default=[]` 下 NativeHandle.raw=0、Foreign.opaque=0、lowering 标注 P2、Engine 不产 token。**报告偏差**：driver.rs 共 3096 行，含真实 dlopen 类型化 FFI（Bridge src/device/driver.rs:440-456，含 sgemm/hgemm 符号），仅在 feature+外部桥库后可达；「六栈全 NULL」只对默认构建成立，不能说 FFI 不存在 |
| A2 探测/Engine 占位 | 成立 | src/device/framework.rs:200-206；src/engine/mod.rs:32,157-176 | ConfigProbe.probe 恒返空 Vec、Engine 整结构 dead_code、step 空转。**错处**：ConfigProbe 是单元结构体不是「空枚举」；kimi 称「未见公开 step」不准——step 为 pub 且实做了 schedule+KV alloc/free，仅 forward/sample 空心 |
| A3 泛型核心空转 | 成立（且更强） | src/tensor.rs:154-177,206-263；全仓 grep `impl Backend for`=1（src/tensor.rs:291，cfg(test)）、`impl KernelOp<`=1、`impl Forward<`=1（均测试桩） | 生产环境 Backend/KernelOp/Forward 实现数为 **0**，整套 E-typed 泛型栈仅被 cfg(test) 的 CpuBackend/StubOp/StubModule 编译期断言驱动 |
| A4 真机/FFI 冻结 P2 | 成立 | src/device/driver.rs:3029-3064,3079-3095；Cargo.toml `default=[]`；.github/workflows/ci.yml:44-79 | 601 测试全 host；driver 句柄缺符号回退 0（src/device/driver.rs:475-478），真机验证依赖未入仓的 C 桥库，且无 feature CI。属用户既定 P2 冻结边界 |
| B1 多处 cfg 同构 | 成立（数字校正） | src/device/framework.rs:271-305（**7 臂**）；src/pipeline.rs:56-116（**6 块**）；src/device/driver.rs:3034-3061 | ports_for 比 assemble 多 rocm 一臂；每块 `driver.name=="cuda"/...` 字符串比较且硬编码 `gpu(vendor,0)` 单卡（src/pipeline.rs:60,70,80,90,101,113） |
| B2 枚举三处声明/开放枚举未落地 | 部分成立 | src/std/name.rs:19-44,90-114；src/prof/operator.rs:16-52；src/device/device.rs:11-31 | **错处**：名表非「两张手写表」，name_enum!/open_enum! 从单臂同源生成 as_str+from_name+Display；OpKind/LayerKind 的 Custom 开放臂**已落地**（25 固定变体+Custom，报告称 24 少算 1），DeviceKind 按文档刻意封闭。真实残留耦合：变体+宏臂+TOML 三处且无编译期完整性校验 |
| B3 全局单例/无热更 | 成立（范围更大） | src/meta.rs:138-147；src/device/driver.rs:646,706-721；全仓 `fn reload/refresh/reset`=0、无 `env::var` 配置覆写 | OnceLock 进程级静态实为 **11 处**（PATHS、format ARCHIVE/REG、driver ARCHIVE/BRIDGES/CTXS、四后端 LIB/CONTEXT），报告只点 PATHS 一处；均不可重置、测试无法隔离 |
| C1 超大文件 | 成立（低估数量） | 见 §0 九文件实测；src/device/driver.rs:1-3096、src/reference.rs:1-2388 | 超 800 行共 9 个而非 3–5 个。但 container.rs/stream.rs 是内聚的权重格式族（各自模块头注释），拆分收益≠纯行数，需按职责边界而非行数切 |
| C2 巨类/胖接口 | 成立 | src/registry.rs:86-395；src/contract.rs:58-80（Communicator 9 方法）、154-195（KernelRegistry 5 方法） | Dispatcher 同体承担注册/配置/资格过滤/排序/回退/执行；Communicator 把 rank/world 与 7 个集合通信/ P2P 动作压进单 trait，违反 ISP |
| C3 错误类型扁平 | 成立（变体数纠正） | src/std/error.rs:9-39（实 **10** 变体，glm/deepseek 写 9 少算 NotImplemented）、98、100-104；src/registry.rs:382-393 | source() 恒 None 无错误链；io::Error 一律压成 Format 字符串丢失 ErrorKind；补：run_any 多候选失败只保留最后一个错误，前序原因被覆盖 |
| D1 无 buffer 抽象/全物化 | 成立 | src/reference.rs:251-289；src/storage.rs:185-194 | 每内核 read_view 解码进新 Vec、write_view 新建 Vec+from_host；CPU 分配 vec![0;len] 零初始化，align 仅登记不参与分配 |
| D2 matmul 朴素三重循环 | 成立（定位须收敛） | src/reference.rs:302-325 | i-p-j 标量循环、整块 `vec![zero;m*n]`、无 tiling/SIMD/FMA。【推断】这是参考 oracle 非线上热路径（线上 GPU 通路未通），无 bench/分配计数，禁止报倍数 |
| D3 缓存/内存池未接线 | 成立（首次）→ **二次回测已修复 R7** | 旧快照锚点 context.rs pool/results/stream 字段；现 src/context.rs:13-17（设施已撤除，无 pool/results/stream 字段）；src/storage.rs:1-4 | 首次取证为「零消费死代码 + 反向文档」；二次回测：三套设施已从 Context 删除，storage 文档改为如实标注复用池属 P2、骨架期不经池中转，反向承诺不复存在 |
| D4 热路径重复分配/重排 | 部分成立 | src/registry.rs:446-462；src/engine/sampler.rs:96-105,218-233；src/engine/scheduler.rs:99-112；src/shape/shape.rs:19-24 | 每次 run 的 ordered 都 to_vec+sort 无缓存、top-p 全量 sort、调度每步重排、Shape::new 恒 to_vec 均【事实】。但 Engine 当前空转，「热路径」是**未来**路径，无 bench/分配计数，性能影响只能【推断】；top-k 已用 select_nth_unstable（src/engine/sampler.rs:207）非全排序，报告未区分 |
| D5 并发/锁/KV 引用计数 | 部分成立（口径偏移） | src/engine/paged_kv.rs:96-116；src/engine/sampler.rs:65-72 | 成立部分：fork 计数缺陷（防护见 R4）、采样器 Relaxed 非事务 RNG。**错处**：Scheduler/PagedKv/Engine 全是 `&mut self` 单线程，不满足共享并发前提，三报告描述的「数据竞争」不可达；旧 results 表设施已随 R7 撤除，跨克隆可见性论据不复存在 |
| D6 低精转换散落三处 | 大部分不成立 | src/dtype/float.rs:9,41,61（集中位级转换）；src/device/driver.rs:1318,2195 为 `use ...float::{}` 复用；src/dtype/codec.rs:100 调用同一函数 | 位级 f16/bf16/fp8 编解码集中在 float.rs 单模块且带 RNE/次正规/NaN 处理，driver 经 use 复用而非重写。残留仅 src/dtype/dtype.rs:150-167 的 decode 分发表与 codec 分层调用，属消费方不是重复实现 |
| E1 eps 硬编码 | 成立（首次）→ **二次回测部分落地 R6** | src/reference.rs:454,1253,1296,1391；src/nn/layers.rs:90,94,579 | 散落 1e-5 字面量已收口为单一 `DEFAULT_NORM_EPS`；层结构 eps 进 attrs 并经档案解析。**遗留**：属性→内核接缝透传仍属 P2，可配 eps 到不了参考内核（见 R6） |
| E2 f16/bf16 半残 | 部分成立（两处事实错） | src/reference.rs:1510-1514；src/dtype/float.rs:41,61；src/dtype/codec.rs:99-101 | 结论（无端到端低精参考计算）对。**错处**：①f16 不是「转 f32 算完无回写」，HostKernel 在 1513 对非 f32/f64 直接 UnsupportedDtype 拒绝；②`f32_to_f16/f32_to_bf16` **存在**且被 codec 生产调用。真缺口是派发层无 cast 通路，不是原语缺失 |
| E3 数值守卫缺失 | 部分成立（首次）→ **NaN 守卫二次回测已修复 R2** | src/reference.rs:510-519（softmax **有** max 减值）；src/dtype/codec.rs:86,477；src/train/optimizer.rs:265-267 | softmax「无 max 减值」**不成立**（510-515 明确逐行取 max，src/engine/sampler.rs:189 同样有）。NaN/Inf 守卫已由 `ensure_finite` 落地（R2）；残留仅 bias_correction `step as i32`，需 >21 亿步才溢出，实际不可达 |
| E4 容差悬空 | 成立（口径修正） | src/profile.rs:314-367；src/reference.rs:1712,1722,1774；其外部调用仅 src/test.rs:153 与 driver cfg(test) | src 内有**一等 comparator**（非仅 testkit）消费 ToleranceSpec，但无任何生产调用方，运行内核不产出比对统计——「不参与运行时把关」成立，「只在 profile 定义」不准确 |
| E5 量化双轨/测试占比 | 部分成立 | src/dtype/dtype.rs:46-74（27 类型，12 量化）；src/reference.rs:1637-1652（16 参考内核）；509 rstest 实测 | 双轨（format 容器 vs dtype codec）并存【事实】，「二者重复实现」这一指控【未体现】——未取得重复代码锚点，不下冗余定论；测试占比改以实测 509 登记点/29541 NCLOC 为口径 |

## 2 共识盲区（三报告均未提，按 6 维分组）

### 数据流（接缝处精度/布局/能力/名字丢失）
1. **能力画像在擦除 seam 被恒置 None**【首次取证】：trait 默认 `capability()->None`（src/contract.rs:32-34），首次取证时 `impl ExecutionContext for Context` 只覆写 device()，run_named 取到的 ctx.capability() 恒 None，真机上 requires=TensorCore 的厂商内核会被资格谓词误拒。**二次回测：已修复 R1**——`impl ExecutionContext for Context` 现覆写 capability 转发固有方法（src/context.rs:69-78），run_named 在 src/registry.rs:304 取画像、309 入 eligible_named、371 交谓词 matches，缺能力拒绝/带能力命中双测试守护。
2. **未知名字静默降级为 Custom**：open_enum! 的 from_name 对任何未命中名回退 Custom 不报错（src/std/name.rs:103-111），拼写错误要等到下游档案白名单/派发才暴露，错误点与源头远离。报告聚焦枚举扩容，未看名解析语义。
3. **两层 eps 不接线**【首次取证】：src/nn/layers.rs 的可配 eps 到不了参考内核常量（详见 E1）。**二次回测：魔数已收口、接缝仍 P2（R6）**——常量收口于 src/reference.rs:454，层结构 eps 进 attrs（src/nn/layers.rs:90,94）并经档案解析（:579），属性→内核透传通道未通。
4. **量化视图容量按 1B 下限估算**：TensorView::new 用 `scalar_bytes().max(1)` 推算 storage_numel（src/tensor.rs:38-43），子字节打包类型 scalar_bytes=0，越界校验基于字节数而非打包元素数，边界语义偏弱。报告未查视图构造的容量口径。

### 生命周期（持有/drop/缓存有效期/存活依赖）
5. **池/结果表/流队列零消费 + 文档反向承诺**【首次取证】：Context 构造三套设施、全仓外部调用=0，storage 文档却声称由 MemoryPool 管理生命周期。**二次回测：已修复 R7**——设施已从 src/context.rs:13-17 撤除，src/storage.rs:1-4 文档改为如实标注复用池属 P2、骨架期不经池中转。
6. **进程级 OnceLock 负缓存且无失效**：bridge() 把 dlopen 失败的 None 也永久写入（src/device/driver.rs:649-657），ctx() 同样缓存「无设备」None（706-721）；11 处 OnceLock 无 reset，一次瞬时缺库/缺设备在进程内不可恢复。报告只谈「无热更」，未谈失败结果被缓存的毒害。
7. **PagedKv 的 CoW 不存在 + fork 两类泄漏**【首次取证】：模块头承诺写时复制但全文无块复制实现；fork 不防 dst 已存在、不防 src==dst。**二次回测：计数泄漏防护已补（R4）**——src/engine/paged_kv.rs:97-100 拒 src==dst、102-105 拒 dst 已存在，均返 InvalidState；**CoW 仍未实现，按 P2 标注**（模块头注释 6、95）。
8. **MemoryPool 槽位是裸 usize 无代号**【首次取证】：release 可对同槽重复入空闲链，alloc 复用即产生别名「缓冲」，无 generation/double-free 防护。**二次回测：随池设施一并撤除（R7）**，该隐患在骨架期不复存在；P2 重新接线池时须先补 generation 代号。

### 错误路径（吞错/降级/重复包装/失败后状态）
9. **多候选错误被覆盖 + 无 source 链**：run_any 循环只留 last（src/registry.rs:382-393），叠加 src/std/error.rs:98 source 恒 None，redispatch 链条上 N-1 个真实原因全部丢失，排障只能看到最后一候选。
10. **三处静默降级**：feature 已编译但档案名不匹配时 ports() 回退空 Ports 不报错（src/device/driver.rs:3062-3063）；流水并行 comm=None 时 send 被静默跳过（src/pipeline.rs:190-195）；stage.executable 为 None 时克隆空 Executable，forward 静默返回空输出（src/pipeline.rs:186-187）。报告未串起这些「失败也返回 Ok」的点。
11. **锁中毒被吞成 None/0**：src/device/driver.rs:651,710 的 `.lock().ok()?` 在 Mutex 中毒时静默当「无设备」降级；src/graph.rs:207 KindCount 中毒 unwrap_or(0)。panic 后状态不一致被掩盖而非上抛。
12. **VM 失败口径不一致**：kernel 下标越界直接索引 panic（src/graph.rs:352），缺寄存器却返回 Err（347-351）；Goto 标签越界靠 `.get(pc)=None` 安静结束并返回部分输出（371-385）；Call 输出与槽位 zip 数量不符时多余结果被静默丢弃（353）。同一解释器内 panic/Err/静默三种语义并存。

### 并发（锁作用域/Send-Sync 真实约束/可见性）
13. **Context 克隆的共享不对称**【首次取证】：streams/pool 跨克隆共享、results 各自拥有且经 &mut self 写入，跨克隆可见性不一致。**二次回测：随 results/pool/stream 设施撤除而不复存在（R7）**；P2 重建阶段结果表时须先定跨克隆可见性口径。
14. **采样 RNG 非事务且种子固定**：TopPSampler load→异或→store 非原子（src/engine/sampler.rs:65-72，Relaxed），并发 sample 可交错产生相关/重复抽取；Engine::new 恒用 default 种子 0（src/engine/mod.rs:62），多引擎随机流同源。它确为 Send+Sync，共享可编译故风险真实但低。
15. **真正可共享的并发态只有驱动全局与采样器**：Scheduler/PagedKv/Dispatcher 选择路径要么 &mut self 要么只读，报告对这批本不可并发结构泛谈锁风险，反而漏评 src/device/driver.rs:646 BRIDGES 在 dlopen/FFI 期间持 Mutex、host_unregister 在每次 Storage drop 加锁遍历全部桥（662-674）的锁作用域。

### 构建矩阵（feature 组合/门控漂移）
16. **rocm 半接线**【二次回测仍成立，R8】：ports_for / driver ports 有 rocm 臂，feature_enabled 臂齐（src/device/framework.rs:550-566），但 native 桥未接、`host_unregister` 为体内空操作桩（src/device/driver.rs:431,443-452，注释显式标注），工厂导出与 pipeline 装配块仍缺——rocm 能开设备却登记不了内核，属 P2 真机边界。
17. **feature 清单多处漂移**【二次回测已修复 R5】：Storage Drop cfg 七栈已齐（含 vulkan/rocm，src/storage.rs:139-148）；`feature_enabled` 臂与 `KNOWN_GATED_FEATURES` 对账枚举同源覆盖 cuda-cudnn/cuda-nccl/metal-mpsgraph 等 11 特性（src/device/framework.rs:550-566,569-581）；`backends-all` 为聚合组合，刻意不进平台门控表。残留：各栈 ports/工厂/装配仍未由同一清单派生（见盲19）。
18. **特性代码零门禁**【二次回测部分落地 R3】：已增非阻塞观测阶段 `check-all`（`cargo check --workspace --all-features`，xtask/src/stage.rs:96-103）与 CI `check-all` 作业（continue-on-error，.github/workflows/ci.yml:54-66）。**遗留**：作业先观测不阻塞，稳定绿后才转阻塞门禁；逐栈 check 尚未展开。

### 演进成本（改动面/假扩展点）
19. **「加后端只动一处」名不副实**：新增一栈至少要同步 Cargo.toml、framework ports_for+GATED_FEATURES、driver ports+工厂导出、pipeline 装配块、storage Drop cfg 六处，且设备索引被硬编码为 gpu(vendor,0)（pipeline.rs 六处），多卡被冻结。G1 的单点扩展承诺与实际编辑面不符。
20. **参考 oracle 覆盖 16/25**【二次回测数字刷新】：生产工厂表 16 个 ref-* 键（src/reference.rs:1637-1652），OpKind 25 个固定族中 Attention/RoPE/RouteTopK/Quantize/Dequantize/AllReduce/AllGather/ReduceScatter/Broadcast 共 9 族无兜底（Gemv/Gate 较首次已补）；无 OpKind↔工厂完整性编译检查，「参考恒可复算」承诺仍有空洞。
21. **autotune 是死扩展点**【二次回测仍成立】：`autotune_cost` 默认恒 0.0（src/contract.rs:142），仅 registry 排序消费（src/registry.rs:489-490），全仓无生产覆写，ordered 代价排序永远落到注册顺序。同类休眠点 Stream/MemoryPool/results 已随 R7 撤除，仅此死扩展点保留。

## 3 反证：被高估与被低配

**被高估 3 项**
- **D6 转换散落**：float.rs 是带 RNE/次正规/NaN 的单一集中实现，driver 用 `use` 复用（src/device/driver.rs:1318），「三处各写一份」无实据，建议降级为「分层调用」而非重复。
- **D5 数据竞争**：引擎/调度/KV 全 &mut self 单线程、results 零消费，竞争前提不成立；真问题（fork 泄漏、RNG 相关）量级小得多，报告的并发告警系统性偏高。
- **E3 softmax 无 max 减值**：src/reference.rs:510-515 与 src/engine/sampler.rs:189 都明确减最大值，属看错行；该项应仅保留 NaN 守卫与 i32 两个小点。

**被低配 3 项**
- **capability seam 丢失（盲区 1）**：真机 G4 选核的潜在硬阻断——设备有 TensorCore，经 trait 擦除后画像恒 None 被误拒。**二次回测：已修复 R1**，链路与双测试齐备。
- **休眠子系统 + 反向文档（盲区 5）**：MemoryPool/results/stream 零消费且文档反向承诺生命周期已托管。**二次回测：已修复 R7**，设施撤除、文档改正。
- **rocm/门控/CI 漂移（盲区 16-18）**：半接线栈、Drop 漏栈、GATED 漏子特性、feature 无 CI 属同一「多栈清单无单一事实源」问题。**二次回测：门控清单已对齐 R5、feature 观测作业已加 R3（非阻塞）；rocm 空桩 R8 仍属 P2**；清单单点派生（盲19）尚未做。

## 4 改造判决清单（按 阻断度 × 收益 ÷ 风险 排序）

| # | 对象 | 判决 | 目标形态 | 触及文件 | ±行 | 风险 | 前置 |
|---|---|---|---|---|---|---|---|
| 1 | capability 转发（盲1） | ✅已完成（R1） | Context 覆写 trait capability() 转发固有方法，并补「带能力适配器→TensorCore 候选命中」rstest | context.rs、registry.rs 测试 | +15 左右 | 低 | 无 |
| 2 | rocm/门控清单一致性（盲16/17） | ◐部分（R5 清单已对齐；清单单点派生、rocm 接线待做） | 后端栈清单收敛为单一常量（数组+宏），ports/工厂/装配/Drop/GATED 由它派生；缺工厂的 rocm 显式标注未就绪而非半接线 | framework.rs、driver.rs、pipeline.rs、storage.rs | ±60 | 低 | 无 |
| 3 | feature CI 矩阵（盲18） | ◐部分（R3 观测阶段已加、非阻塞；转阻塞待稳定绿） | xtask 增 `check --all-features`（及逐栈 check）非阻塞阶段，先观测后阻塞，不依赖外部 SDK（dlopen 不需真机） | stage.rs、ci.yml | +40 | 低 | libloading 等已在锁文件 |
| 4 | 错误链与多候选留痕（C3/盲9/11） | 改 | FrameError 增可选 `source: Box<FrameError>` 链，run_any 聚合候选错误链；锁中毒改上抛 InvalidState 而非吞 None | error.rs、registry.rs、driver.rs | +80 | 中 | 统一构造入口 |
| 5 | 静默降级显式化（盲10/12） | 改 | ports 空回退、comm 缺失、空 Executable、Goto 越界、Call 槽位不符全部返回 FrameError 而非 Ok/静默 | driver.rs、pipeline.rs、graph.rs | +50 | 中 | 补对应 rstest |
| 6 | PagedKv fork 正确性（盲7） | ◐部分（R4 计数泄漏防护已补；CoW 留 P2） | fork 拒绝 dst 已存在与 src==dst，或先释放旧表；要么实现最小 CoW 要么删除文档 CoW 承诺改纯共享语义 | paged_kv.rs 及其文档 | ±40 | 中 | 定 CoW 是否在 P2 |
| 7 | eps 接线（E1/盲3） | ◐部分（R6 魔数已收口；属性→内核透传留 P2） | 归一化内核从算子 attr 取 eps、缺省回退 1e-5，删除三处散落常量，加「自定义 eps 生效」测试 | reference.rs、layers.rs | ±30 | 低 | 无 |
| 8 | NaN/Inf 守卫（E3） | ✅已完成（R2） | 量化打包前 is_finite 校验返回错误而非饱和归零；bias_correction step 改 u64 幂或饱和处理 | codec.rs、optimizer.rs | +25 | 低 | 无 |
| 9 | 休眠子系统处置（D3/盲5/21） | ◐部分（R7 pool/results/stream 死代码已撤除；池 generation 待 P2 接线补；盲21 autotune_cost 复核仍零覆写、死扩展点保留） | 对 MemoryPool/results/stream/autotune 做「P2 接线」或「删访问器+修 src/storage.rs:2 文档」二选一，禁止保留带反向文档的死代码；池槽位加 generation 再接线 | context.rs、storage.rs | −150 或 +接线 | 中 | 需 P2 范围裁决 |
| 10 | 枚举/TOML 完整性（B2/盲20） | 改 | 加 xtask 档案校验：OpKind 宏臂↔registry.toml↔ref 工厂三方闭包，未知名在装配期硬失败（堵 Custom 静默） | xtask、name 装配处 | +70 | 低 | 无 |
| 11 | select_name 能力口径（盲1 连带） | 改 | select_name 与 run_named 统一 capability 来源（接 ExecutionContext 而非硬塞 None，src/registry.rs:216） | registry.rs | +15 | 低 | 依赖 #1 |
| 12 | Dispatcher 解耦/胖接口拆分（C2） | 改（靠后） | 拆 Registry（登记）/Selector（查询过滤排序）/Runner（redispatch）；Communicator 按集合通信/P2P 分两 trait | registry.rs、contract.rs 及调用方 | ±300 | 高 | #4 错误模型先稳 |
| 13 | 大文件治理（C1） | 不改（本轮） | container/stream 内聚不宜按行切；driver/reference/profile 待 #12 边界清晰后按职责拆，单独立项 | — | — | 高 | #12 |
| 14 | 重复分配/重排（D4） | 不改（本轮） | 当前无可达热路径，按 G3 留待真实 forward 落地后以 bench/分配计数驱动，禁止现在凭推断改 | — | — | — | Engine 闭环（P2） |
| 15 | matmul tiling/SIMD（D2） | 不改 | 参考实现职责是数值 oracle 可复算，性能归厂商栈；加 tiling 会模糊 oracle 可读性且无线上收益 | — | — | — | P2 厂商栈 |
| 16 | 真机 FFI/Engine 闭环/A1-A4 主体 | 不改（P2 冻结） | 属既定 P2 边界，默认构建的占位语义应保留并在文档标注「默认=host oracle」；本轮只修其接缝周边（#1-#11） | — | — | — | 外部桥库/真机 |
| 17 | 低精 cast 通路（E2） | 换方案改（P2） | 原语已备（float.rs），P2 在派发层补 f16/bf16→f32 计算→窄化回写的 cast 内核即可，无需新写转换 | reference.rs 装配 | +120 | 中 | 类型化缓冲 |

排序说明：#1-#3 为低风险高收益且直接服务真机选核与十栈扩张，列最前；#4-#8 为正确性补洞、风险中低；
#9-#11 依赖范围裁决；#12 起为高触碰面或 P2，靠后或不改。所有「±行」为基于现有文件体量的【推断】区间，非实测改动。

## 5 与三份报告的分歧点（仅结论级）

1. **数量性事实分歧**：问题池是 21 项不是 16；rstest 登记 509 不是 507；FrameError 10 变体不是 9；OpKind 25 固定变体不是 24；超 800 行文件 9 个不是 3–5 个。均为脚本自测。
2. **D6 不予采纳「重复实现」结论**：转换集中于 float.rs，他处为复用，证据不支持三报告一致的「三处各写一份」。
3. **E2 两处事实驳回**：f32→f16/bf16 回写函数存在且被 codec 消费；f16 在参考内核是被硬拒绝而非「升 f32 计算」。结论（无端到端低精通路）保留但机理重写。
4. **E3 softmax 驳回**：max 减值真实存在；该项仅 NaN 守卫与 i32 两点成立，且 i32 实际不可达。
5. **D5 并发前提驳回**：相关结构当前不可并发，真实缺陷是 fork 生命周期与采样 RNG，不是数据竞争。
6. **A1 范围收窄**：「全 NULL」仅对 default=[] 成立；feature 后存在真实类型化 FFI（3096 行 driver），报告把「默认不可达」表述成了「FFI 不存在」。
7. **B2 开放枚举已落地、名表非手写**：Custom 臂与名表生成宏均在运行；DeviceKind 封闭是文档化决策而非缺陷。
8. **新增根因级判断**：capability seam 恒 None（盲1）、休眠子系统配反向文档（盲5）、多栈清单无单一事实源（盲16-18）是三报告共同漏掉、且对 G4/G1 更具阻断性的问题。**二次回测**：前两项已修复（R1/R7），清单对齐与观测作业部分缓解（R5/R3），rocm 接线与清单单点派生仍待做（R8/盲19）。

**本轮不打分**：性能维度无 bench/分配计数、多项属 P2 冻结边界，无法逐项指认与上轮（8.5/8.7/7.5/6.0/7.7）分数差值对应的具体改动，按硬性规则第 5 条放弃打分，不以无锚点印象凑分。

---

## 文末自检

**1）锚点机器校验（可复跑）**
- 正文独立扫描：正则抽取全文 `路径:行(-行)` 锚点（.rs/.yml，含本回核表自身）逐条回查文件存在与行界，结果 **125 处出现 / 91 个唯一锚点 / `invalid=0`**。
- 符号级校验：§0.1 二次回测的 27 个新锚点逐条做「文件存在 + 起≤止≤行数 + 区间命中所述符号」三重判定，`PASS=27 FAIL=0`。
- 旧快照锚点：§1/§2 首次取证锚点仅做存在/行界校验；源码此后有演进，个别符号行号已漂移，结论以符号与 §0.1 新锚点为准，不把漂移行号当作精确证据。

**2）抽 10 条二次回测锚点回核（附实测命中行，均已符号校验）**

| 锚点 | 文件总行数 | 命中行实测内容（摘） |
|---|---|---|
| src/context.rs:62-66 | 103 | `pub fn capability(&self) -> Option<Capability> {` |
| src/context.rs:69-78 | 103 | `impl ExecutionContext for Context {` |
| src/registry.rs:304 | 789 | `let capability = ctx.capability();` |
| src/registry.rs:371 | 789 | `.is_none_or(\|e\| e.matches(dtype, layout, shape, capability))` |
| src/dtype/codec.rs:86 | 1440 | `fn ensure_finite(values: &[f32], dtype: DType) -> Result<()> {` |
| xtask/src/stage.rs:96-103 | 335 | `Stage::cargo(`（check-all，`--all-features` 非阻塞阶段） |
| src/engine/paged_kv.rs:96-116 | 218 | `pub fn fork(&mut self, src: u64, dst: u64) -> Result<()> {` |
| src/storage.rs:139-148 | 481 | `#[cfg(any(`（七栈 Drop cfg，含 vulkan/rocm） |
| src/device/framework.rs:550-566 | 938 | `feature_enabled` 匹配臂（11 特性同源枚举） |
| src/reference.rs:454 | 2502 | `pub(crate) const DEFAULT_NORM_EPS: f64 = 1e-5;` |

**3）证据/数字/断言语义检查**
- 证据级别：按文首全局口径，带锚点与脚本计数默认【事实】；性能影响、±行数、未来热路径、P2 接缝未通等不可直见结论显式标【推断】/P2；E5「重复实现」指控标【未体现】。性能类无 bench/分配计数支撑，全文无「提升 X 倍」类预测。
- 数字来源：§0 为首次取证快照口径；§0.1 回测状态、锚点与 16/25 工厂数等为本轮回源码实测，未引用三报告。未在 §0.1 重审的条目维持 §1 首次裁决，其物理行号为快照口径。
- 无锚点断言：结论性判断均挂锚点或注明脚本实测；未使用「架构清晰/设计良好」类无锚点褒义评语（该词仅出现在本句禁用声明中）。
- 体量：全文 ≤400 行（行数以交付时 `wc -l` 为准），无导语/总结套话；本轮按硬性规则第 5 条不打分（理由见 §5 末）。
