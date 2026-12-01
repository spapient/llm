# 第四方复核：16（实为 21）项取证 + 共识盲区 + 改造判决

> 唯一事实源为当前工作树源码（HEAD 526d995，仅 docs/ 有改动，src 自三报告以来未变）。三报告与
> `refactor-prompt.md` 附录 A 一律按待验证假设处理。证据级别：【事实】源码直见；【推断】由代码推导、
> 无运行/bench 佐证；【未体现】源码无对应物。**全局口径：凡带锚点的陈述与 §0 脚本计数默认【事实】**，
> 仅对非直见结论显式标【推断】/【未体现】。锚点为仓库相对路径 `路径:起-止`，全部经文末脚本三重校验。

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
| D3 缓存/内存池未接线 | 成立（实为完全死代码） | src/context.rs:62,74-112,121-129,197-213；全仓 grep `.pool()/.stream()/store_result/take_result` 外部调用=**0**；src/storage.rs:2 | 比报告更强：MemoryPool/results/StreamQueue 随每个 Context 构造但**零生产消费方**，Storage 根本不经池；src/storage.rs:2 文档却声称「分配复用释放由 MemoryPool 管理」，文档与实现相反 |
| D4 热路径重复分配/重排 | 部分成立 | src/registry.rs:446-462；src/engine/sampler.rs:96-105,218-233；src/engine/scheduler.rs:99-112；src/std/shape.rs:17-21 | 每次 run 的 ordered 都 to_vec+sort 无缓存、top-p 全量 sort、调度每步重排、Shape::new 恒 to_vec 均【事实】。但 Engine 当前空转，「热路径」是**未来**路径，无 bench/分配计数，性能影响只能【推断】；top-k 已用 select_nth_unstable（src/engine/sampler.rs:207）非全排序，报告未区分 |
| D5 并发/锁/KV 引用计数 | 部分成立（口径偏移） | src/engine/paged_kv.rs:95-120；src/engine/sampler.rs:65-72；src/context.rs:121-129 | 成立部分：fork 计数缺陷、采样器 Relaxed 非事务 RNG。**错处**：Scheduler/PagedKv/Engine 全是 `&mut self` 单线程、results 是 per-instance `&mut self` HashMap 且零消费，根本不满足共享并发前提，三报告描述的「数据竞争」在当前代码不可达 |
| D6 低精转换散落三处 | 大部分不成立 | src/dtype/float.rs:9,41,61（集中位级转换）；src/device/driver.rs:1318,2195 为 `use ...float::{}` 复用；src/dtype/codec.rs:100 调用同一函数 | 位级 f16/bf16/fp8 编解码集中在 float.rs 单模块且带 RNE/次正规/NaN 处理，driver 经 use 复用而非重写。残留仅 src/dtype/dtype.rs:150-167 的 decode 分发表与 codec 分层调用，属消费方不是重复实现 |
| E1 eps 硬编码 | 成立（细化为接缝问题） | src/reference.rs:1177,1220,1315（恒 1e-5）；src/nn/layers.rs:85-101（eps 可配字段+attr） | 层结构 eps 可经构造器配置，但唯一活的参考内核忽略它另写常量 1e-5——可配值在接缝处被静默丢弃，比单纯「魔数」更严重 |
| E2 f16/bf16 半残 | 部分成立（两处事实错） | src/reference.rs:1510-1514；src/dtype/float.rs:41,61；src/dtype/codec.rs:99-101 | 结论（无端到端低精参考计算）对。**错处**：①f16 不是「转 f32 算完无回写」，HostKernel 在 1513 对非 f32/f64 直接 UnsupportedDtype 拒绝；②`f32_to_f16/f32_to_bf16` **存在**且被 codec 生产调用。真缺口是派发层无 cast 通路，不是原语缺失 |
| E3 数值守卫缺失 | 部分成立 | src/reference.rs:510-519（softmax **有** max 减值）；src/dtype/codec.rs:86-88,179-181；src/train/optimizer.rs:265-267 | softmax「无 max 减值」**不成立**（510-515 明确逐行取 max，src/engine/sampler.rs:189 同样有）。成立：codec 无 is_finite 守卫，NaN 经饱和 `as i32` 静默归 0；bias_correction `step as i32` 真实但需 >21 亿步才溢出，实际不可达 |
| E4 容差悬空 | 成立（口径修正） | src/profile.rs:314-367；src/reference.rs:1712,1722,1774；其外部调用仅 src/test.rs:153 与 driver cfg(test) | src 内有**一等 comparator**（非仅 testkit）消费 ToleranceSpec，但无任何生产调用方，运行内核不产出比对统计——「不参与运行时把关」成立，「只在 profile 定义」不准确 |
| E5 量化双轨/测试占比 | 部分成立 | src/dtype/dtype.rs:46-74（27 类型，12 量化）；src/reference.rs:1560-1573（仅 14 参考内核）；509 rstest 实测 | 双轨（format 容器 vs dtype codec）并存【事实】，「二者重复实现」这一指控【未体现】——未取得重复代码锚点，不下冗余定论；测试占比改以实测 509 登记点/29541 NCLOC 为口径 |

## 2 共识盲区（三报告均未提，按 6 维分组）

### 数据流（接缝处精度/布局/能力/名字丢失）
1. **能力画像在擦除 seam 被恒置 None**：trait 默认 `capability()->None`（src/contract.rs:32-34），`impl ExecutionContext for Context`（src/context.rs:215-219）只覆写 device()，故 run_named 取到的 ctx.capability() 恒 None（src/registry.rs:300），真机上 requires=TensorCore 的厂商内核会被资格谓词误拒（src/registry.rs:364-368）。三报告把 None 当环境现状，未点破是 Context 漏转发的根因。
2. **未知名字静默降级为 Custom**：open_enum! 的 from_name 对任何未命中名回退 Custom 不报错（src/std/name.rs:103-111），拼写错误要等到下游档案白名单/派发才暴露，错误点与源头远离。报告聚焦枚举扩容，未看名解析语义。
3. **两层 eps 不接线**：src/nn/layers.rs:90-101 的可配 eps 到不了 src/reference.rs:1177 的硬编码常量（详见 E1）。报告只批魔数，没识别「配置被忽略」这一数据流断裂。
4. **量化视图容量按 1B 下限估算**：TensorView::new 用 `scalar_bytes().max(1)` 推算 storage_numel（src/tensor.rs:38-43），子字节打包类型 scalar_bytes=0，越界校验基于字节数而非打包元素数，边界语义偏弱。报告未查视图构造的容量口径。

### 生命周期（持有/drop/缓存有效期/存活依赖）
5. **池/结果表/流队列零消费 + 文档反向承诺**：src/context.rs:121-129 构造三套设施，全仓外部调用=0；src/storage.rs:2 文档却声称由 MemoryPool 管理生命周期。报告把它当「未优化」，实为休眠死代码加误导文档。
6. **进程级 OnceLock 负缓存且无失效**：bridge() 把 dlopen 失败的 None 也永久写入（src/device/driver.rs:649-657），ctx() 同样缓存「无设备」None（706-721）；11 处 OnceLock 无 reset，一次瞬时缺库/缺设备在进程内不可恢复。报告只谈「无热更」，未谈失败结果被缓存的毒害。
7. **PagedKv 的 CoW 不存在 + fork 两类泄漏**：模块头承诺写时复制（src/engine/paged_kv.rs:5-6）但全文无任何块复制实现；fork 不防 dst 已存在（insert 覆盖致旧块 rc 不漏减，104）、不防 src==dst（rc 虚增块永不归还，95-106）。报告仅提重复 fork 计数，漏覆盖泄漏与空头承诺。
8. **MemoryPool 槽位是裸 usize 无代号**：release 可对同槽重复入空闲链（src/context.rs:97-102），alloc 复用即产生别名「缓冲」，无 generation/double-free 防护；当前零消费故未爆，接线即成雷。

### 错误路径（吞错/降级/重复包装/失败后状态）
9. **多候选错误被覆盖 + 无 source 链**：run_any 循环只留 last（src/registry.rs:382-393），叠加 src/std/error.rs:98 source 恒 None，redispatch 链条上 N-1 个真实原因全部丢失，排障只能看到最后一候选。
10. **三处静默降级**：feature 已编译但档案名不匹配时 ports() 回退空 Ports 不报错（src/device/driver.rs:3062-3063）；流水并行 comm=None 时 send 被静默跳过（src/pipeline.rs:190-195）；stage.executable 为 None 时克隆空 Executable，forward 静默返回空输出（src/pipeline.rs:186-187）。报告未串起这些「失败也返回 Ok」的点。
11. **锁中毒被吞成 None/0**：src/device/driver.rs:651,710 的 `.lock().ok()?` 在 Mutex 中毒时静默当「无设备」降级；src/graph.rs:207 KindCount 中毒 unwrap_or(0)。panic 后状态不一致被掩盖而非上抛。
12. **VM 失败口径不一致**：kernel 下标越界直接索引 panic（src/graph.rs:352），缺寄存器却返回 Err（347-351）；Goto 标签越界靠 `.get(pc)=None` 安静结束并返回部分输出（371-385）；Call 输出与槽位 zip 数量不符时多余结果被静默丢弃（353）。同一解释器内 panic/Err/静默三种语义并存。

### 并发（锁作用域/Send-Sync 真实约束/可见性）
13. **Context 克隆的共享不对称**：derive Clone（src/context.rs:121），streams/pool 是 Arc<RwLock> 跨克隆共享，results 却是各自拥有的 HashMap（128）且经 &mut self 写入（202）——一个克隆写入的阶段结果对另一个克隆不可见。报告谈「竞争」，真问题是跨克隆可见性不一致（且当前零消费）。
14. **采样 RNG 非事务且种子固定**：TopPSampler load→异或→store 非原子（src/engine/sampler.rs:65-72，Relaxed），并发 sample 可交错产生相关/重复抽取；Engine::new 恒用 default 种子 0（src/engine/mod.rs:62），多引擎随机流同源。它确为 Send+Sync，共享可编译故风险真实但低。
15. **真正可共享的并发态只有驱动全局与采样器**：Scheduler/PagedKv/Dispatcher 选择路径要么 &mut self 要么只读，报告对这批本不可并发结构泛谈锁风险，反而漏评 src/device/driver.rs:646 BRIDGES 在 dlopen/FFI 期间持 Mutex、host_unregister 在每次 Storage drop 加锁遍历全部桥（662-674）的锁作用域。

### 构建矩阵（feature 组合/门控漂移）
16. **rocm 半接线**：ports_for 有 rocm 臂（src/device/framework.rs:285-289）、driver::ports 有 rocm 分派（src/device/driver.rs:3050-3053），但工厂导出列表 3066-3077 无 rocm_factory、pipeline 六个装配块也无 rocm——rocm 能开设备却永远登记不了内核。
17. **feature 清单多处漂移**：Storage 的 host_unregister Drop cfg 只含 metal/sycl/cuda/musa/opencl，漏 vulkan/rocm（src/storage.rs:133-139）；framework GATED_FEATURES（496-505）漏 Cargo.toml 实有的 metal-mpsgraph、cuda-cudnn、cuda-nccl、backends-all。门控集合与特性集合无单一事实源。
18. **特性代码零门禁**：七个后端模块（src/device/driver.rs:1167-2990）cfg 门控，xtask/CI 全程 default=[]（xtask/src/stage.rs:94、.github/workflows/ci.yml:44-79）。实测今天 --all-features 可编译【事实】，但无任何作业防其未来腐化，组合爆炸处于失保状态。

### 演进成本（改动面/假扩展点）
19. **「加后端只动一处」名不副实**：新增一栈至少要同步 Cargo.toml、framework ports_for+GATED_FEATURES、driver ports+工厂导出、pipeline 装配块、storage Drop cfg 六处，且设备索引被硬编码为 gpu(vendor,0)（pipeline.rs 六处），多卡被冻结。G1 的单点扩展承诺与实际编辑面不符。
20. **参考 oracle 覆盖 14/25**：工厂仅 14 个 ref-* 键（src/reference.rs:1560-1573），OpKind 25 个固定族中 Gemv/Attention/RoPE/Gate/RouteTopK/Quant/Dequant/4 个通信族共 11 族无兜底，src/pipeline.rs:39-42 文档承诺的「参考恒可复算」存在空洞，且无 OpKind↔工厂完整性编译检查。
21. **autotune 是死扩展点**：Kernel::autotune_cost 默认恒 0.0（src/contract.rs:132-134），全仓零覆写（grep 仅 1 处即定义），ordered 的代价排序永远落到注册顺序，cost 维度为装饰；同类休眠点还有 Stream trait、MemoryPool、results。

## 3 反证：被高估与被低配

**被高估 3 项**
- **D6 转换散落**：float.rs 是带 RNE/次正规/NaN 的单一集中实现，driver 用 `use` 复用（src/device/driver.rs:1318），「三处各写一份」无实据，建议降级为「分层调用」而非重复。
- **D5 数据竞争**：引擎/调度/KV 全 &mut self 单线程、results 零消费，竞争前提不成立；真问题（fork 泄漏、RNG 相关）量级小得多，报告的并发告警系统性偏高。
- **E3 softmax 无 max 减值**：src/reference.rs:510-515 与 src/engine/sampler.rs:189 都明确减最大值，属看错行；该项应仅保留 NaN 守卫与 i32 两个小点。

**被低配 3 项**
- **capability seam 丢失（盲区 1）**：这是真机 G4 选核的潜在硬阻断——设备明明有 TensorCore，经 trait 擦除后画像恒 None 而被误拒；三报告都把 None 当理所当然，未追到 Context 漏覆写。
- **休眠子系统 + 反向文档（盲区 5）**：D3 仅称「未接线」，实测 MemoryPool/results/stream 零消费且 src/storage.rs:2 文档说谎，误导后续开发者以为生命周期已托管，风险高于「待优化」。
- **rocm/门控/CI 漂移（盲区 16-18）**：半接线栈、Drop 漏栈、GATED 漏子特性、feature 无 CI 是同一「多栈清单无单一事实源」问题，当前靠人肉对齐，是十栈扩张前必须先堵的结构性漏洞。

## 4 改造判决清单（按 阻断度 × 收益 ÷ 风险 排序）

| # | 对象 | 判决 | 目标形态 | 触及文件 | ±行 | 风险 | 前置 |
|---|---|---|---|---|---|---|---|
| 1 | capability 转发（盲1） | 改 | Context 覆写 trait capability() 转发固有方法，并补「带能力适配器→TensorCore 候选命中」rstest | context.rs、registry.rs 测试 | +15 左右 | 低 | 无 |
| 2 | rocm/门控清单一致性（盲16/17） | 改 | 后端栈清单收敛为单一常量（数组+宏），ports/工厂/装配/Drop/GATED 由它派生；缺工厂的 rocm 显式标注未就绪而非半接线 | framework.rs、driver.rs、pipeline.rs、storage.rs | ±60 | 低 | 无 |
| 3 | feature CI 矩阵（盲18） | 换方案改 | xtask 增 `check --all-features`（及逐栈 check）非阻塞阶段，先观测后阻塞，不依赖外部 SDK（dlopen 不需真机） | stage.rs、ci.yml | +40 | 低 | libloading 等已在锁文件 |
| 4 | 错误链与多候选留痕（C3/盲9/11） | 改 | FrameError 增可选 `source: Box<FrameError>` 链，run_any 聚合候选错误链；锁中毒改上抛 InvalidState 而非吞 None | error.rs、registry.rs、driver.rs | +80 | 中 | 统一构造入口 |
| 5 | 静默降级显式化（盲10/12） | 改 | ports 空回退、comm 缺失、空 Executable、Goto 越界、Call 槽位不符全部返回 FrameError 而非 Ok/静默 | driver.rs、pipeline.rs、graph.rs | +50 | 中 | 补对应 rstest |
| 6 | PagedKv fork 正确性（盲7） | 改 | fork 拒绝 dst 已存在与 src==dst，或先释放旧表；要么实现最小 CoW 要么删除文档 CoW 承诺改纯共享语义 | paged_kv.rs 及其文档 | ±40 | 中 | 定 CoW 是否在 P2 |
| 7 | eps 接线（E1/盲3） | 改 | 归一化内核从算子 attr 取 eps、缺省回退 1e-5，删除三处散落常量，加「自定义 eps 生效」测试 | reference.rs、layers.rs | ±30 | 低 | 无 |
| 8 | NaN/Inf 守卫（E3） | 改 | 量化打包前 is_finite 校验返回错误而非饱和归零；bias_correction step 改 u64 幂或饱和处理 | codec.rs、optimizer.rs | +25 | 低 | 无 |
| 9 | 休眠子系统处置（D3/盲5/21） | 换方案改 | 对 MemoryPool/results/stream/autotune 做「P2 接线」或「删访问器+修 src/storage.rs:2 文档」二选一，禁止保留带反向文档的死代码；池槽位加 generation 再接线 | context.rs、storage.rs | −150 或 +接线 | 中 | 需 P2 范围裁决 |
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
8. **新增根因级判断**：capability seam 恒 None（盲1）、休眠子系统配反向文档（盲5）、多栈清单无单一事实源（盲16-18）是三报告共同漏掉、且对 G4/G1 更具阻断性的问题。

**本轮不打分**：性能维度无 bench/分配计数、多项属 P2 冻结边界，无法逐项指认与上轮（8.5/8.7/7.5/6.0/7.7）分数差值对应的具体改动，按硬性规则第 5 条放弃打分，不以无锚点印象凑分。

---

## 文末自检

**1）锚点双重机器校验（可复跑）**
- 符号级校验：`/tmp/anchor_check/validate2.py` 对 105 个锚点逐条做「文件存在 + 起≤止≤文件行数 + 区间内命中所述符号」三重判定，结果 `TOTAL=105 PASS=105 FAIL=0`。
- 正文独立扫描：对本文全文正则抽取全部 `路径:行(-行)` 锚点（含 .rs/.yml，含本回核表自身），不依赖手工清单逐条回查文件存在与行界，结果 115 处出现 / 93 个唯一锚点 / `invalid=0`。

**2）随机抽 10 锚点回核（random.seed=20261202，附实际命中行）**

| 锚点 | 文件总行数 | 命中行实测内容（摘） |
|---|---|---|
| src/context.rs:62 | 258 | `pub const PLACEHOLDER_CAP: usize = usize::MAX / 4;` |
| src/dtype/float.rs:61 | 332 | `pub fn f32_to_f16(value: f32) -> u16 {` |
| src/pipeline.rs:60 | 230 | `DeviceId::gpu(Vendor::new("apple"), 0),`（硬编码 :0 坐实） |
| src/device/framework.rs:200-206 | 855 | `struct ConfigProbe;`（单元结构体非枚举） |
| src/engine/paged_kv.rs:109-120 | 190 | `pub fn free(&mut self, req: u64)` |
| src/engine/mod.rs:32 | 185 | `#[allow(dead_code)]` |
| src/reference.rs:302-325 | 2388 | `pub(crate) fn matmul<E: HostScalar>(...)` 三重循环 |
| src/contract.rs:154-195 | 195 | `pub trait KernelRegistry: Send + Sync` |
| src/reference.rs:1510-1514 | 2388 | L1513 `other => Err(UnsupportedDtype(...))`（f16 硬拒绝坐实） |
| src/pipeline.rs:56-116 | 230 | L56 `#[cfg(all(feature="metal-mps", ...))]`（六块起点） |

**3）证据/数字/断言语义检查**
- 证据级别：按文首全局口径，带锚点与脚本计数默认【事实】；性能影响、±行数、未来热路径等不可直见结论均显式标【推断】；E5「重复实现」指控标【未体现】。性能类无 bench/分配计数支撑，全文无「提升 X 倍」类预测（出现的「倍」字均为否定性自检表述）。
- 数字来源：§0 所有数字（102 文件、36639 物理行、29541 NCLOC、601 测试、509 rstest、9 个超大文件、重复率、特性编译）均为本轮实跑输出，未引用三报告；与报告冲突项（16→21、507→509、9→10 变体、24→25、3–5→9 文件、D6/E2/E3 反证）已在 §1/§5 逐条标注。
- 无锚点断言：结论性判断均挂锚点或注明为脚本实测；未使用「架构清晰/设计良好」类无锚点褒义评语（该词仅出现在本句禁用声明中）。
- 体量：全文 169 行（≤400 限值），无导语/总结套话；本轮按硬性规则第 5 条不打分（理由见 §5 末）。
