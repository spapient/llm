# 骨架期收口基线：phase2/3 五条开放待办动工依据

> 范围：单 crate `llm`（生产 lib `src/`）+ workspace 成员 `xtask` / `testkit` / `agent`。
> 方法：逐条回链台账 `.cargo/agent/agent.toml` 条目与源码 `文件:行号`；阻塞边界以源码现状为准，不凭设计稿旧名推断。
> 立场：骨架期不引新依赖；测试只走自研 rstest/bench/iai 宏；生产改动以台账 accept 为准，docs 文档不计入 NCLOC 净减口径。
> 口径：行号为快照锚点（`src/` 当前版本）；落地状态以台账条目与附录验收口径为准。

## 1. 基线实测（本轮核验）

| 项 | 实测 | 取证命令 |
| --- | --- | --- |
| NCLOC / 文件数 | 25275 / 82 | `agent measure`（仅统计根包 `src/*.rs`） |
| 测试 | 633 passed / 8 skipped / 0 failed | `cargo nextest run --workspace` |
| `cargo fmt --all --check` | 通过（无差异输出） | — |
| `cargo clippy --workspace --all-targets` | 0 warning / 0 error | — |
| 台账已记账批次 | B1 B2 B3 B4 C1 C2 C3 C4 C5 M1 M3 M4 A2 A4 A5 A6 A7 A8 G7 | `ledger.tsv` 完成行 |
| 开放待办 | A1 A3 E1 D1 D4（无完成行） | `ledger.tsv` grep 命中为空 |

> 注：覆盖率 74.99% 行 / 74.75% 指令 / 77.88% 分支、audit 53 crate 无漏洞、machete 无未用依赖、orphans 无孤儿模块，为上一轮四轮审计口径，本轮未重跑。

> **#84 五条例行复核（2026-12-02，只读，无生产改动）**：A9/#83 后重跑门禁——nextest 633 passed / 8 skipped / 0 failed、clippy 0 warning/error、fmt 干净、`--all-features` check 0 error、metal-mps driver 14 passed；measure NCLOC 25282 / 82。9 夹具 counting allocator（100 轮）复核与 §3.4 归属表一致、无漂移：`optimizer_step` 293/轮（D1 首要）、`format_roundtrip` 114/轮、`weight_shard` 9/轮、`dispatch_select` 10/轮（D4）、`sampler_sample` 4/轮（D4）、`paged_kv_cycle` 2.02/轮；`archive_parse` 1125/轮属文本解析、非张量物化。维持骨架期红线：A3/E1/D1/D4 前置未到，本轮可达生产改动 0；A1 accept#2 链路 Context→Dispatcher→Kernel→TensorView 对拍已闭环，accept#1 余队列句柄随 D2、accept#3 `Foreign opaque:0` 退出随 D1 常驻复用批。

## 2. 骨架期可达性终态

四轮基建审计（依赖 / feature / 档案 / 测试纪律 / 阶段表 / 配置键 / 覆盖率 / allow / 用例契约 / dupes）均确认自洽，骨架期内已无独立可 ship 的生产改动：

- 依赖：仅 `toml`（std/parse/serde，无 derive）+ optional 后端绑定，全部必需无冗余。
- feature：12 条栈 feature 与 `framework.toml` 对称、无环。
- 用例契约：`test.toml` 36 条用例 executor 键全命中三个注册表，无悬空用例。
- 测试纪律：生产路径无裸 `#[test]`，命中的 `#[test]` 全在自研宏展开层。
- allow：26 处分门控 / 命名 / feature 门控 / P2 预留四类；Engine `dead_code` 实测不可去（`pipeline`/`sampler` 为 P2 执行边界预留）。
- dupes：8.3% exact 全为单行字段访问器 / trait 委托 / 单行登记迭代样板，Rust 无属性委托，不可抽公共 helper。

### 2.1 第五轮补充对账（只读核查，无生产改动）

- **feature 双向一致性**：manifest 声明 7 后端轴（cuda/metal/opencl/sycl/vulkan/rocm/musa）+ 4 子能力（cuda-cudnn/cuda-nccl/metal-mps/metal-mpsgraph）+ 聚合 `backends-all`；源码 `cfg(feature=…)` 引用与之一一对应，无未声明被用、无声明零用（聚合位仅在 manifest 启用）。`native` 仅见于 `device/registry.rs:1483` 负向测试档案文本（断言未知 feature 被拒），非代码 cfg。
- **workspace 依赖方向**：`xtask`/`testkit`/`agent` 单向依赖根包 `llm`；`llm/src` 无反向引用成员，无循环。`agent` 经 `llm::std::toml`、`llm::rstest` 复用根包；`testkit` 直持 `toml` 依赖（直调 `toml::from_str`，必需）。
- **档案发现机制**：活跃档案分两类装载——`i18n` 按目录扫描 `.cargo/i18n/<lang>.toml`（`std/i18n.rs:9`），后端栈档案同目录按文件名排序合并（`device/registry.rs:760-778`）；二者零硬编码文件名属正常动态发现。8 个零字节档案中，`tile/*.toml` 有代码侧 typed 默认装配点（`tile/config.rs`，三层合并属 P2）；`engine/tensor/weight/nn` 等无路径常量或装载器，为 P2 目录预留，保守保留。
- **pub 零消费面**：533 个唯一 pub 名中，文本计数仅定义、src 与三成员均零引用的候选 15 个；14 个逐一定性为非孤立死代码：成对访问器 / 登记族 / 构建 visitor 属类型公开 API 面（`in_dim`/`out_dim`、`feature_of`、`bind_named_fallback`、`bind`、Graph `set_inputs`/`add_constant`/`accept_mut`），所属类型（`FrameworkArchive`/`DevicePipeline`/`Dispatcher`/`Graph`）均活跃接线；Engine `with_default_kv`/`load_weights`、`ParallelDim` 及并行判定属 P2 执行 / 并行预留边界。`weight/merkle.rs` 整模块（`leaf`/`root`/`prove`/`verify_proof`/`Proof`/`hash_bytes`）为 P2 权重完整性契约桩，6 条模块测试锁定不变量，按 `architecture-audit.md:468` 裁定保留。剩余 1 个 `CompareReport::diagnostic` 为零调用、未进 re-export 的孤立格式化方法，已由 C5 移除（commit `27db099`，净减 25 NCLOC）；`compare`/`allclose`/`CompareReport`/`Mismatch` 判定链路保留。
- **档案值 ↔ 代码枚举对账**：算子族 `OpKind`（`prof/operator.rs:53-77`）25 族与 `operators.toml` 的 `kind` 去重 25 个双向一致，无悬空值、无缺登；策略 `KernelStrategy`（`strategy.rs:27-30`）档案 3 值（reference/vectorized/vendor）均落枚举内，`blas` 仅代码侧使用；dtype 档案 `f16/f32/i8` 均在 `DType`（`dtype.rs:9-41`）名表内；容器 `FormatKind`（`weight/mod.rs:103-143`）5 个 short 名与档案 `format` 5 容器（l2mf/safetensors/gguf/torch/numpy）一一对应。
- **i18n 文案键对账**：`en.toml`/`zh.toml` 各 23 键，zh 为 en 严格子集，无缺译、无越界；全 workspace `render` 调用键全命中字典（`no.such.key` 为缺键回退负向测试）。10 个暂未被生产调用的字典键：9 个 `error.*` 与 `FrameError` 变体一一对应（`std/error.rs:79-112` 的 `Display` 现硬编码英文，国际化接线留 P2），`xtask.reserved` 为预留阶段提示槽位（`CATEGORIES` 白名单当前无 reserved 类）；二者译文成对齐备、有明确对应结构，按 P2 预留锚点保留，非 `diagnostic` 式孤立残骸。

### 2.2 模块依赖方向与减量面复核（本轮只读核查，无生产改动）

- **生产依赖边无分层倒置环**：逐文件提取 `crate::` 引用边复核。`contract.rs:13` 代码依赖 `prof::operator`（`Adjoint`/`OpDef`/`OpKind`）是契约引用算子值类型的单向耦合；`prof→contract` 仅文档链接、无代码 use，不成环。`device/driver.rs` 6 处 `pipeline::assemble_dispatcher` 全在 `#[cfg(test)]` 模块内；`reference.rs:1992` → `train::autodiff` 在 tests 块；`weight→format`、`strategy→registry` 仅文档链接。`engine/mod.rs:18,:37` `Engine.pipeline: DevicePipeline` 为 P2 执行边界预留字段（`#[allow(dead_code)]`，不可去）。
- **预留锚点清单（P2，带测试自洽，保留非残骸）**：
  - `tile/`（887 行：config/desc/dsl/primitives）：外部零代码引用，仅 lib.rs 文档提及；config/desc 有 rstest 锁定秩 / 网格 / 量化不变量；dsl 自述 lowering / 发射 / 执行属 P2。
  - `train/autodiff.rs`（250）：仅 reference 测试块用 `GradGraph`；生产反向图未接。
  - `train/checkpoint.rs`（60）：`Checkpoint` + `CheckpointIo` trait 无生产实现与注册方，1 条内存往返测试锁字段结构。
  - `train/optimizer.rs`（645）：testkit `OptimizerStep` 夹具消费（AdamW/Sgd/Optimizer），属活代码。
  - 既有锚点：`TypedTensor`/`BackendTensor`/`LayerCore`/Context 句柄字段，维持前轮裁定。
- **休眠件结论**：未再发现 `diagnostic` 式零调用孤立方法；clippy 0 dead_code 告警，pub 候选前轮已逐一定性（见 §2.1）。
- **抽象泛型减量评估**：多态已用 trait 对象注册表收敛——`QuantCodec`（`dtype/codec.rs:119`）、`FormatCodec`（`format/container.rs`）、`LayerFactory`、`FrameworkAdapter`、`Kernel`；B1 已把栈分支收为查表。剩余大文件为不可压缩面：`reference.rs` 数值内核（冻结）、`profile.rs` 档案文本、`codec/container` 格式协议语义分支、`driver.rs` FFI 桩。nn 工厂闭包各层参数提取不同（weight/bias/eps/children 数），强抽表驱动会引入反射式匹配样板，Net 不减反增；当前闭包式工厂即策略模式落点。**骨架期无可净减的纯结构重复样板。**
- **计数基线 schema 裁决（维持 YAGNI）**：`testkit/baseline.rs` 仅 lat/thr 两类归档 + 容差回归裁决，纯函数测试锁定；计数 bin 输出 `[id] rounds=.. allocs=.. frees=.. bytes=..`，xtask 门禁（`.cargo/testkit/gate.toml` `[bench]`）无计数档位，D1/D4 阻塞 P2 无消费方，本轮不建对称计数归档模块。未来 D1 动工改造点留档：`BenchKind` 增 Allocs/Bytes、`parse_line` 认 `allocs=`/`bytes=`、gate 加 count 段、归档列扩展。
- **B3 门控断裂修复（已 ship `87f50e8`）**：feature 矩阵逐个 `cargo check` 暴露 `vulkan`/`rocm` 下单 feature 编译 E0425——`Storage::Drop`（`storage.rs:134-142`）门控覆盖七栈，而顶层 `driver::host_unregister`（`device/driver.rs:399`）门控仅五栈，Drop 在这两栈找不到符号。修法：顶层门控对齐 Drop 七栈；`native::host_unregister` 转发门控保留六栈（metal/sycl/cuda/musa/opencl/vulkan），`rocm` 未接 native 桥注册表，体内为空操作。修复后 12 条 feature（7 主栈 + 4 子能力 + backends-all）check 全 0 error，default 门禁 fmt/clippy/test 绿，参考数值与测试断言未动。
- **B4 rocm 空桩未用参数收尾（已 ship `074b7e3`）**：B3 把 rocm 提进外层七栈门控后，rocm 单 feature 下 native 转发段被 cfg 编译掉，`host_unregister(ptr, len)` 入参悬空，clippy 报 unused variable `ptr`/`len`（lib 2 + test 2 重复；default / 六栈 / all-features 下参数被 native 调用使用，不触发）。修法：rocm 路径 `#[cfg(feature = "rocm")] let _ = (ptr, len)` 显式占用入参（沿用仓内既有 `let _ = (...)` 惯例），六栈仍走 `native::host_unregister`；函数签名与 rocm no-op 语义不变，不加 `#[allow]`。修复后 rocm / 六栈 / default clippy 0 告警，all-features 仅余既有 matches! 观察项；fmt 干净，nextest 633 passed/8 skipped/0 failed；NCLOC 24980→24982（wire 持平承诺，净增 2 行）。
- **既有 lint 观察项（非本轮引入，不阻断门禁）**：`device/framework.rs:546` `feature_enabled` 的 match 在手动 `--all-features` clippy 下触发 `match_like_matches_macro`；stash 复现确认先于本批存在。实测 clippy 建议的 `matches!` 形式把十一臂合并为单一 `"name" | …` 模式列表，**不含各臂 `cfg!(feature=…)` 守卫**，语义由「名匹配且对应 cfg 开启」退化为「仅名匹配」，feature 未启用也会命中，不可采用；`matches!` 守卫（`pat if cfg!(…)`）能否既消 lint 又留守卫，待 all-features clippy 纳入阻塞门禁时再议。阻塞门禁 `clippy --workspace --all-targets` 跑 default feature 不触发（default 下各 `cfg!` 恒 false，臂体非常量，lint 不建议），`check-all` 仅非阻塞编译。维持现状，不加 `#[allow]` 压告警。
- **编译组合取证（本轮补验，无生产改动）**：除 lib `check` 外，逐 feature 补编测试目标——11 个独立 feature（7 主栈 cuda/metal/opencl/sycl/vulkan/rocm/musa + 4 子能力 cuda-cudnn/cuda-nccl/metal-mps/metal-mpsgraph）各自 `cargo test -p llm --features <f> --no-run`，以及 `cargo test --workspace --all-features --no-run`，全 0 error，无 `cfg(test)` 块单 feature 断裂。
- **逐 feature 矩阵门禁缺口（留档 P2，骨架期不预埋）**：`check-all` 阶段只跑 `--all-features` 聚合编译，聚合下各栈符号互相补齐，挡不住「引用门控宽于符号定义门控」的单 feature 窄化断裂——B3 即此类，聚合编译未暴露、逐 feature check 才现形。名称漂移层已有静态对账测试覆盖（`archive_features_align_with_manifest_and_gate_table`，`framework.rs:886`：档案 feature ↔ manifest `[features]` ↔ 门控表 + 从属主栈 + optional 依赖三向一致）；单 feature 编译断裂只能逐 feature 真 check 暴露。是否把逐 feature 矩阵固化为 xtask 非默认观测阶段（含 CI `continue-on-error` job），留 P2 后端接线时随批次裁决；骨架期源码自洽、无待修断裂，按 YAGNI 不预埋。届时一并定案：feature 清单事实源（manifest `[features]` vs `framework.toml`）、聚合位 `backends-all` 排除口径、xtask 阶段 touches 预算（stage/runner/test/ci.yml 四处，超 `max_files=3`，需拆批）。


## 3. 五条开放待办逐条拆解

### 3.1 A1 真实句柄与端到端对拍

| 元数据 | 值 |
| --- | --- |
| phase / kind | 2 / wire |
| impact / risk | 5 / 5（blocking） |
| gate | fmt, clippy, test |
| touches | `src/device/framework.rs`, `src/storage.rs`, `src/context.rs` |

**现状锚点（占位态）**

- `device/framework.rs:124-132` `NativeHandle { raw: usize }`；`:131` `NULL { raw: 0 }` 零值占位，注释明写骨架期不解引用。
- `:135-146` `FrameworkAdapter::native_handle` 契约；`:236-237` `Platform::handle` → `placeholder_handle`。
- `:391-392` ReferencePlatform、`:489-490` BundlePlatform 两个实现均回退 `placeholder_handle`。
- `:514-520` `placeholder_handle`：归属内 `Ok(NativeHandle::NULL)`，归属外 `Err(UnsupportedDevice)`，不静默发零句柄。
- `storage.rs:131` `Foreign { opaque: usize }` 不透明存储；`:201` 设备侧 alloc 仅登记 `opaque: 0`；`:321` Foreign 无 host 注册。
- `context.rs:13` `Context` 仅持 device/framework/adapter/capability，无真实上下文 / 队列句柄。
- 既有测试 `:794` / `:796` / `:876` 只验证占位语义与归属错误，不是 e2e 对拍。

**阻塞根因**：驱动层七栈 FFI 句柄构造 / 打开 / 关闭 / 析构路径未落地，`raw` 无真实指针 / queue 可填；执行链路 Context → Dispatcher → Kernel → TensorView 尚无一条真机贯通。

**解锁前置**：
1. 先选 CPU 参考栈把链路 e2e 跑通（纯主机 oracle 可自对拍），再接真机栈；
2. 驱动补齐句柄生命周期：创建 / 懒初始化 / 关闭 / Drop 释放，线程安全与早释护栏；
3. 占位命中清零：`NULL` / `Foreign opaque: 0` 退出生产路径。

**验收口径**：`native_handle` 返回非 NULL 真实句柄；打开 / 关闭 / 析构路径完整；至少一条后端链路贯通并对拍通过；placeholder / NULL / Foreign 不透明存储命中清零。

**动工终审（本轮逐条款裁决）**

- **链路贯通（accept#2）——主机参考栈已闭环**：`pipeline.rs:200-217` 装配 `Context` + `Dispatcher` 跑 Silu 参考回退并回读 `TensorView`；`testkit/verify.rs:90-175` 八族 oracle 自对 + `BiasKernel` 失配判定（testkit `verify` 5 passed）。`Context → Dispatcher → Kernel → TensorView → compare` 要素齐备，主机口径下该条已满足。**A2（`bcb02d0`）已把 `testkit/src/e2e.rs` 回路参考档回退从仅形状校验升级为确定性 f32 输入 + `reference_dispatcher` oracle 经 `compare_outputs/all_matched` 容差对账**，不匹配回带 `InvalidState`；复用 verify 设施，未造独立比对。**A4（`b237b41`）已落地 ADR-A1-001 接缝收口**：`BundlePlatform/ReferencePlatform::native_handle` 优先委托 `ports.driver().handle`，端口缺失回退原 placeholder；骨架 ConfigDriver / CpuDriver 路径等价，:794 归属外 `is_err`、:796 骨架归属内 `NULL` 断言不破；close / Foreign 登记 / Context 句柄仍留 A1 真机闭环。**A5（`692d422`）落地 NativeDriver `close` 端口契约**：trait 默认幂等 `Ok(())`，CpuDriver/ConfigDriver/VendorDriver 继承默认；重复关闭不报错；桥 destroy 回调与队列句柄上提留 S2，未扩无消费方的 Bridge 字段以避 dead_code。**A6（`c442668`）落地 destroy 注入链**：`Bridge.destroy` 可选槽 + `load` 解析 `llm_destroy`（缺符号 `None` 降级），`VendorDriver` 补 `destroy: Option<fn(&C)->i32>` 经 `vendor_ports`/`native_l3!` 宏/各栈 ports 贯通，`close` 覆写回调（rc!=0 回 `InvalidState`，缺槽/缺 ctx 幂等降级）；native 族注入 `native::destroy`，libloading 族 `None`；桥端 `llm_destroy` 实现仍待 S3a 登记表同批补。**A7（`491ecea`）落地设备缓冲原语**：`Bridge` 补 `alloc/free/upload/download` 可选槽并经 `load` 解析 `llm_*`（缺符号 `None` 降级）；Metal 桥登记表 Shared 缓冲（alloc 返索引、free 置空复用、upload/download 长度校验、`llm_destroy` 复位表）；`VendorKernel` f32 MatMul 输出走 `buffer_roundtrip`（alloc→upload→download→显式 free），缺 alloc 符号直通主机向量降级；补回环逐元素一致与越界/未知索引护栏测试，metal-mps 13 passed。**A8（`3660f50`）落地 f32 设备索引 GEMM**：`Bridge.sgemm_idx` 可选槽 + `load` 解析 `llm_sgemm_idx`（缺符号 `None` 降级）；`VendorKernel::sgemm_idx` 三索引 alloc→upload→索引计算→download，各失败路径显式 free，缺符号 `Ok(None)` 回退主机指针 `sgemm` 再过 `buffer_roundtrip`；forward f32 MatMul 双轨；Metal 桥 `llm_sgemm_idx` 按登记表索引包装 MPSMatrix、descriptor 按 shape、MM 内核复用、不 memcpy 输入、结果留 c 缓冲待 download；补索引直测对拍 reference + 桥符号在位断言，metal-mps 14 passed。**G7（`dc5371f`）落地生产链 gpu 设备张量对拍回路**：`pipeline.rs` 把 cfg 后端清单抽取为公开 `backend_factories()`，`assemble_dispatcher` 与 testkit 复用同一清单；`testkit/src/e2e.rs` 新增 `run_gpu_matmul` 遍历后端设备选核，仅选中键设备非 cpu（`!is_cpu`）认定厂商精确命中，族参考回退（cpu）不计 gpu 命中，无精确键记 skip 且阶段 `ok=true` 不伪造命中；命中候选 `forward` 后与 `reference_dispatcher` oracle 经既有 `compare_outputs/all_matched` 容差对账。default 无 feature 记 skip，metal-mps 专项命中 apple 精确键对拍一致。Foreign 登记（`Storage::foreign` 构造点）/ hgemm-softmax 索引入参仍待续。
- **真实句柄（accept#1）/ 占位清零（accept#3）——阻塞 P2**：`native_handle` 归属内仍返回 `NativeHandle::NULL`；设备侧 `Foreign { opaque: 0 }` 无 host 注册。`contract.rs:25-26` 与 `context.rs:3-4` 明确句柄 / 队列 / 池由具体后端自持、不进中立接缝、骨架期不预埋。本机无原生指针 / queue 可填，造非零 `raw` 属造假（旧仓 SYCL 回退仍挂标签同类教训）；故本轮不补 `close()` / Context 句柄字段等围绕 NULL 的空转封装，避免休眠桩。
- **解除条件**：真机 FFI 句柄生命周期（open / 懒初始化 / close / Drop，线程安全与早释护栏）落地后，再清 NULL / Foreign 占位；前置清单见 `phase2-unblock-checklist.md` §3.1。

**风险（risk5）**：句柄生命周期、跨线程共享、析构早释是最高危项；FFI 边界必须配安全校验。

### 3.2 A3 单态泛型轨 ↔ 擦除视图装配桥

| 元数据 | 值 |
| --- | --- |
| phase / kind | 2 / wire |
| impact / risk | 4 / 4 |
| gate | fmt, clippy, test |
| touches | `src/tensor.rs`, `src/contract.rs`, `src/prof/operator.rs`, `src/nn/layer.rs` |

**现状锚点（两端就位，桥缺失）**

- 单态轨：`prof/operator.rs:234` `KernelOp<B: Backend, E: Scalar>`；`:239` `forward(backend: &B, inputs: &[B::Tensor<E>]) -> Vec<B::Tensor<E>>`。
- 层单态预留轨：`nn/layer.rs:66` `LayerCore<B, E>`，无内置实现、禁生产引用。
- 擦除轨：`contract.rs:97` `Operator`；`:110` `forward(ctx: &dyn ExecutionContext, inputs: &[TensorView]) -> Vec<TensorView>`；`:132` `Kernel: Operator + …`。
- 层擦除轨：`nn/layer.rs:24` `Layer`；`:50` `forward_one`；`:72` `LayerFactory`。
- 张量关联：`tensor.rs:154` `BackendTensorLike<E>`（view / into_view 上抬出口）；`:169` `Backend`；`:174` `type Tensor<E>: BackendTensorLike<E>`；`:206` `TypedTensor`、`:243` `BackendTensor` 为 P2 预留包装；`:293` CpuTensor 桩已实现关联类型。
- 唯一装配入口：`pipeline.rs:44` `assemble_dispatcher`（Composition Root）。

**缺口（接缝所在）**

1. 无适配器把 `TensorView` 下沉为 `B::Tensor<E>`、调单态 `forward`、再把结果上抬为 `TensorView`；上抬出口 `into_view` 在，下沉成套构造缺失；
2. 形状 / dtype 断言未挂到桥边界；
3. 装配入注册表的桥接层未写。

**阻塞根因**：对象安全 dyn 边界与后端单态泛型的双向转换；依赖 A1 给出真实 Context / 句柄 / 后端张量，否则桥两端无真实对象可装配。

**解锁前置**：① 定义桥接适配器（包 `KernelOp` / `LayerCore` 成 `Operator` / `Layer`）；② 下沉构造 View → `B::Tensor` 成套路径 + 形状 / 精度断言；③ 上抬 `into_view` 成套；④ 在 Composition Root 登记入注册表。

**验收口径**：单态轨经桥适配成擦除 Operator / Layer 入注册表；`Backend::Tensor<E>` 经 `BackendTensorLike` 转 TensorView 成套且带形状 / 精度断言；调用方不再手写视图转换。

**动工终审（本轮逐条款裁决）**

- **生产面核查**：`impl Backend` 全仓仅测试桩 `CpuBackend`（`tensor.rs:291`，`#[cfg(test)]`）；`KernelOp` / `Forward` 实现仅 `StubOp` / `StubModule` 桩，**`LayerCore` 无任何实现（生产与测试皆无）**；无 `KernelOp→Operator` / `LayerCore→Layer` 桥适配器；`into_view` / `B::Tensor<E>` / `BackendTensor` / `TypedTensor` 在生产代码均无消费方（仅 trait 签名、包装定义与 lib.rs re-export）。
- **accept#1（单态轨经桥入注册表）——阻塞 P2**：桥包裹的对象不存在；`layer.rs:64-65` 明令 `LayerCore` 为 P2 预留轨、v1 生产代码不得引用。先写桥等于为无实现的预留轨预埋适配层，与该注释及 A1 同源约束冲突，不在骨架期落地。
- **accept#2（下沉成套 + 断言）——阻塞 P2**：上抬 `into_view` 通道在位；下沉 `TensorView → B::Tensor<E>` 成套构造缺。形状 / dtype 断言仅 `TypedTensor::new` 挂了秩 + dtype（`tensor.rs:213-219`），`BackendTensor::new` 按分层设计不在此层断言（注释 `:240-241`，断言归单态边界 `TypedTensor`）。生产无具体 Backend，无对象可成套装配。
- **accept#3（消除手写视图转换）——暂不适用**：生产调用面（reference 内核 / registry / engine）全走 `TensorView` 擦除轨，不存在手写单态 ↔ 视图转换；该条待单态内核落地后才谈得上收敛。
- **本轮可独立 ship 的生产改动：0**。测试树 `generic_stub`（`tensor.rs:272-348`）已立 trait 编译期边界断言；不再提前补桥脚手架（YAGNI）。解锁仍依赖 A1 给出真实 Context / 句柄 / 后端张量，届时先定义桥适配器、再补下沉成套与断言、最后在 Composition Root 登记。

**#77/#78 后复核（2026-12-02，阻塞仍成立）**：A1 真机句柄与设备张量进出 / Foreign 登记已落地（`VendorKernel` 持 `Arc<Ctx>`，e2e gpu 对拍贯通），但生产面复核结论未变——`impl Backend` 全仓仍仅测试桩 `CpuBackend`（`tensor.rs:291`）；`KernelOp` 实现仅 `StubOp` 桩；`LayerCore` 仍零实现且注释禁令保持。native 真机栈经 `contract::Kernel` 擦除轨直装（`VendorKernel` / `HostKernel` → `Arc<dyn Kernel>`），设计接入路径（mediator-analysis §7.3）同样要求后端实现擦除 `Kernel`，不走 `Backend`/`KernelOp` 单态轨。故桥两端仍无可装配的生产 `Backend` 对象；`ExecutionContext` 仅暴露 `device()`/`capability()`，无 downcast 到 `&B` 的出口，桥须自持 `Arc<B>`，而生产无此 `B`。**解锁前置修正为**：先在设备缓冲落地批次产出首个生产 `impl Backend { type Tensor<E> }` 关联张量（当前 `Storage` 设备分支仍 `Foreign{opaque:0}` 占位），再定义桥适配器 + 下沉成套断言 + Composition Root 登记；LayerCore 桥待层单态内核出现后再接，本批不预埋。

**#82 复核（2026-12-02，A9 零拷贝 / 测试夹具上提后，阻塞仍成立）**：全仓 census 复现——`impl Backend` 唯一为测试桩 `CpuBackend`（`tensor.rs:291`，`#[cfg(test)] mod generic_stub`）；`impl KernelOp` 唯一 `StubOp`（`:320`）；`impl Forward` 唯一 `StubModule`（`:336`）；`LayerCore` 零实现，禁令 `layer.rs:64-65` 保持。`ExecutionContext`（`contract.rs:27-35`）仍仅 `device()`/`capability()`，无 downcast 到 `&B`。A9 只动 native 引擎输入借用与测试夹具，未新增任何生产 `Backend`/关联张量，桥两端仍无可装配对象。

**施工分解（G1–G6，解锁后按序落地；当前均未动工）**

| 步 | 产物 | 当前在位 / 缺口 | 依赖 |
| --- | --- | --- | --- |
| G1 设备缓冲常驻化 | native `Ctx` 设备句柄经 `Storage::Foreign{opaque}` 落库，接真实索引；设备路径不再每跳 `from_host_*` 主机物化 | 缺口：`storage.rs:201` 仍 `Foreign{opaque:0}` 占位；native 产出仍 `from_host_f32/u16`（`driver.rs:1195/:1253/:1628/:1633/:2519/:2524`）；须随 D1 缓冲族同批，避免悬垂 Foreign | D1 |
| G2 首生产 `Backend` | native `Ctx` 包成 `impl Backend { type Buffer; type Tensor<E> }`；`Tensor<E>: BackendTensorLike` 持设备句柄 + 视图 | 缺口：生产 `impl Backend` 仍仅测试桩 `CpuBackend`（`tensor.rs:291`）；关联张量无生产落点 | G1 |
| G3 下沉成套 + 断言 | `TensorView → B::Tensor<E>` 构造入口，挂秩 / dtype 断言（复用 `TypedTensor::new` :213-219 校验口径） | 缺口：`BackendTensorLike` 仅上抬 `view/into_view`（`:154-160`），无下沉端口；`BackendTensor::new` 按分层不挂断言 | G2 |
| G4 后端单态桥 | `BridgeOp<B,E,O: KernelOp<B,E>>` 持 `Arc<B>`+`Arc<O>`+`OpKey`，`impl Operator`：views→下沉→单态 `forward`→上抬 `into_view` | 缺口：无 `KernelOp→Operator` 适配器；范式可参照生产参考轨桥 `HostKernel<H>`（`reference.rs:1558-1607`） | G2、G3 |
| G5 层单态桥（后置） | `BridgeLayer<B,E,L: LayerCore<B,E>>` `impl Layer` | 缺口：`LayerCore` 零实现，禁令 `layer.rs:64-65` 保持；待层单态内核出现、禁令解除后再接，本批不预埋 | G4 + 层内核 |
| G6 Composition Root 登记 | 桥实例按 `OpKey` 入 `KernelRegistry`；调用面不再手写视图转换 | 缺口：装配入表桥接层未写；入口 `pipeline.rs:assemble_dispatcher` | G4（G5 视层轨） |

**架构边界（§7.3 定论）**：v1 生产后端实现擦除 `contract::Kernel` 进注册表（`VendorKernel` 即此轨）；`KernelOp<B,E>`/`LayerCore<B,E>` 单态轨与擦除轨正交并存，作为未来训练图编译期锚点。故 G4/G5 桥在 v1 生产链无既有调用方，落地前提是 G1–G3 给出真实后端对象，而非提前写桥脚手架。

**风险（risk4）**：dyn 不能直接吃泛型（对象安全）；擦除后精度回退；断言漏检会让形状 / dtype 错配溜进执行。

### 3.3 E1 归一化 eps 下沉去硬编码

| 元数据 | 值 |
| --- | --- |
| phase / kind | 2 / wire |
| impact / risk | 2 / 1 |
| gate | fmt, clippy, test |
| touches | `src/reference.rs`, `src/nn/layers.rs` |

**现状锚点**

- `reference.rs:454` `DEFAULT_NORM_EPS: f64 = 1e-5`，`pub(crate)`，数值语义冻结。
- `nn/layers.rs:579` / `:587` 工厂两处 `spec.attrs.f32("eps").unwrap_or(1e-5)`，字段为 f32。
- `:85` 层持 `eps: f32`；`:94` 已写进 `AttrMap`（可观测）；`:121-134` `forward_one` 输入仅 `[x, weight]`，eps 未进算子通道。
- 测试 `:780` `assert_eq!(…Some(1e-5))` 断言不可改。

**已实测否决的子步（不要再走）**

- 两处 f32 字面量收口到 f64 常量：裸 `as f32` 触发 clippy `cast_precision_loss`，仓规禁 `#[allow]` 压告警；改常量类型又会动 reference 冻结数值语义。
- `operator.rs:249` 的 1e-5 在 `#[cfg(test)]` 模块内不动；`profile.rs:1762` 是 TOML 档案文本常量，无法入串。

**动工终审（本轮实测，临时改动已回退）**

- 路径复核：常量在 `reference.rs:14` `pub(crate) mod host` 内（`:454`），跨层引用路径为 `crate::reference::host::DEFAULT_NORM_EPS`。
- **可行派生路径**：`f32::from_f64(DEFAULT_NORM_EPS)` 经 `Float` trait 方法派生（非裸 cast），本轮实测 clippy 0 告警、10 个 layer 测试通过、fmt 可过——可绕过 `cast_precision_loss`。该路径留档，供主批次采用。
- **仍否决此刻落库**：① 净增 8 NCLOC（24970→24978），不匹配 E1 wire 持平与 cleanup 减量约束；② 造成 `nn → reference` 反向依赖边（此前 nn 无任何 reference 引用，装配层不应依赖内核实现持有常量）；③ eps 归属（层字段 / 属性表 / OpKey）随 A3 属性通道落地才定稿，此刻收口缺省值主批次会返工；④ accept#2 前向透传未通，E1 不能记完成行。
- 归属建议：缺省 ε 属装配 / 配置面常量，宜落 nn 或 config 层；reference 的 f64 常量仅服务泛型内核 `E::from_f64`，两个精度面在桥层统一，不互相下沉。

**阻塞根因**：P2 擦除态属性通道——eps 要从层字段 / OpKey 经 A3 的桥传进内核；前向属性透传尚未接通。属性表可观测性已就位，缺的是传输通道。

**解锁前置**：A3 属性通道贯通后，eps 进 OpKey / 属性表 → 内核读取；f32 / f64 口径在桥层统一，不碰 reference 常量语义。

**#82 复核（2026-12-02，通道仍未通）**：`run_one`（`pipeline.rs:109-118`）→ `registry.run`（`registry.rs:327-346`）签名仅 `(op, ctx, inputs, layout)`，无属性 / eps 参数；层 `eps`（`layers.rs:85-108`）写进层 `AttrMap` 但不进派发入参。`HostKernel::new`（`reference.rs:1572`）构造空 attrs 的 `OpDef`，归一化 `run_typed` 仍以 `E::from_f64(DEFAULT_NORM_EPS)` 收口（`:1253/:1296/:1391`），无 `def().attrs` 读取出口。装配兜底裸 `1e-5`（`layers.rs:579/:587`）保持。属性透传缺口与 A3 桥绑定，本批不预埋通道。

**验收口径**：缺省 ε 收口单一常量；eps 由 OpKey / 层字段传入装配桥；层 eps 写进前向到达内核。

**风险（risk1）**：低危；唯一要裁决的是 f32 / f64 口径，避免桥层隐式精度转换。

### 3.4 D1 消除每跳双物化：原地写回与缓冲复用

| 元数据 | 值 |
| --- | --- |
| phase / kind | 3 / perf |
| impact / risk | 5 / 4 |
| gate | fmt, clippy, test, bench |
| touches | `src/reference.rs`, `src/storage.rs`, `src/context.rs` |

**现状锚点（每跳新建，无复用）**

- `storage.rs:180` `alloc`：CPU 侧 `vec!` + `Arc::new`，设备侧 `Foreign opaque: 0` 占位；`:211 from_host`、`:224 from_host_f32`、`:237 from_host_u16`、`:249 from_block` 全部新建 Vec + `Arc::new`，无 pool / reuse 接口。
- `reference.rs:287-288`、`:1370-1371`、`:1896-1917` 等内核输出每跳 `Storage::from_host` + `TensorView::contiguous` 新建 Arc。
- `context.rs` 无缓冲池 / 复用槽；算子签名吃 `&[TensorView]`，无 `&mut [E]` 原地写出。

**计数取证观测（本机 macOS debug 构建，100 / 1000 rounds，计数 bin `testkit <boundary>`）**

| 夹具 | allocs/轮 | bytes/轮 | 归属域 |
| --- | --- | --- | --- |
| `optimizer_step` | 293.0 | ≈5.45 KB | **D1 首要目标**：参考内核每步新建参数 / 中间态 |
| `format_roundtrip` | ≈104–114 | 8.6–11.5 KB | D1 编解码往返新建 Vec / 读回结构；L2m↔SafeTensors 双格式交替致轮间波动 |
| `weight_shard` | 9.0 | 939 B | D1 权重切片簿籍 |
| `paged_kv_cycle` | 2.02 | 66.5 B | KV 块簿籍，近零分配 |
| `archive_parse` | 1125 | ≈336.6 KB | TOML 文本解析，**非张量物化**，不纳入 D1 池化目标 |
| `shape_arithmetic` / `format_detect` | 2.00 / 0.34 | 48 B / 7.1 B | 近零簿籍 |

- frees ≈ allocs；轮末存活中间态 2–86 项，**不随轮次增长**，未见累积泄漏趋势。
- 调试构建绝对值含无优化开销，不可跨机 / 跨优化级别比较；本表仅作分配结构定性与归属域划分，**非入库回归基线**。计数对称 TSV 归档模块按 YAGNI 暂不建，待 D1 / D4 动工有消费方再补。

**阻塞根因**：① 池化 / 跨块分配属 P2 接线边界（`storage.rs:3` 注释：骨架期不经池中转）；② 原地写出需算子改 `&mut [E]` 并配对拍；③ 计数基线通道虽已通（独立 testkit bin），但尚无优化动作消费它。

**解锁前置**：① Context 持有按形状 / dtype 缓存的 Storage 池；② 输出算子支持 `&mut [E]` 写出；③ counting allocator 实测单跳分配次数降 ≥50% 才认可；④ 复用后对拍与基线一致。

**验收口径**：同形状同 dtype 输出复用上游 / 池缓冲，不再每跳新建 Storage / Arc；单跳分配实测降 ≥50%；算子 `&mut [E]` 写出对拍一致。

**动工终审（本轮逐条款裁决）**

- **冗余分配排查**：reference 内核输出全部 `Vec::with_capacity(numel)` 预分配，无 `Vec::new()` 后 push 的二次扩容；`storage.rs:190` `vec![0u8; byte_len]` 一次性定长分配；`context.rs` 无 pool / reuse / buffer 字段。未发现可独立消除的冗余分配点。
- **accept#1（缓冲复用）——阻塞 P2**：复用池 / 跨块分配属 P2 接线边界（`storage.rs:3`、`context.rs:3-4` 明令骨架期不预埋池 / 休眠设施）；Context 当前无池槽可挂。
- **accept#3（`&mut [E]` 写出）——无独立收益**：调用方（run_one / bridge）此刻也是新建 Vec，把内核签名改成写出缓冲只是把分配上移一层，分配总数不降，达不到 accept#2 的 ≥50%；且动参考内核签名会触及对拍夹具与数值语义面。
- **本轮可独立 ship 的生产改动：0**。计数观测仅作归属域定性，非入库回归基线；待 Context 池设施 + 算子写出签名 + 入库 bench 基线三者齐备后，再按 D1 验收口径兑现。

**#82 复核（2026-12-02）**：`Context`（`context.rs`）仍仅 `device/framework/adapter/capability` 四槽，无池 / 复用字段；`Storage` 设备分支仍 `Foreign { opaque: 0 }` 占位（`storage.rs:131/:201`）；native `sgemm_idx` 三索引逐跳 `alloc→upload→compute→download→free`（`driver.rs:1014-1049`）属 L5 过渡件，池化复用锁本批之后，不提前预埋。

**#85 D1a 落地（2026-12-02，P2-1-A 中立标识簿籍，commit `29ec6ee`）**：`StorageKind::Foreign{opaque}` 替换为 `Device{buffer_id: BufferId}`（`BufferId=usize`，与 `NativeHandle.raw` 同口径；`storage.rs:122/:136`）；新增 `Storage::from_device`（align>0 + 非 CPU 校验，`:219`）与 `buffer_id()` 访问器（`:359`）；`host_bytes()` 对 Device 返 None；Drop 骨架 no-op、零值 `buffer_id` 不解引用；alloc 设备分支仍零值占位（`:208`）；4 桩测试覆盖簿籍 / 零值占位 / CPU 拒 / align 拒。门禁：fmt/clippy/test/bench 绿，nextest 637 passed/8 skipped/0 failed，all-features check 0 error，metal-mps driver 14 passed；NCLOC 25282→25337/82。**仍未兑现**：后端 `alloc/free/copy` 端口 trait 与桥 copy 符号位（留 D1b）；Context 池化、算子 `&mut [E]` 写出、counting 单跳降 ≥50% 三条 accept 仍阻塞 P2；native 产出仍 `from_host_f32/u16` 主机物化，未接 Device 缓冲常驻。

**#86 D1b 落地（2026-12-02，P2-1-B 后端 buffer 端口契约，commit `d703941`）**：`NativeDriver` 端口族补 `alloc_buffer(device, bytes, align) -> Result<BufferId>`（缺省 `UnsupportedDevice`，`driver.rs:106`）与 `free_buffer`（缺省幂等 `Ok`，`:111`，对齐 `close` 口径）；新增 `CopyDirection { HostToDevice / DeviceToHost / DeviceToDevice }` 方向枚举（`:76`）；`FrameError` 导入改为无条件以支持默认构造错误。3 桩测试覆盖 CPU 默认降级 / 桩覆写分配回固定 id / 方向相等性。门禁：fmt/clippy/test/bench 绿，nextest 640 passed/8 skipped/0 failed（基线 637 + 3），clippy 0，all-features check 0 error，metal-mps driver 17 passed；NCLOC 25337→25382/82。**仍未兑现**：统一 `copy` 数据通路（host 指针 / BufferId 双形态签名）与桥 `alloc/free/copy` C ABI 符号位留 P2-3；Context 池化、算子 `&mut [E]` 写出、counting 单跳降 ≥50% 三条 accept 仍阻塞 P2；端口无生产调用方，native 产出仍 `from_host_f32/u16` 主机物化。

**#87 MUSA / SYCL / Vulkan 三栈真机对拍补验（2026-12-02，纯真机取证，无生产 .rs 改动；远端副本同步本机工作树快照后跑测）**：
- **MUSA**（sha1 容器，MTT S4000 48GB，驱动 5.2.0-server，mcc 5.2.0 / libmublas 1.13.0 / libmusart 5.2.0）：`cargo test --features musa --lib` **488 passed / 6 ignored / 0 failed**；driver 段 11 passed，含 5 例 musa 真机（探测枚举 / 句柄 / 固件 / matmul muBLAS 对拍 / 生产装配）+ 配置事实源；桥 `libmusa_bridge.so`（mcc `-x musa`，链 mublas/musart）缓存于 `$TMPDIR/llm-native/musa/`；hgemm 桥符号在位。
- **SYCL**（Win 对拍机，Intel UHD Graphics 750，oneAPI 2026.0 icx-cl 2026.0.0，mkl_sycl_blas_dll / mkl_sycl_dll / mkl_core_dll / mkl_tbb_thread_dll 在位）：`cargo test --features sycl --lib device::driver` **8 passed / 0 failed**，含 3 例 sycl 真机（配置事实源 / oneMKL row-major gemm 对拍 / 生产装配）；桥 `sycl_bridge.dll`（icx-cl `/fsycl`）缓存于 `%TEMP%\llm-native\sycl\`；设备探针经 OpenCL 后端枚举到 2 枚 UHD750，**无 level-zero 设备**。
- **Vulkan**（Win 对拍机，SDK 1.4.363.1，物理设备 UHD750 + RTX A3000）：`cargo test --features vulkan --lib device::driver` **8 passed / 0 failed**，含 3 例 vulkan 真机（配置事实源 / compute shader GEMM 对拍 4 组形状 2×2×2、3×5×7、127×129×33、128×64×64 / 生产装配）；桥 `vulkan_bridge.dll`（cl `/LD`，链 vulkan-1.lib，内嵌 SPIR-V）缓存于 `%TEMP%\llm-native\vulkan\`；桥设备表仅选到 UHD750（A3000 未入可用 compute 设备）。
- **Win 合并回归** `--features cuda,opencl,sycl,vulkan --lib device::driver`：**25 passed / 0 failed**（cuda 6 + opencl 7 + sycl 3 + vulkan 3 + 中立桩 6），既有栈未破。
- **受限口径**：三栈均只接 f32 matmul（musa 另 hgemm 符号；sycl / vulkan 无 hgemm / softmax）；桥 `alloc/free/upload/download` 槽仍 `None`（L5 缓冲族未回填）；无后端 `Backend::Tensor` 对象，GPU 仍走擦除 `dyn Kernel` 轨；rocm 仍骨架占位；region41 容器副本未同步本轮新树（无 oneAPI / Vulkan dev 依赖，不承担此三栈）。

**风险（risk4）**：复用缓冲的别名 / 生命周期、跨跳形状失配、线程安全；复用实现一旦出错会直接污染对拍数值，必须基线锁死。

### 3.5 D4 热路径去重与缓冲复用

| 元数据 | 值 |
| --- | --- |
| phase / kind | 3 / perf |
| impact / risk | 3 / 2 |
| gate | fmt, clippy, test, bench |
| touches | `src/registry.rs`, `src/engine/sampler.rs`, `src/engine/scheduler.rs`, `src/std/shape.rs` |

**现状锚点**

- `registry.rs:479-495` `ordered`：`:484` `candidates.to_vec()` 克隆整段 Arc；`:485` `sort_by` 按策略位次 + `autotune_cost(inputs)`；`:187` / `:359` 另有 `strategy_chain.to_vec()`。策略位次与输入无关、可按 OpKey 缓存，但 cost 项依赖 inputs，每 run 变。
- `sampler.rs:200` `nucleus_mask`：top-p 累计概率依赖降序幸存集，排序是语义必需，不可去除。
- `scheduler.rs:48` `waiting: Vec<Request>`；`:84` `decode = Vec::new()`；`:86` `running.drain(..)` 重建 `kept_running`；`:102` / `:109` waiting 策略排序（Priority / CacheAware，必需排序）。

**计数取证观测**：选核 `dispatch_select` 10.0 allocs/轮 / 81 B，采样 `sampler_sample` 4.0 allocs/轮 / 180 B，为 D4 热路径唯二有分配量的主机夹具；逐轮计数线性、无累积增长（完整归属表见 §3.4）。骨架期候选稀少，以上仅为归属定位，重排 / 复用收益待候选规模上来后再取证。

**阻塞根因**：台账 accept 明确门槛——骨架期每 OpKey 候选稀少，重排无可测收益，不提前优化。bench lat/thr 归档已通（32 条）、计数基线已通，但热路径改动须先在计数 / bench 上取证收益；top-p 排序与策略排序属语义必需，不在去重范围内。

**解锁前置**：① 候选规模上来后，计数 / bench 取证重排收益；② running 原地分区替代 drain 重建，先给分配计数对比；③ 基线接通前不报提速倍数。

**#82 复核（2026-12-02）**：选核候选仍每 OpKey 1–2 个；`ordered` 的 `candidates.to_vec()` 是 Arc 引用计数浅克隆（非内核本体拷贝），为 `sort_by` 所需可变有序副本；`strategy_chain().to_vec()` 仅复制 1–3 个策略枚举。二者均为擦除注册表必要的所有权副本，候选规模未上来前无可测重排收益，维持 YAGNI 不提前优化。

**验收口径**：选核有序候选按 OpKey 复用、不每次 run 重排；waiting / running 原地分区替代 drain 重建；两条改动均附计数或 bench 取证。

**动工终审（本轮逐条款裁决）**

- **语义必需排序，不在去重范围**：`sampler.rs:220` top-p 幸存集降序是累计概率语义；`scheduler.rs:102` Priority、`:109` CacheAware waiting 策略排序是调度策略语义，均保留。top-k 已用 `select_nth_unstable_by`（`:207`），非全量排序，无冗余。
- **可选优化点（待基线，本轮不动）**：`scheduler.rs:85-96` `kept_running` 经 `running.drain(..)` 重建，可改 `retain_mut` 原地分区省一个 Vec；`registry.rs:484` 策略位次与输入无关、理论上可按 OpKey 缓存，但 `autotune_cost` 依赖 inputs 每 run 变，不能整表缓存。两者都须先在计数 / bench 基线上取证收益。
- **本轮可独立 ship 的生产改动：0**。计数观测 `dispatch_select` 10.0 allocs/轮 / 81 B、`sampler_sample` 4.0 allocs/轮 / 180 B，规模近零且逐轮线性、无累积；候选稀少阶段重排 / 复用无可测收益，按 accept 门槛不提前优化、不报提速倍数。

**风险（risk2）**：缓存有序表在候选注册变更后失效；原地分区必须保持原顺序语义。

## 4. 依赖图谱与动工顺序

```text
A1 真机 FFI 句柄 / 执行链路贯通
   └─→ A3 单态轨 ↔ 擦除视图装配桥（桥需要真实 Context/句柄/后端张量）
          └─→ E1 eps 属性下沉（属性透传通道走 A3 的桥）

D1 缓冲池 / 原地写出 ──┐
                       ├─ 共享缓冲池设计，待 phase2 链路贯通 + 计数/bench 基线取证
D4 热路径去重复用 ─────┘
```

- A1 是底层地基；A3 是中间接缝；E1 搭 A3 的属性通道。
- D1 / D4 属 phase3，必须等链路可跑、基线可测后才允许动热路径；D1 池化与 D4 复用共享缓冲池设计。
- 建议动工顺序：**A1 → A3 → E1 → D1 / D4**。

## 5. 可达性裁决矩阵

| 条目 | 骨架期可达生产改动 | 解锁外部条件 | 前置依赖 | gate |
| --- | --- | --- | --- | --- |
| A1 | 0（主机参考链路 e2e 已闭环；真机句柄 / 占位清零阻塞） | 真机 / 参考栈 FFI 句柄生命周期落地 | — | fmt/clippy/test |
| A3 | 0（两端签名就位，桥未写；#82 复核生产仍无 `impl Backend` 关联张量，native 走擦除 `Kernel` 轨；G1–G6 分解见 §3.2） | 设备缓冲常驻化（Foreign 句柄落库）+ 首个生产 `Backend::Tensor<E>` 对象 | A1 + D1（缓冲族） | fmt/clippy/test |
| E1 | 0（`from_f64` 可绕 precision cast，但反向依赖 / 净增行 / 归属未定，通道未通） | 擦除态属性通道 | A3 | fmt/clippy/test |
| D1 | 0（无池接线、无原地写出签名） | 缓冲池 + `&mut [E]` + 计数基线 | A 链贯通 | fmt/clippy/test/bench |
| D4 | 0（候选稀少，重排无可测收益） | 计数 / bench 基线取证收益 | A 链贯通 | fmt/clippy/test/bench |

## 6. 存档边界与铁律约束

- 本文档为动工前存档凭证，不替代台账 `.cargo/agent/agent.toml` 的 accept / touches / gate 定义；条目口径冲突时以台账为准。
- 生产改动须逐批独立 ship、可回滚；wire / perf 任务 `net_lines = 0`，clean / sink 须净减。
- 禁止：加新依赖、裸 `#[test]`、`#[allow]` 压告警、改测试断言、改 `reference.rs` 数值语义。
- 计数归档当前无优化动作消费，YAGNI；是否补对称计数归档模块待 D1 / D4 动工前再裁决。
- 五条待办的环境复测项、接线前提与验收打勾项见 [`phase2-unblock-checklist.md`](phase2-unblock-checklist.md)。
