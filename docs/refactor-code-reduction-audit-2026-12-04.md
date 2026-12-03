# 全仓深度重构减码盘点与方案（2026-12-04 round61）

> 目标：在纯 std（仅 `toml` / `sha2` 生产依赖）、无 `unsafe`、分层单向依赖、对拍资产不删的硬约束下，
> 用契约抽象 / 泛型 / 配置化 / 既有宏范式压缩重复样板，提升复用与命名规范。
> 改动全部留工作树，不 commit；每条落地均以 `cargo clean` 重建两口径回归 + clippy 0/0 + fmt clean 为准。

## 1. 基线快照（实测，clean 重建）

| 口径 | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| lib（default） | 1071 | 0 | 7 |
| lib（`remote-tls,remote-hole`） | 1071 | 0 | 7 |
| bin `llm` | 68 | 0 | 0 |
| clippy lib / bin | 0 error / 0 warning | | |
| fmt `--all --check` | clean | | |

行数拆分（逐文件按首个 `#[cfg(test)]` 行切分，122 个 `.rs`）：

| 类别 | 行数 |
| --- | ---: |
| 生产代码 prod | 35752 |
| 测试代码 test | 23145 |
| 注释 | 4960 |
| 空行 | 5418 |
| 合计 | 58897 |

### 1.1 按模块生产 / 测试分布（Top）

| 模块 | prod | test |
| --- | ---: | ---: |
| src 顶层（reference / graph / profile / codec 等） | 8450 | 5121 |
| device | 3910 | 3872 |
| std | 3594 | 1394 |
| train | 2802 | 1888 |
| nn | 2726 | 1897 |
| weight | 2715 | 1638 |
| format | 2677 | 2194 |
| cli | 2041 | 1036 |
| dtype | 1761 | 626 |
| engine | 1362 | 1318 |
| compress | 1119 | 551 |
| prof | 694 | 306 |
| tile | 595 | 562 |
| shape | 436 | 186 |
| api | 282 | 187 |
| data | 272 | 205 |
| alloc | 239 | 93 |
| tensor | 77 | 71 |

### 1.2 生产 Top 单文件

| 文件 | prod | test | 性质判断 |
| --- | ---: | ---: | --- |
| `nn/layers.rs` | 1914 | 1041 | 层族；激活 / 归一化族已宏化，剩余容器 / 状态层为独立前向语义 |
| `device/driver.rs` | 1623 | 2669 | 七后端 FFI 桥；L3/L4 端口已宏化（`dl_ports`/`native_l3`/`native_l4`/`dl_ctx`） |
| `device/registry.rs` | 1420 | 694 | 五档案族；合并已泛型 `merge_by_key`，装配壳 / 校验仍各写 |
| `dtype/codec.rs` | 1158 | 410 | 量化块编解码实质算法（Q8_K / Q4_K 等），非同质样板 |
| `format/container.rs` | 1152 | 325 | 档案容器装配与字段校验 |
| `train/loss.rs` | 952 | 413 | 配置化范本：`LossKind` + `LossConfig` + 叶子纯函数 + `LossSet` |
| `format/stream.rs` | 774 | 470 | 流式装载实质逻辑 |
| `train/optimizer.rs` | 663 | 284 | 配置化范本：枚举 + 配置对象 + 工厂 |
| `weight/mod.rs` | 635 | 356 | 权重目录 / LRU / 分片实质逻辑 |
| `device/framework.rs` | 562 | 373 | 编译门控 / 绑定元数据 |
| `cli/wire.rs` | 527 | 253 | 线协议（上轮已归并） |
| `std/zip.rs` | 519 | 134 | 压缩容器实质逻辑 |
| `cli/protocol.rs` | 517 | 328 | 通信后端装配（上轮已归并） |
| `train/scheduler.rs` | 510 | 219 | 配置化范本 |

## 2. 业界范式对照与本仓约束

### 2.1 标杆做法

- **Burn**：后端能力收敛到 `Backend` trait，算子 / 张量经泛型 `B: Backend` 静态分派；配置与模块用
  `#[derive(Config)]` / `#[derive(Module)]` 过程宏自动生成装配、`init(device)` 工厂与 trait 实现，
  把族样板交给代码生成。参考：burn.dev 文档与 `burn` crate 源码。
- **enum_dispatch**：把一组实现同一 trait 的类型包进枚举，由宏生成 `match` 分派，消去 `dyn` vtable
  与每类型手写分派壳。
- **Rust 分派取向**：能静态泛型处优先静态分派；仅在需要运行时擦除（后端选型、档案反序列化）处用
  trait object / 枚举分派。

### 2.2 本仓落地约束（决定能采用哪些范式）

- 纯 std 生产依赖，仅 `toml` / `sha2`；**无过程宏、无 serde derive**，因此 Burn 的 `derive(Config/Module)`
  自动生成不可直接照搬，只能用手写 `macro_rules!` + 公共泛型 helper + 档案化枚举 / 工厂达到同等收敛效果。
- bin / lib 可见性硬约束：`pub(crate)` 项对 bin 不可见；lib 测试夹具不进 rlib，bin 侧需内聚夹具。
- 不引第三方 RPC / HTTP / FFI；跨进程集合、NCCL/MPI、线程池、鉴权为桩，不编伪实现。
- 测试对拍资产（23145 行）按既定口径保留，不纳入减量分母。

### 2.3 仓内已可复用的优秀范式

- **配置化三件套范本**（`train/loss.rs`、`train/optimizer.rs`、`train/scheduler.rs`）：
  封闭轴枚举 + 配置 struct（超参下沉）+ 叶子纯函数 + 组合器 + `build()` 工厂。可向 nn / device / format 族推广。
- **既有 `macro_rules!` 清单**（已回收的同质族，勿重复造）：

| 宏 | 位置 | 覆盖族 |
| --- | --- | --- |
| `name_enum!` / `open_enum!` / `open_label!` | `std/name.rs` | 封闭 / 开放枚举规范名双向映射 |
| `scalar_impl!` / `float_impl!` | `std/scalar.rs` | 标量精度族 |
| `cursor_prims!` / `writer_prims!` | `std/wire.rs` | 游标 / 写出原语 |
| `leaf_store!` / `stateless_layer!` / `norm_layer!` | `nn/layers.rs` | 层存储 / 无参数激活 / 权重归一化族 |
| `dl_ports!` / `native_l3!` / `native_l4!` / `dl_ctx!` | `device/driver.rs` | 后端端口 / 套件 / 上下文族 |
| `ref_binary!` / `ref_unary!` / `unary_activation!` / `ref_kernel_factory!` | `reference.rs` | 参考内核二元 / 一元 / 激活 / 工厂族 |
| `le_read!` / `le_put!` | `compress/wire.rs` | 小端读写族 |
| `gated_features!` | `device/framework.rs` | 编译门控族 |
| `bad!` / `int_source!` | `std/error.rs` / `std/toml.rs` | 错误构造 / 整数来源 |
| `rstest!` / `bench_case!` | `test.rs` | 测试用例 / 基准夹具 |

## 3. 重复面热点分级

样板信号实测：`from_table` 14、`validate` 40、`impl Default` 27、`as_str` 5、`from_name` 5、
`match self` 分布于 29 个文件。重复 `fn` 名（`new/name/kind/apply/forward/validate` 等）经核对
多为 trait 方法，非同签名自由函数，不可简单下沉。

### 3.1 P0 — 零功能风险（复用 / 命名 / 死件 / 余隙）

| 项 | 锚点 | 动作 | 风险 |
| --- | --- | --- | --- |
| 未引用私有件排查 | 各模块 `fn` / 结构体 | 编译期 unused 线索 + 引用图核对，确属死件再删；pub 件对外保留 | 低 |
| 跨族重复小 helper | std 基座 | 同实现自由函数下沉 `std`，两侧改引用 | 低 |
| 命名对齐 | 全仓 | 含糊缩写 / 不一致蛇形名对齐仓内规范；`comm` 类旧名收口 | 低 |
| clippy / fmt 余隙 | 两口径 | 消 `len_without_is_empty` 类余隙，fmt clean | 低 |

### 3.2 P1 — 同质族样板收敛（同族宏 / 泛型装配壳）

| 项 | 锚点 | 动作 | 风险 |
| --- | --- | --- | --- |
| 档案装配壳泛型化 | `device/registry.rs` 五 Archive `from_table` | 抽 `assemble_entries` 泛型 helper：reject_unknown → meta → entries → validate | 中低 |
| 封闭枚举补套名宏 | 仍手写 `as_str`/`from_name` 的单元枚举 | 补齐 `name_enum!`，名表单源 | 低 |
| 同质叶子层归宏 | `nn/layers.rs` 剩余手写同族层 | 符合 `stateless_layer!`/`norm_layer!` 形状者归宏；容器层保留手写 | 中 |

### 3.3 P2 — 结构性复用（泛型基 trait / 工厂收敛）

| 项 | 锚点 | 动作 | 风险 |
| --- | --- | --- | --- |
| 档案泛型基 trait | 五 Archive | 抽 `ArchiveEntry` 基：`key` / `validate_entry` / `merge`；Archive 持 `Vec<E: Entry` | 中高，逐族对拍 |
| 配置工厂对齐范本 | nn / device / format 手写装配 | 收敛到「枚举 + 配置 struct + `build()`」三件套 | 中高 |
| 分派壳枚举化 | 运行时擦除处的 `dyn` 分派 | 同质实现族评估枚举分派消 vtable 样板 | 中 |

## 4. 减量可达性的诚实评估

- **测试 23145 行不进减量**：对拍资产，口径上不可砍。
- **生产 35752 行的构成**：七后端 FFI 桥、量化 / 格式块编解码、参考内核 adjoint 规则、档案字段与
  不变量校验、图 / VM / 形状推导、训练回路——这些是实质功能与算法，不可靠抽象无损压缩。
- **前几轮已回收**：层、标量、线读写、后端端口、参考内核二元一元、枚举名、档案合并等同质族已由
  25 个宏与 `merge_by_key` 等泛型 helper 收回。
- **剩余可无损回收面**：跨族装配壳 / 小 helper、未宏覆盖的同质 impl、命名与死件清理，估算落在
  生产行的低双位数百分点；**在不删功能、不删对拍测试、不编伪实现的前提下，整体降 50% 不可达**。
  强行压到 50% 只能删后端适配、算法内核或对拍用例，违背既定安全口径。
- 落地以「每族可验证减量 + 全绿回归」闭环，不凑百分比数字。

## 5. 多维评分自检（现状基线，10 分制）

| 维度 | 现状分 | 依据 |
| --- | ---: | --- |
| 架构抽象 | 8 | 端口 trait 中立、concrete 落 bin；后端 / 算子经 trait 泛型；档案族尚无统一泛型基 |
| 配置化 | 7 | train 三族已是枚举+配置+工厂；device/format/nn 部分装配仍手写 |
| 功能闭环 | 8 | 训练反传、图 lowering、选核、远程分片、通信回环闭合；跨进程集合 / 治理为桩 |
| 性能 | 7 | 分锁、前缀帧、参考内核对拍；零拷贝 / 连接池 / 批量归约未优化 |
| 可验证对拍 | 10 | lib 1071 + bin 68 全绿，clean 重建两口径 |
| 安全边界 | 10 | 形状 / 坐标 / 尾字节 / dtype 前置对账；无 unsafe；锁 poison 映射 |
| 精简度 | 7 | 同质族已宏化；档案装配壳、少量手写 impl 仍有重复 |
| 测试覆盖 | 8 | 对拍覆盖主干；窄浮点、设备侧句柄、高维形状路径用例偏薄 |
| 文档同步 | 9 | 台账回执 + CLI README 已同步；本轮方案文档待落地后回填 |
| 分层依赖 | 10 | bin→lib 单向，lib 不引 bin；端口契约在 api |

## 6. 落地顺序与回归口径

1. P0（#237）：死件 / helper / 命名 / 余隙，先做最低风险回收。
2. P1（#238）：档案装配壳泛型化、枚举名宏补齐、同质层归宏。
3. P2（#239）：档案泛型基 trait、配置工厂收敛、分派壳枚举化。

每步回归：`cargo clean` → `cargo test --lib` → `cargo test --lib --features remote-tls,remote-hole`
→ `cargo test --bin llm` → `cargo clippy --lib` / `--bin llm` → `cargo fmt --all --check`；
回执回填台账 §19.46 起。

## 7. 本轮实测探查记录（round61）

### 7.1 P0 死件排查结论

- `cargo clippy --lib` / `--bin llm` 0 warning，编译期私有未用件已清；全仓无注释掉的代码块。
- 残留 `#[allow(dead_code)]` 均为 feature 门控槽位或后续编排接线预留切口（driver 七端、
  reference host 编排槽、cli 三文件后端装配位），注释已注明用途，**不可删**——删后零后端构建告警，
  且是 P1-D4 / CLI 入口接线点。
- 重复 `fn` 名（`new/name/kind/apply/forward/validate` 等）经核对均为 trait 方法，非同签名自由函数，
  不存在可直接下沉的重复实现。

### 7.2 P1 薄壳泛型化实测：减行为负，已回退

对 `device/registry.rs` 五族 Archive 的 `from_table` 同构装配壳（reject_unknown → validate_meta →
table_array 解析 → validate）抽泛型 `assemble_entries`：

- 四族（Framework / Driver / Firmware / Kernel）各 7 行壳 → 9 行调用点；新增 helper 17 行。
- 实测 `registry.rs` 生产行 1420 → 1441（净 +21）；全仓 prod 35752 → 35781。
- 结论：**薄壳在 Rust 里函数调用多行展开 + helper 本体 > 被消除的三行副本**，泛型单源复用成立，
  但行数不划算；按「极致精简 / 减码优先」口径已整体回退，registry 回到 1420 行，编译与回归全绿。
- DeviceArchive 因 `[active]` 段与条目级未知键拒绝在闭包内，结构不同构，未纳入抽取。

### 7.3 大族剩余代码性质判定

| 族 | 剩余生产体 | 是否可再压 |
| --- | --- | --- |
| `reference.rs` adjoint | 21 个单元 struct + `impl Adjoint`；通用下钻 `reduce_grad` / `mul_grad_broadcast` / `unary_grad_dispatch` 已抽出；各 `apply` 反向公式各异 | 不可归宏减行；壳仅 struct+name 约 4 行，抽取收益低于宏本体 |
| `nn/layers.rs` | 激活 / 归一化族已由 `stateless_layer!` / `norm_layer!` 覆盖；剩余 Linear / Embedding / 容器 / 状态层为独立前向语义 | 容器与状态层保留手写；同质叶子层再核可归宏 |
| `device/driver.rs` | L3/L4 端口 / 套件 / 上下文已由 `dl_ports` / `native_l3` / `native_l4` / `dl_ctx` 宏覆盖；剩余为七端 FFI 桥实质绑定 | 后端绑定为实质逻辑，不可压 |
| `dtype/codec.rs` | Q8_K / Q4_K 等量化块布局与解压算法 | 实质算法，非样板 |

### 7.4 可正贡献减行的唯一方向

薄壳套抽象不产生正减行；真正能减行的是**物理近重复块合并**（同一函数 / 结构在两处以上抄录），
需逐文件相似度定位后合并为单一实现。下一轮 P1/P2 专项按此方向扫描，不再做薄壳泛型化。

