# format 模块深度重构（round7）：五个职责文件 + 模板方法 + 最大化复用

> 范围：`src/format/` 全量。主线：按职责而非产品名重排文件，并把初版 12 个文件按
> 「同职责合并不拆」收敛为 5 个；抽出五种线格式的共同点复用到 `wire.rs`，减少代码量。
> 命名依据：Google Rust 风格指南「叶子模块按主要职责项命名、扁平布局、单词优先」
> （http://google.github.io/styleguide/rustguide.html）。
> 冻结边界不动：mmap 零拷贝、单张量懒加载、deflate、真实后端 FFI。

## 1. 闸门

| 项 | 优化前 | 优化后 |
| --- | --- | --- |
| `cargo check --workspace --all-targets` | 0 error | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning | **0 warning** |
| `cargo fmt --check` | 通过 | 通过 |
| `cargo test --workspace` | lib 392 / bin 12 / testkit 56(15 ignored) / xtask 19 | lib 403 / bin 12 / testkit 56(15 ignored) / xtask 19，0 failed |
| format 源文件 | 8 个（初版重构 12 个） | **5 个**（扁平） |
| format 生产代码 | 2759 行 | **2297 行（−16.7%）** |
| format 总行数（含测试） | 3640 行 | **3137 行（−13.8%）**，用例 41 → 54 条 |
| format 测试 | 41 条 | 52 条（同主题合并，断言不减；新增 `prefixed_text` / `Cursor::int` / `Record::at` / 非字符串元数据拒绝用例） |

## 2. 诊断：五个适配器在重复同一套东西

| 共同点 | 原状（取证） | 代价 |
| --- | --- | --- |
| 字节读写 | gguf `Cur`（LE/BE 游标）、pickle `Cursor`、l2mf 手写 `cursor += 8` + `le_u64(bytes, cursor)`、archive / numpy 定位读；写出侧 ~40 处 `out.extend_from_slice(&x.to_le_bytes())` | 四套游标语义各不相同；写出样板噪音 |
| 精度码位表 | 三张表 + `wire_by_dtype/wire_by_key` 自由函数 + 每个适配器一份 `ok_or_else` 错误文案；torch `STORAGE_DTYPES` 另写双向 `find_map` | 查找逻辑 4 份，错误文案 4 份 |
| 数据段布局 | safetensors 紧凑、gguf 段起点对齐、l2mf 段与条目均对齐，三个写循环各写一遍 | 同一几何三种写法 |
| 读前校验 | l2mf `validate_intervals` + 重名 + 越界 + 校验和；safetensors 只查单条越界；gguf 只查单条范围 | **safetensors / gguf 不拒绝重叠区间与重名张量**（静默覆盖） |
| 条目装配 | `insert_view`（三处）/ 手工 `WeightEntry` + quant（gguf / l2mf） | 同一装配两种路径 |
| 读写流程 | 三个单流格式各写一遍「解析索引 → 切片 → 入包」「规划 → 偏移 → 头 → 数据」 | 主干逻辑无法统一加判据 |

文件名层面：`safetensors.rs / gguf.rs / torch.rs / numpy.rs` 以第三方产品名命名，
`l2mf.rs` 以自有格式名命名；目录看不出各文件的职责差异。

## 2b. 初版 → 终版：12 文件收敛为 5 文件

初版把原语拆成 `bytes / dtype_table / layout / record`、单流族拆成 `stream/{mod,json,kv,manifest}`、
容器族拆成 `container/{mod,pickle,array}`：职责边界清楚，但同类小文件过多、`use` 与模块文档重复。
终版按「一个文件 = 一个职责域」合并，并补上初版漏掉的复用点：

| 终版文件 | 合并自 | 新增复用 |
|---|---|---|
| `wire.rs` | `bytes` + `dtype_table` + `layout` + `record` | `prefixed_text`（长度前缀文本段一次判上限 / 越界 / UTF-8）、`Cursor::int`（任意宽度符号扩展整数，吃掉 pickle 自写 `read_uint / widen`）、`Cursor::dims / Writer::dims`、`Record::at`（长度由精度 / 形状推出）、`byte_extent`、`json_str_map / str_map_from_json / json_usizes`、`MAX_PREALLOC` |
| `stream.rs` | `stream/{mod,json,kv,manifest}` | `data_start` 收尾校验共用；safetensors 头与 L2MF 清单走 `prefixed_text`；GGUF 张量 / L2MF 条目走 `dims`；元数据走 `json_str_map` |
| `container.rs` | `container/{mod,array}` + pickle 适配器 | `Archive::data_where` 取代 `data_suffix / member_any / storage_bytes` 三个方法；npy 成员走 `Record::at / byte_extent`；`MAX_PREALLOC` 共用；测试夹具改用生产 `build_stored`（删两份手搓 ZIP 构造器） |
| `container.rs` 内联 `mod stackvm` | `container/pickle` 的 `mod vm` | `Cursor::int`；`strides` 一份同时服务读侧连续性判定与写侧步长；`Rebuilt.len` 删除（由 `Record::at` 推出） |
| `format.rs` | 五个适配器里散落的线参数常量 | 魔数 / 版本 / 索引段上限 / 对齐 / 校验和 / 成员命名收进 `.cargo/format.toml`，`spec(kind)` / `limits()` 单源；`Layout::of` 取代 `PACKED` + `aligned` 两个构造器 |

栈机最终并入唯一消费者 `container.rs`（内联 `mod stackvm`，能力清单边界由模块文档与 opcode 表说明），
腾出的文件名 `format.rs` 给与 `.cargo/format.toml` 同名的档案装载器——文件名与它装配的档案一一对应。

## 3. 设计模式选型

| 模式 | 落点 | 为什么是它 |
| --- | --- | --- |
| Facade + Registry | `mod.rs`：`WeightCodec` 契约、`FormatKind → Arc<dyn WeightCodec>` 注册表（既有，契约改名 `WeightFormat → WeightCodec`） | 上层只依赖门面；新增格式登记一次 |
| **Template Method** | `stream/mod.rs`：`StreamIndex` 钩子（`decode_index / encode_index / records / layout`）+ blanket `impl<T: StreamIndex> WeightCodec for T` | 单流直编的拓扑 `[头][索引][对齐][数据段]` 固定，差异只在索引编解码；模板强制「校验前不切片」「布局后写索引」的不变量，适配器无法绕开 |
| Strategy | `wire::Layout { segment, entries }`；`StreamIndex::layout(bag)` 默认取档案规格，可按文件级参数（L2MF 清单 / GGUF KV 对齐）覆盖 | 对齐是可替换的算法，不是写死的常量 |
| Configuration（外置参数） | `format.rs`：`.cargo/format.toml` → `Spec` / `Limits`，`spec(kind)` / `limits()` 供全部适配器取参数 | 线参数会随上游版本演进，算法不会；分开放才能改档案不改代码，且缺键回退内置默认保证离线可用 |
| Table-Driven | `wire::DTypeTable<K>`：`encode / decode / code / dtype`，错误带格式标签 | 一张表两方向，杜绝双 `match` 漂移 |
| Serializer primitives | `wire::Cursor`（LE/BE、带标签越界错误、任意宽度 `int`、`usize()/dims()/text_len_u64()/line()`）、`wire::Writer`（链式小端写出、`dims`） | 把「读一个整数并推进」收成一个调用 |
| Adapter | `stream::{JsonIndex,KvIndex,ManifestIndex}`、`container::{PickleContainer,ArrayContainer}` | 每条线格式一个适配器；容器族共享 `container.rs` 的 ZIP 核心 |

容器族（torch / numpy）未套模板：成员语义不同构（pickle 索引引用其他成员 vs `.npy` 成员自包含），
强行抽模板只会得到「`Archive::parse` + for」的空壳，留待第三种同构容器出现再评。

## 4. 文件重排（职责命名，扁平）

| 旧文件 | 终版 | 职责 |
| --- | --- | --- |
| `primitives.rs` + 三张散落码位表 | `wire.rs` | 字节 / 码位 / 记录 / 布局 |
| `safetensors.rs` / `gguf.rs` / `l2mf.rs` | `stream.rs` 三个内联适配器 | JSON 头表 / 类型化 KV / Manifest 条目表 |
| `torch.rs` | `container.rs::PickleContainer` + 内联 `mod stackvm` | 成员语义 / 索引成员解释器 |
| `numpy.rs` / `archive.rs` | `container.rs` | 自描述数组成员 / ZIP 核心 |

目录即族：`stream` = 单流直编（`CodecCategory::Flat`），`container` = 多成员容器（`Archive`）。
格式身份只留在 `FormatKind` 与适配器类型名，不进文件名。

## 5. 顺带修正（由模板统一判据带来）

- safetensors / gguf 读入现在与 L2MF 同判据：重名张量、区间倒置 / 重叠、越出数据段一律拒绝（新增用例
  `safetensors_rejects_overlapping_and_duplicate`、`gguf_rejects_duplicate_tensor_names`）。
- L2MF 清单 `checksum_algo` 非 `fnv1a32` 显式拒绝（原先忽略后仍按 FNV-1a 校验）。
- pickle 写出改为 torch 线序的 `N`（None）占位；原先写出 `\x88/\x89`（POP / POP_MARK）并靠栈机把它们当占位
  才能自洽，真实 torch 文件里的 `N` 反而会被判 `unsupported`。现 `N` 入栈占位，`POP / POP_MARK` 按语义丢弃。
- 写出契约统一为追加语义：各适配器在独立缓冲装配整份档案后追加（原 torch / numpy 为覆盖 `*out = `；
  单流格式直接写入 `out` 时数据段起点会随前缀漂移）。
- `WeightFormat → WeightCodec`；`Archive::storage_bytes`（torch 专属命名知识）移回 `container/pickle.rs`。

## 6. 减码与结构收益

- 源文件 8 → **5**（初版 12）：`mod / wire / stream / container / format`。栈机并入 `container.rs`，
  `format.rs` 承接档案装载，文件数不增。
- 行数口径（实测）：生产代码 2759 → **2297**（−16.7%），总行数 3640 → **3137**（−13.8%），
  且能力是**增加**的（零拷贝读入、真实 CRC-32、秩限额全覆盖、写出单次拷贝）。
  减码来自两处：① 去重复 + 档案外置（码位表 / 线参数 / 内置规格全部进 `.cargo/format.toml`）；
  ② **通用基座下沉 std**（字节原语 → `std::wire`，ZIP 容器几何 → `std::zip`），
  format 只留权重语义。剩余行数是五种线协议各自的索引算法 + 受限 pickle 栈机，无第二份可合并。
- 本轮进一步减码动作：四张精度码位表（约 200 行常量）迁入档案；`Spec::builtin` 删除，
  内置层与覆盖层改为**表合并后单路解析**；Manifest 七字段 DTO 收成 `Manifest(Json)`；
  GGUF 标量读取表驱动；npy 头字典改用仓内 JSON 解析器（删四个自写扫描器）；
  ZIP `sizes` + `entry_disk` 合并为一次 `wide_fields`；错误构造收敛到 `bad!` 宏。
- 四套游标 → 一套 `Cursor`（含任意宽度整数）；~40 处 `to_le_bytes` 拼装 → `Writer` 链式调用；4 份码位查找 + 错误文案 → `DTypeTable`。
- 三处「长度前缀文本段」判据 → `prefixed_text`；三处「按精度 / 形状推长度」→ `Record::at`；三个写循环 → `Layout::segment`；三条读主干 → `stream::read` 一条。
- ZIP 成员查找三方法 → `data_where`；两份手搓 ZIP 测试构造器 → 复用生产 `build_stored`；pickle 两份步长逻辑 → `strides`。
- 新增格式只需：一张 `DTypeTable` + 一个 `StreamIndex` 实现 + 注册表一行。

## 7. 线参数外置（`.cargo/format.toml`）

原状态：魔数 / 版本 / 上限 / 对齐 / 校验和算法 / 成员命名以 `const` 散在五个适配器里，改一个线参数要改代码。

终版：档案登记 `[limits]` 与五条 `[[formats]]`，路径经 `Cargo.toml [package.metadata.paths] format_archive`
→ `meta::ArchivePaths::format` 解析（与 device / profile 等档案同一套约定），`format.rs` 装载：

- 键白名单 `reject_unknown` + `[meta] schema_version` 校验，未知键 / 未知格式名装载期报错；
- `category` 与 `FormatKind::category()` 交叉校验，档案不能把单流格式声明成容器；
- `alignment = 0`、未知校验和算法、魔数码位超一字节显式拒绝；魔数按码位书写（`\u0093` 即字节 `0x93`）；
- 随仓档案 `include_str!` 编译期嵌入为内置层，运行期档案按键**浅合并**覆盖后只走一条解析 / 校验路径；
  档案缺失即随仓行为（用例 `format_archive_absent_falls_back_to_builtin`）。
- 四张精度 ↔ 线码位表（safetensors 名表 / GGUF ggml 码 / npy typestr / pickle storage 类）同样登记在
  `[formats.dtypes]`，代码侧只留 `DTypeTable` 一个查找结构。

消费者：`prefixed_text` 的上限、三个单流适配器的魔数 / 版本校验与写出、`StreamIndex::layout` 默认布局、
L2MF 校验和算法、GGUF 对齐键、容器索引成员名 / 存储前缀 / 成员后缀、预分配与秩上限。
新增 5 条档案用例（随仓档案覆盖五格式、空档案回退、覆盖生效、未知键 / 名拒绝、非法分类与数值拒绝）。

## 8. 未做与边界

- 容器族未抽模板（见 §3）；npy 单文件路径虽是单流拓扑，但与 `.npz` 共用 `FormatKind::Numpy`，留在 `container/array.rs` 内分派。
- 探测仲裁仍在 `weight::probe`；`CodecCategory::{Flat, Archive}` 命名与目录名 `stream / container` 的映射写在 `format/README.md`，未改 weight 层。
- mmap 零拷贝、单张量懒加载、deflate、ZIP64 写出仍冻结。

## 9. 通用基座下沉与性能 / 质量提升（本轮）

**分层**：与权重无关的能力一律归 `std`（纯叶子，不反向依赖 dtype / tensor / device）：

| 新基座 | 从哪来 | 职责 |
| --- | --- | --- |
| `std::wire` | `format/wire.rs` 字节段 | 小端定位读、LE/BE 游标、链式写出器、对齐、FNV-1a32、长度前缀文本段 |
| `std::zip` | `format/container.rs` ZIP 核心 | EOCD / ZIP64 目录、宽字段哨兵、成员定位、分段落盘 + 流式 CRC-32 |
| `std::error::bad!` | `format/wire.rs` 宏 | 全仓格式错误构造单源 |

`std::zip::parse` 的预分配上限由调用方注入（`limits().max_prealloc`），基座不反向依赖档案层。

**性能**：

- 读入零拷贝：`read_file` 的 mmap 块经 `Body::Block` 贯穿五种格式，张量按 `Storage::from_block`
  切片装配；用例 `read_file_maps_every_format_zero_copy` 断言五格式存储均为 `StorageKind::Slice`。
- 写出单次拷贝：`plan` 借用主机字节段（原 `to_vec`）→ `Layout::ranges` 只算区间 →
  `Layout::emit` 直接追加进调用方缓冲；原来「计划拷贝 + 段拷贝 + 档案拷贝 + 追加拷贝」四次全量复制降为一次。
- ZIP 分段落盘：成员按 `[头, 载荷]` 两段写出，numpy 不再拼接整份成员缓冲；CRC 流式计算。
- 区间判据改借用名（`validate_intervals(&[(&str,u64,u64)])`），读入不再逐条目克隆 `String`。
- npy 头字典规范化改线性扫描（原逐逗号回看为 O(n²)）；头补白一次算出（原逐空格 push）。

**质量 / 能力**：

- ZIP 条目写真实 CRC-32（复用 `std::compress::Crc32`）并补本地头尺寸字段，与标准解压工具互通。
- 秩上限收敛到 `check_rank` 单源，**torch 读入新增秩限额校验**（原先只有 gguf / npy 校验）。
- 量化块字段收敛到 `quant_or_zero` 单源（原两处各写一份全零回退）。
- 成员级越界校验保留：torch 存储成员区间先按成员长度校验，再按绝对起点装配，不会越进相邻成员。
