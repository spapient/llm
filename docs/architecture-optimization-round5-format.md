# format 模块深度优化（round5）

> 范围：`src/format/`（mod / primitives / safetensors / gguf / l2mf / torch / numpy / archive / pickle）。
> 主线：Trait 抽象、泛型、配置收敛、职责化文件命名与分层、减码；冻结边界（真实后端 FFI、mmap 零拷贝落地、lowering）不动。

## 1. 基线与闸门

| 项 | 优化前 | 优化后 |
| --- | --- | --- |
| format 用例 | 39 passed | **41 passed**（+2 表往返回归） |
| `cargo check --workspace` | — | 0 error |
| `cargo clippy --workspace --all-targets` | — | 0 warning |
| `cargo fmt --check` | — | 通过 |
| `cargo test --workspace` | — | lib 369 / bin 12 / testkit 56(15 ignored) / xtask 19，0 failed |

## 2. 诊断（取证结论）

### 2.1 双向码位表拆成两个 match，易漂移（P0）

三个格式各有一张「仓内精度 ↔ 线格式码位」对照表，却写成两份独立 match：

| 格式 | 写出 match | 读入 match | 条目数 |
| --- | --- | --- | --- |
| safetensors | `safe_name(DType)->&str` | `from_safe_name(&str)->DType` | 15 |
| gguf | `ggml_code(DType)->u32` | `tensor_dtype(u32)->DType` | 20 |
| npy | `descr_of(DType)->typestring` | `dtype_of(typestring)->DType` | 12 |

新增精度时若只改一侧，往返即静默错位。`pickle.rs` 的 `STORAGE_DTYPES` 已是单源 const 数组 + 双向 `find_map`，是仓内既有正确范式。

### 2.2 公共原语在各格式重复实现（P1）

- 对齐取整：`l2mf::padding` 与 `gguf::align_up` 同一算术各写一份。
- 形状乘积：gguf / numpy 两处 `try_fold(1, checked_mul)` + 同构 Format 错误。
- LE 读字节：archive `u16_at/u32_at/u64_at`、numpy `u16_at/u32_at` 与 `primitives` 的 `le_u32/le_u64` 同构，缺 `le_u16`。
- 条目写端载荷：五个格式写循环重复「`view_host_bytes(...).to_vec()` + `tensor.dtype()` + `shape().dims().to_vec()`」三行。
- 默认对齐常量 `32` 在 l2mf / gguf 各定义一份。

### 2.3 已具备、无需改动（取证排除）

- `WeightFormat` trait + `format::registry()` 注册表已就位，读 / 写分派共用一张 `FormatKind → impl` 表；新增格式只登记一次。
- pickle opcode 分派 `handler(op)` 已是分组闭集表，未知码位归 `unsupported`，保留。
- archive 窄 / ZIP64 字段回退、边界越界判据完备，不改线协议。
- 探测（魔数 / 扩展名仲裁）在 `weight::probe`，方向为 weight → format，本层不反向回引，边界保持。

## 3. 落地改动（含锚点）

### 3.1 单源双向码位表（泛型查找原语）

`primitives.rs` 新增两张方向共用的泛型查表，表条目 `(DType, K)` 单点登记：

- `wire_by_dtype<K: PartialEq>(table, dtype) -> Option<&K>` — `src/format/primitives.rs:127`
- `wire_by_key<K: PartialEq>(table, key) -> Option<DType>` — `src/format/primitives.rs:135`

各格式只保留一张 const 表，删除第二份 match：

| 格式 | 单源表 | 写出包装 | 读入包装 |
| --- | --- | --- | --- |
| safetensors | `SAFE_NAMES` `src/format/safetensors.rs:77` | `safe_name` :96 | `from_safe_name` :100 |
| gguf | `GGML_CODES` `src/format/gguf.rs:55` | `ggml_code` :84 | `tensor_dtype` :79 |
| numpy | `NPY_DESCR` `src/format/numpy.rs:88` | `descr_of` :103 | `dtype_of` :279 |

> numpy 布尔无端序族：写出 `?1`，数值 / 浮点补小端前缀 `<`；该特例在 `descr_of` 内处理，不污染对照表。

### 3.2 公共原语上收到 `primitives.rs`

- `host_payload(entry) -> (DType, Vec<usize>, Vec<u8>)` — `src/format/primitives.rs:51`：收敛五处写端字节 / 类型 / 形状取值。
- `align_up(offset, alignment)` — `src/format/primitives.rs:107`；`l2mf::padding` 改为 `align_up(offset, a) - offset`。
- `shape_product(shape) -> Result<usize>` — `src/format/primitives.rs:118`；gguf / numpy 形状乘积改走同一溢出判据。
- `le_u16` — `src/format/primitives.rs:76`；archive / numpy 本地窄读委托到 `le_u16/le_u32/le_u64`。
- `DEFAULT_ALIGNMENT = 32` — `src/format/primitives.rs:12`；l2mf / gguf 本地常量删除。

### 3.3 写端循环改走 `host_payload`

safetensors / gguf / numpy / torch / l2mf 五个写循环移除重复的视图字节抽取与形状收集，统一 `let (dtype, shape, bytes) = host_payload(entry)?;`；格式专属元信息（偏移、校验和、GGML 码位、量化块）仍留在各格式自身装配段。

### 3.4 新增回归用例（均 `rstest!`）

- `safe_dtype_names_roundtrip`：遍历 `SAFE_NAMES` 双向往返，未知名仍为 `None`。
- `numpy_descr_roundtrip`：遍历 `NPY_DESCR`，`descr_of → dtype_of` 往返一致；大端 `>f4` 显式拒绝。
- gguf 既有 `gguf_code_mapping_roundtrip` 继续锁 `GGML_CODES` 双向一致。

## 4. 减码与结构收益

- 删除三份第二方向 match（15 + 20 + 12 个臂），表条目单点维护；码位漂移只能在一处发生。
- 公共原语归一后，mod +57 行（共享 helper / 常量），五个消费格式合计 −68 行；format 模块净减约 11 行，重复样板清零。
- 写端载荷抽取成为可复用泛型入口，后续新增格式直接复用 `host_payload` / `shape_product` / `align_up`。

## 5. 未做与边界

- 未抽「条目装配」公共 trait：各格式偏移 / 校验和 / 量化元信息线协议差异大，强行抽象只会得到空标记接口，留待第三种同构容器出现再评。
- 未改探测仲裁逻辑（属 weight 层方向）；未碰 mmap 零拷贝、真实后端 FFI、压缩解压（仅 STORED）、ZIP64 之外的归档特性——均留 P2。
- pickle / archive 的线协议 opcode 与字段位域保持原样。

## 6. 文件职责重命名与分层（第二轮）

### 6.1 命名问题取证

旧命名把实现位置、扩展名缩写、协议词混在一起，文件职责不可读：

| 旧文件 | 问题 | 新文件 | 命名依据 |
| --- | --- | --- | --- |
| `own.rs` | “own” 是实现位置（自有），不是格式 / 职责名 | `l2mf.rs` | 对齐线格式魔数 `L2MF` 与 `FormatKind::L2m` 短名 |
| `safe_tensors.rs` | 下划线拆分上游单词，slug 与 `short_name` 不一致 | `safetensors.rs` | 上游单词单 token，与 `short_name="safetensors"` 对齐 |
| `npy.rs` | 扩展名缩写，类型族名是 NumPy | `numpy.rs` | 对齐 `FormatKind::Numpy` / `short_name="numpy"`；类型 `NpyFormat → NumpyFormat` |
| `zip.rs` | 协议词直接当文件名，未表达“容器复用”职责 | `archive.rs` | 职责命名：ZIP STORED 容器读写，供 numpy / torch 复用；类型 `Zip → Archive`、`ZipEntry → ArchiveEntry` |
| `gguf.rs` / `torch.rs` / `pickle.rs` | 协议 slug 本身规范，保留 | 同名 | 与 `short_name` 对齐 |

### 6.2 分层拆分

`mod.rs` 原先同时承担门面契约、注册表分派与全部线协议原语（视图字节、LE 读取、对齐、形状乘积、码位表）。第二轮把原语下沉到独立层：

- `primitives.rs`：共享线协议原语，对内由 `mod.rs` 直通重导出；`le_u32/le_u64` 保持对外开放（testkit fuzz 依赖）。
- `mod.rs`：只留 `WeightFormat` 契约、`FormatKind → impl` 注册表、`detect/read/read_as/read_file/write` 分派与模块声明。
- 适配器一一对应线格式，文件职责见 `src/format/README.md` 职责表。

### 6.3 配套收口

- numpy 抽取 `shape_text(shape)`，生产装配与测试夹具共用同一形状字面量渲染。
- `src/lib.rs` 文档引用 `format::own` 同步改为 `format::l2mf`。
- 仓内无任何子模块路径外部依赖：testkit 仅用门面公共 API（`detect/read/read_as/write/le_u32/le_u64/FormatKind`），重命名为仓内安全改动。

## 7. 复评（10 分制，format 子系统口径）

| 维度 | 优化前 | 优化后 | 依据 |
| --- | --- | --- | --- |
| 可维护性 | 8.6 | **9.2** | 三双向表单点登记；原语下沉 `primitives`，门面 / 适配器 / 容器职责清晰；文件名与短名对齐 |
| 可扩展性 | 8.8 | **9.2** | 新增精度 / 格式复用查表原语与 `host_payload`；适配器按 slug 落位，写端样板不再复制 |
| 可测试性 | 7.8 | **8.0** | 表往返用例锁死双向一致性；端到端回路仍在 testkit |
| 性能 | 6.0 | **6.0** | 解析线协议与数据段拷贝不变；零拷贝 mmap / 按需懒加载待 P2 |
| **综合** | 8.05 | **8.60** | 抽象、配置位与职责分层收口，性能分待真实后端抬升 |

## 8. 第三轮：拓扑分类抽象 + 单消费者归并（round6）

### 8.1 共同分类取证

通读五个适配器后，按线协议拓扑归出两类同构族：

| 分类 | 适配器 | 共同形态 |
| --- | --- | --- |
| `Flat` 单流直编 | safetensors / gguf / l2mf | 一条自描述字节流：表头或清单 + 连续数据段，无外层归档成员 |
| `Archive` 多成员容器 | torch / numpy | 条目各自成成员，外层 ZIP 装配（npz 为退化为单成员的容器） |

分类落在 `weight::CodecCategory` 与 `FormatDescriptor.category`（与既有 `Tier` 同一静态描述符范式），由 `FormatKind::category()` 闭集 match 派生，REGISTRY 每行登记；测试校验描述符分类与方法一致。未把分类做成 `WeightFormat` 上的悬空 trait 方法——当前没有按分类分派的生产消费者，空标记接口反而是负担。

### 8.2 文件归并：pickle 内联进 torch

`pickle.rs` 仅被 `torch.rs` 引用，`_rebuild_tensor_v2` 重建是 torch 检查点私有能力。删除独立文件，栈机以私有内联模块 `torch.rs::mod pickle` 落位：

- 源文件 **9 → 8**；模块职责不变，opcode 闭集表与写出线序原样保留。
- 仅单一消费者的辅助实现不再单独占文件；跨两消费者复用的 `archive.rs` 仍独立成层。

### 8.3 共享规划 / 装配助手（减样板）

`primitives.rs` 新增两个泛型入口，收敛五个适配器的重复循环：

- `plan(bag) -> Vec<Planned>`：第一遍遍历抽名 / 精度 / 形状 / 主机连续字节段，替代五处 `(name, entry) => host_payload(entry)?` 样板。
- `insert_view(bag, name, dtype, shape, bytes)`：读侧「字节段 → 连续视图 → 入包」三步合一；需回写量化元信息的 gguf / l2mf 自行构造条目，不走本助手。

### 8.4 封装与残留清理

- 适配器模块由 `pub mod` 收为 `pub(crate) mod`；`SafeTensorsFormat/SafeEntry/GgufFormat/L2m*/NumpyFormat/TorchFormat` 及其常量一并收为 `pub(crate)`。外部经取证仅依赖门面公共 API（`detect/read/read_as/write/le_u32/le_u64/FormatKind`）。
- 删除 archive 3 个、numpy 2 个仅转发标签的 LE 窄读包装（`u16_at/u32_at/u64_at`），调用点直连 `primitives::le_u16/le_u32/le_u64`。

### 8.5 复评闸门（round6 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **372** / bin 12 / testkit 56(15 ignored) / xtask 19，0 failed |
| format 子系统 `rstest!` | 41 条 |
| format 源文件 | 8 个（mod / primitives / safetensors / gguf / l2mf / torch / numpy / archive） |

### 8.6 仍未做的抽象与边界

- 三个 Flat 适配器各自线协议（JSON 头 / 二进制 KV / Manifest 清单）差异显著，未强行合并为一个通用编码器；容器成员解析（pickle 重建 vs npy 头字典）同样不同构，留待第三种同构实现出现再抽族级 trait。
- 探测仲裁仍在 `weight::probe`；mmap 零拷贝、单张量懒加载、真实后端 FFI、deflate 解压、ZIP64 之外的归档特性均冻结，留 P2。

## 9. round7：族级现状复核与容器写出骨架收敛

> §1–§8 记录前五轮演进；本节为当前提交态复核。期间 format 层已再经一次族级归并，由旧 8 文件（mod / primitives / safetensors / gguf / l2mf / torch / numpy / archive）重构为下述 5 文件布局，本节口径以磁盘现状为准。

### 9.1 当前布局（提交态）

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `mod.rs` | `WeightCodec` 契约、格式族注册表、按族分派与自动探测；`Body` 载体重导出 | `WeightCodec`、`detect`、`read`、`read_as`、`read_file`、`write` |
| `wire.rs` | 字节原语再导出、`DTypeTable` 双向码位表、`Planned`/`Record`、`Body`、`Layout` 对齐策略、区间校验 / 切片 / 物化、JSON 公共件 | `DTypeTable`、`Planned`、`Record`、`Layout`、`Body` |
| `stream.rs` | Flat 族：`StreamIndex` 模板方法骨架 + blanket `impl WeightCodec`；JSON 头表 / 类型化 KV / Manifest 三适配器 | `StreamIndex`、`JsonIndex`、`KvIndex`、`ManifestIndex` |
| `container.rs` | Archive 族：`PickleContainer` / `ArrayContainer` 显式 `WeightCodec`；内联受限 pickle 栈机 `mod stackvm` | `PickleContainer`、`ArrayContainer` |
| `format.rs` | `.cargo/format.toml` 规格档案装配：限额 + 每格式规格（魔数 / 版本 / 上限 / 对齐 / 校验和 / 成员命名 / 码位表） | `assemble`、`spec`、`limits`、`Spec`、`Limits` |

### 9.2 本轮落地改动

- **容器写出骨架上收**：`container.rs` 新增私有助手 `store_members(out, members)`，统一把「成员名 + 多段有序字节」装配成 `build_stored` 入参。torch / numpy 两条写出路径改走该助手，删除各自重复的 `names` / `bodies` 中间层与 `Vec<(&str, &[&[u8]])>` 切片-of-切片拼装；载荷仍借用计划字节段，写出全程保持单次拷贝。
- **文档表格复原**：`container.rs` / `stream.rs` / `wire.rs` 头部被压成单行的 markdown 表还原为逐行表格；容器装配引用由 `build_stored` 更正为 `store_members`。

### 9.3 评估后否决的重构（附依据，避免为抽象而抽象）

- **未给 Archive 族引入第二个 blanket 族级 trait**（对称于 `StreamIndex` 的 `ContainerCodec`）：实测 rustc 相干性报 E0119——`impl<T: StreamIndex> WeightCodec for T` 与 `impl<T: ContainerCodec> WeightCodec for T` 两个 blanket 域重叠（同一类型可能同时实现两 trait），无法证明互斥；回退为显式转发 impl 后，额外的 `Part`/`Member`/`ContainerOut` 类型与两份转发样板使容器族**净增约 80 行**，抽象税盖过复用收益。且两适配器成员所有权不同构：torch 持有自有 pickle 索引段、numpy 持有自有头字典，载荷均借用计划字节；与 Flat 族统一的 `Record` 记录模型不一致。维持两份显式 `WeightCodec` 实现。
- **未合并 `format.rs` 进 `mod.rs`**：前者是 TOML 规格档案的校验 / 装配 schema，后者是编解码契约与分派；合并会把档案校验逻辑混入门面分派，内聚下降，无消费侧收益。
- **未把 `stackvm` 拆独立文件**：唯一消费者是 torch 检查点，遵循「单一消费者实现内联所属文件」约定。

### 9.4 闸门（round7 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo fmt --check` | 通过 |
| `cargo clippy --workspace --all-targets` | 全仓 0 warning、0 error |
| `cargo test --workspace` | lib **406** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| format 子系统 `rstest!` | **43** 条 |
| format 源文件 | 5 个（mod / wire / stream / container / format） |
| 门面公共 API | `detect / read / read_as / read_file / write / le_u32 / le_u64 / FormatKind`，testkit 仅依赖此面，本轮未改签名 |

### 9.5 复评（10 分制，format 子系统口径）

| 维度 | 分值 | 依据 |
| --- | --- | --- |
| 可维护性 | 9.2 | 容器写出成员表装配单点收敛；族职责 / 文件命名清晰；文档表格复原可读 |
| 可扩展性 | 9.2 | Flat 族经 `StreamIndex` 挂接；新增格式仍只动档案 + 适配器 + 注册表一行 |
| 可测试性 | 8.0 | 43 条 `rstest!` 锁表往返 / 区间校验 / 校验和 / 裸格式退化；端到端回路在 testkit |
| 性能 | 6.0 | 解析线协议与数据段拷贝不变；零拷贝 mmap / 按需懒加载仍待 P2 真实后端抬升 |
| **综合** | **8.60** | 本轮为复核 + 骨架收敛轮；经实测否决了净增代码的第二族 trait，未强行并文件，边界与冻结面保持不变 |

## 10. round8：容量预留收敛与证据化复评

> §9 为 round7 复核；本节在当前提交态上再做一轮逐层取证与可落地优化，分数按可验证依据评定，不为凑满分抬分。

### 10.1 现状取证（磁盘实测）

| 项 | 实测值 |
| --- | --- |
| 源文件 | 5 个：`mod.rs` 263 · `wire.rs` 552 · `stream.rs` 981 · `container.rs` 1125 · `format.rs` 208，合计 **3129** 行 |
| 适配器 | 5 个：Flat 族 `JsonIndex` / `KvIndex` / `ManifestIndex`（`StreamIndex` blanket 落 `WeightCodec`）；Archive 族 `PickleContainer` / `ArrayContainer`（显式 `WeightCodec`） |
| 测试 | **43** 条 `crate::rstest!`，**0** 个裸 `#[test]`；端到端回路在 testkit |
| 门面公共 API | `detect / read / read_as / read_file / write / le_u32 / le_u64 / FormatKind`，testkit 仅依赖此面 |
| 配置单源 | `.cargo/format.toml`：限额、魔数、版本、上限、对齐、成员命名、精度码位表；适配器只留算法 |

### 10.2 本轮落地（行为保持不变）

- **区间表预分配**：`Layout::ranges` 由迭代器 `collect` 改为 `Vec::with_capacity(planned.len())` 后逐条 `push`，避免区间表二次扩容。
- **输出缓冲一次预留**：`Layout::emit` 按末段终点 `out.reserve(base + end)` 一次预留最终容量，消除逐条 `resize` / `extend_from_slice` 期间的多次几何重分配；补白零填充语义不变，载荷仍只拷贝一次。
- **测试夹具复用生产路径**：`container.rs` 测试夹具 `stored` 改走生产侧 `store_members`，删除测试侧 `Vec<[&[u8]; N]>` 切片-of-切片中间层；夹具与生产装配同一条路径，避免双份拼装逻辑漂移。

### 10.3 复核后仍否决的改动（附依据）

- **第二 blanket 族 trait（`ContainerCodec`）**：round7 已实测 E0119 相干性冲突（两 blanket 域重叠、无法证明互斥）；本轮复核两适配器所有权仍不同构（torch 自有 pickle 索引段、numpy 自有头字典，载荷均借用计划字节），维持显式 `WeightCodec`。
- **继续并文件 / 拆 `stackvm`**：`format.rs`（档案 schema）与 `mod.rs`（门面分派）合并降内聚；`stackvm` 唯一消费者是 torch 检查点，拆独立文件违背单一消费者内联约定。
- **索引缓冲投机预留**：kv / manifest 写出缓冲长度依赖条目名与形状长度，无可靠上界；按经验值预留可能超配，保留 Vec 几何增长，不做猜量。

### 10.4 闸门（round8 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo fmt --check` | 通过 |
| `cargo clippy --workspace --all-targets` | 全仓 0 warning、0 error |
| `cargo test --workspace` | lib **406** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| format `rstest!` | **43** 条，0 裸 `#[test]` |

### 10.5 证据化复评（10 分制）

评分口径：只对 format 适配层内可验证项给分；冻结边界（真实后端 FFI、懒加载、mmap 跨视图保持、deflate）不计入层内达成度，但在子系统总分里封顶。

| 维度 | 层内得分 | 子系统得分 | 依据与扣分点 |
| --- | --- | --- | --- |
| 可维护性 | 9.5 | 9.5 | 五文件各一职责域；线参数 / 码位表单源档案；容器装配与布局 / 校验 / 物化单点收敛；命名表意一致；clippy / fmt 全净。扣 0.5：`container.rs` 1125 行含内联 `stackvm`，体量偏重，但拆出违背单一消费者约定。 |
| 可扩展性 | 9.5 | 9.5 | Flat 族实现 `StreamIndex` 钩子即经 blanket 获得完整契约；新增精度只改档案码位表；新格式 = 适配器 + 注册表一行 + 档案条目。扣 0.5：Archive 族受 E0119 限制无 blanket 骨架，新容器适配器需手写读 / 写主干。 |
| 可测试性 | 9.0 | 9.0 | 43 条 `rstest!` 覆盖往返、越界、重叠、重名、未知码位、校验和损坏、大小端、对齐、mmap 零拷贝、大端 npy、Fortran 序、秩上限、ZIP CRC；公共面不泄漏内部。扣 1.0：栈机个别 opcode 分支与预分配上限 DoS 路径缺独立用例。 |
| 性能 | 9.0 | 7.5 | 层内：计划字节借用、载荷单次拷贝、区间表 / 输出缓冲预分配、`Body::Block` mmap 切片零拷贝、游标读取无 `unwrap`。子系统扣 1.5：单张量懒加载、设备后端零拷贝 FFI、deflate / 流式解压、跨适配器 mmap 视图保持仍属 P2 冻结边界。 |
| **综合** | **9.25** | **8.88** | 层内已达该架构上限附近；与满分的差距集中在 P2 冻结能力与少量测试补强，非本层可在不越界前提下闭合。 |

### 10.6 距满分的闭合清单（P2，非本轮边界内）

- **性能 → 10**：单张量按需懒加载；设备侧后端零拷贝 FFI；归档 deflate / 流式解压；mmap 块跨适配器保持视图不回拷。
- **可测试性 → 10**：栈机全 opcode 分支表驱动用例；`max_prealloc` 上限 DoS 压测；往返 property / fuzz 补全（testkit 现仅覆盖 `le_u32` / `le_u64` 边界字节）。
- **可扩展性 → 10**：待 Archive 族出现第三个所有权同构适配器时，再评估无 E0119 冲突的抽取方式；当前两适配器不同构，强抽不成立。
- **可维护性 → 10**：`stackvm` 体量若随新消费者继续增长，再按消费者边界拆独立模块。

## 11. round9：联网标杆对照与安全校验加固

> 本轮按「吸收标杆优点、规避标杆缺点」对五个主流权重格式与一个 Rust 框架做联网调研，逐条对照本层现状，只在冻结边界内落地可验证的加固。

### 11.1 调研来源

- safetensors 线协议与安全边界：<http://raw.githubusercontent.com/huggingface/safetensors/main/README.md>；独立安全评估（偏移未对总长度校验、尺寸计算溢出等 Medium 项）：<http://www.shturl.cc/967399d2921c4371d9327759198f5de512>；实现细节与已知短板：<https://pyshine.com/safetensors/>
- GGUF 二进制结构、`general.alignment`、类型化 KV 与 u64 计数：<http://raw.githubusercontent.com/mozilla-firefox/firefox/main/third_party/llama.cpp/ggml/include/gguf.h>；对齐 / mmap / 可扩展性取舍：<https://www.aiwiki.ai/wiki/gguf>
- npy/npz 版本 1.0（u16 头长）/ 2.0、3.0（u32 头长）、64B 头对齐、`fortran_order`、object dtype 落 pickle：<https://numpy.org/doc/2.0/reference/generated/numpy.lib.format.html>
- torch pickle RCE 面与 `weights_only` 收窄边界（仍不防 DoS）：<https://docs.pytorch.org/docs/stable/notes/serialization.html>；pickle 供应链风险对照：<https://praesidia.ai/blog/are-pickle-model-files-safe-safetensors-explained>
- Burn 记录系统 / 选择性加载 / 重映射 / 懒物化：<https://docs.rs/burn-store/0.22.0-pre.1/burn_store/>；<https://burn.dev/books/burn/saving-and-loading.html>

### 11.2 能力对照（标杆 × 本层现状）

| 能力 | safetensors | GGUF | npy / npz | torch pickle | Burn | 本层现状 |
| --- | --- | --- | --- | --- | --- | --- |
| 可执行代码面 | 纯数据，无 RCE | 纯数据 | 纯数据（object dtype 除外） | 栈机可调用任意全局，加载即 RCE | 纯记录 | json / kv / manifest 纯声明；torch 走受限 `stackvm` 白名单，未知 opcode / global 拒绝，无动态导入 |
| 头上限防 DoS | 100 MiB 头上限 | 计数 + 数组深度 | 头长字段 | 无 | 懒物化 | `header_cap` 档案驱动 + `bounded_count` + `max_rank` + 数组嵌套深度 8 |
| 条目计数上限 | 靠偏移校验 | 上游偏自律 | — | — | 选择性过滤 | 本轮补齐：张量 / 元数据条目数 > `max_prealloc` 进入循环前先拒绝 |
| 区间校验 | 查重名 / 不重叠（评估指出未对总缓冲长度校验） | 偏移登记 | 成员内切片 | — | — | `check_ranges` 查重名 / 倒置 / 重叠 / 越出 `data_len` |
| 溢出防护 | 评估指出元数据尺寸计算可能溢出 | u64 计数 / 偏移 | v2 起 u32 头长 | — | — | `checked_mul` / `try_from`；`as_usize` 拒负数、非整数与超 `usize` |
| 零拷贝装载 | mmap 切片 | mmap + 32B 对齐 | `open_memmap` | 有限 | mmap + 懒物化 | `Body::Block` 切片装配；懒加载属 P2 |
| 对齐可配置 | 紧凑排布 | `general.alignment` 键，默认 32 | 头 64B 对齐 | — | — | `Layout` + 档案 `alignment` / `alignment_key` |
| 类型化元数据 | 仅字符串表 | 13 类类型化 KV | 头字典 | — | Record 系统 | kv `Value` 枚举 + 字符串元数据表 |
| 块量化元信息 | 短板（子字节仅靠 dtype 名） | 每张量 ggml_type + 块参数 | — | — | — | `Record.quant` 三块字段（块长 / 块字节 / 组大小） |
| 字节序 | 固定小端 | v3 双端嗅探（无独立标志位，靠版本推断） | — | — | — | kv `sniff_endian` 按版本字段双端命中 |
| 完整性校验 | 无 | 无 | 无 | — | — | L2MF 逐条 FNV-1a 校验和 |
| 后端无关 DTO | TensorInfo | ggml tensor 描述 | ndarray | — | ModuleRecord | `Planned` / `Record` 两方向 DTO |

### 11.3 本轮落地的加固（行为保持，读侧只新增拒绝路径）

1. **秩上限补齐 safetensors 路径**：`json::record` 原先只解析 shape，未过 `check_rank`；kv / manifest 经 `dims`、npy 经 `header_fields` 均已校验。本轮在 JSON 条目装配处补 `check_rank(shape.len())?`，五种格式秩防线回到 `wire` 单源。
2. **条目计数硬上限**：`wire.rs` 新增 `bounded_count(count, what)` 单源助手；GGUF `tensor_count` / `kv_count`、L2MF `tensor_count` 在进入解析循环前拒绝越过 `max_prealloc`。原实现只对 `Vec::with_capacity` 取 `min`，谎报计数仍会驱动整段循环遍历。
3. **边界裁定（避免误伤）**：GGUF 数组元素属载荷轴（词表字符串数组可达数万），**不**套用条目数上限；保留嵌套深度 8 层 + 游标耗尽兜底，容量仍按上限封顶防一次性巨量分配。
4. **新增 4 条 `rstest!`**：safetensors 秩越限、GGUF 张量数越限、GGUF 元数据数越限、L2MF 张量数越限，均断言读侧显式报错。

### 11.4 主动规避的标杆缺点

- **pickle RCE**：不实现通用 unpickler；`stackvm` opcode 白名单分派，未知 opcode / 全局归 `unsupported`，存储类经精度码位表映射，不做任何动态导入。
- **safetensors 偏移未对总缓冲长度校验（TOB Medium）**：本层 `check_ranges` 对 `data_len` 逐记录校验越界，不只查重叠。
- **safetensors 重复键 / 解析器差异**：区间表在装配前查重名。
- **GGUF 大端无标志位歧义**：按版本字段双端嗅探，LE / BE 命中其一，否则按不支持版本报错。
- **npy object dtype 落 pickle**：码位表外精度两侧显式拒绝，不回退到对象解析。
- **npy Fortran 序**：读侧显式拒绝，不静默转置。
- **稀疏 / 跨步视图与并发写风险**：`view_host_bytes` 拒绝非连续与设备侧视图，不静默拷贝；写出只接受主机连续段。

### 11.5 复核后仍不吸收（越冻结边界或降内聚）

- **Burn `PathFilter` / `KeyRemapper` / 懒物化**：属加载调度与模块适配层，P2。
- **safetensors 临时文件 + 原子 rename 落盘**：存储写路径，P2。
- **压缩 / 加密 / 分片清单**：deflate 与归档扩展属冻结边界。
- **数组元素数硬上限**：会误伤合法词表规模，保留游标 + 深度兜底。
- **区间长度与 `dtype×shape` 精确匹配校验**：`host_bytes` 已按精度长度二次越界报错，切片偏短不会越界读；该精确匹配属存储层不变量，留待 P2 在 `TensorView` 装配点统一收口，本轮不在适配器侧重复判定。

### 11.6 闸门（round9 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo fmt --check` | 通过 |
| `cargo clippy --workspace --all-targets` | 全仓 0 warning、0 error |
| `cargo test --workspace` | lib **410** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| format `rstest!` | **47** 条（本轮 +4），0 裸 `#[test]` |

### 11.7 复评（10 分制，口径同 §10.5）

| 维度 | 层内得分 | 子系统得分 | 本轮变化与依据 |
| --- | --- | --- | --- |
| 可维护性 | 9.5 | 9.5 | 计数 / 秩防线回 `wire` 单源助手；五格式校验口径一致；`stackvm` 体量扣分不变。 |
| 可扩展性 | 9.5 | 9.5 | 标杆对照未发现需新增的扩展点；Archive 族 blanket 受 E0119 限制不变。 |
| 可测试性 | 9.5 | 9.5 | +4 条计数 / 秩越限守卫用例；预分配 DoS 路径已覆盖。扣 0.5：栈机全 opcode 分支表驱动用例与往返 property / fuzz 仍待补。 |
| 性能 | 9.0 | 7.5 | 本轮无性能回退；层内借用 / 单次拷贝 / 预分配 / mmap 切片保持。子系统封顶原因同 §10.5（懒加载、设备 FFI、deflate、跨视图保持属 P2）。 |
| **综合** | **9.38** | **9.00** | 安全校验面对齐并局部超出标杆（逐条校验和、双端嗅探、计数硬上限）；距满分差距仍集中在 P2 加载能力与少量测试补强。 |

