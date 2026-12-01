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
