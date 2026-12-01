# format — 权重格式适配层

把中性的 [`WeightBag`](../weight) 编解码到各磁盘格式；上层只依赖本门面的
`detect / read / read_as / read_file / write`，不直接接触适配器内部。

## 分层：通用基座在 std，权重语义在 format

字节游标 / 写出器、ZIP 容器几何、CRC-32、JSON / TOML 解析都是**与权重无关**的能力，
已下沉到 [`std`](../std)；本层只保留「权重条目 ↔ 线记录」的语义与五种线协议的索引编解码。

| 基座 | 承担 | 本层如何用 |
| --- | --- | --- |
| `std::wire` | 小端定位读、LE/BE 顺序游标、链式写出器、对齐、长度前缀文本段 | `wire.rs` 再导出，适配器不手写偏移算术 |
| `std::zip` | ZIP STORED 中央目录 / ZIP64 宽字段解析、成员定位、分段落盘 | `container.rs` 只解释成员含义 |
| `std::compress::Crc32` | CRC-32 摘要 | ZIP 条目校验和，与标准解压工具互通 |
| `std::error::bad!` | 格式错误构造单源 | 全层错误文案一处语法 |
| `std::json` / `std::toml` | JSON / TOML 解析与取值契约 | 头字典、清单、档案装配 |

## 文件职责（扁平布局，按职责命名）

适配器按线协议拓扑分两类（`FormatKind::category` / `CodecCategory`）：
**Flat 单流直编**（表头 / 清单 + 连续数据段）与 **Archive 多成员容器**（条目各自成成员）。

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `mod.rs` | 门面：`WeightCodec` 契约、格式族注册表、按族分派与自动探测 | `WeightCodec`、`registry`、`read`、`write`、`detect` |
| `wire.rs` | 权重侧线原语：精度 ↔ 码位表、写出计划 / 线记录、数据段布局与区间判据、读入载体 | `DTypeTable`、`Planned`、`Record`、`Layout`、`Body` |
| `stream.rs` | Flat 族：Template Method 主干 + 三个索引适配器（JSON 头表 / 类型化 KV / Manifest） | `StreamIndex`、`JsonIndex`、`KvIndex`、`ManifestIndex` |
| `container.rs` | Archive 族：两个成员适配器 + 内联受限 pickle 栈机（`mod stackvm`） | `PickleContainer`、`ArrayContainer` |
| `format.rs` | 线格式规格档案装载器：`.cargo/format.toml` → 限额 + 每格式规格 | `assemble`、`spec`、`limits` |

命名约定：文件按**职责**命名，不用第三方产品名；仅单一消费者的实现内联进所属文件
（pickle 栈机 → `container.rs::stackvm`），不单独占文件。每个适配器实现 `WeightCodec`，
在 `mod.rs` 注册表登记一次，读写分派共用同一查找表。

## 档案驱动（`.cargo/format.toml`）

魔数 / 版本 / 索引段上限 / 对齐 / 校验和算法 / 成员命名 / 预分配与秩限额 / 四张精度 ↔ 线码位表
全部登记在档案里，代码只留算法：

- 随仓档案 `include_str!` 编译期嵌入为内置层；运行期档案（路径经 `Cargo.toml
  [package.metadata.paths] format_archive` → `meta::ArchivePaths::format`）按键**浅合并**覆盖，
  合并后只走一条解析 / 校验路径。
- 装载期校验：键白名单、`[meta] schema_version`、未知格式名、`category` 与 `FormatKind::category()`
  交叉校验、`alignment = 0`、未知校验和算法、魔数码位超一字节。
- 魔数按**码位**书写（`\u0093` 即字节 `0x93`），不做 UTF-8 编码。
- 新增一种 Flat 格式：档案加一条 `[[formats]]` + 一个 `StreamIndex` 实现 + 注册表一行。

## 性能与零拷贝

- **读入零拷贝**：`read_file` 把文件 mmap 成 `MemoryBlock`，`Body::Block` 贯穿五种格式，
  张量按 `Storage::from_block` 切片装配，不逐张量复制；`read(&[u8])` 内存路径仍拷贝装配。
- **写出单次拷贝**：`plan` 借用主机连续字节段（不 `to_vec`），`Layout::ranges` 只算区间，
  `Layout::emit` 把载荷直接追加进调用方缓冲；ZIP 走分段落盘（头 + 载荷免拼接）。
- **判据单源**：区间重名 / 倒置 / 重叠 / 越界走 `weight::validate_intervals`（借用名，免克隆）；
  秩上限走 `check_rank`；量化块字段走 `quant_or_zero`；长度前缀文本走 `prefixed_text`。

## 边界

- 探测仲裁（魔数 / 扩展名）在 `weight::probe`，方向为 weight → format，本层不反向回引。
- pickle 栈机是**受限解释器**：opcode 表即能力清单，未知 opcode / 可调用对象 / 存储类显式拒绝，
  不执行任意代码；Fortran 序、大端 npy、复数 / 对象精度同样显式拒绝。
- 写出契约为**追加语义**：`write` 只向 `out` 追加，不清空既有内容。
- 单张量按需懒加载、真实后端 FFI 为后续适配点。