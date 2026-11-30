# format — 权重格式适配层

把中性的 [`WeightBag`](../weight) 编解码到各磁盘格式；上层只依赖本门面的
`detect / read / read_as / read_file / write`，不直接接触适配器内部。

## 分类与文件职责

适配器按线协议拓扑分两类（`FormatKind::category` / `CodecCategory`）：

- **Flat 单流直编**：表头 / 清单 + 连续数据段，无外层归档成员。
- **Archive 多成员容器**：条目各自成成员，外层 ZIP 装配。

| 文件 | 分类 | 职责 | 抽象入口 |
| --- | --- | --- | --- |
| `mod.rs` | — | 门面：`WeightFormat` 契约、格式族注册表、按族分派与自动探测 | `WeightFormat`、`read`、`write`、`detect` |
| `primitives.rs` | — | 共享线协议原语：主机视图字节段、写出规划 `plan`、读侧装配 `insert_view`、连续视图重建、小端读取、对齐、形状乘积、双向码位表查找 | `plan`、`insert_view`、`host_payload`、`view_from_bytes` |
| `safetensors.rs` | Flat | safetensors 归档读写：8B 头长 + JSON 头 + 原始字节段，偏移边界校验 | `SafeTensorsFormat` |
| `gguf.rs` | Flat | GGUF v3 只读解析（含大端头识别）+ 受限写出；类型化 KV 展平进元数据 | `GgufFormat` |
| `l2mf.rs` | Flat | 原生 L2MF 格式：Manifest 自描述清单、条目表、对齐数据段、逐条 FNV-1a 校验和 | `L2mFormat` |
| `torch.rs` | Archive | torch 检查点装配：ZIP 容器 + 内联私有受限 pickle 重建栈机（`mod pickle`） | `TorchFormat` |
| `numpy.rs` | Archive | `.npy` 单数组 / `.npz` 容器；Fortran 序、大端、复数 / 对象显式拒绝 | `NumpyFormat` |
| `archive.rs` | 共享 | ZIP STORED 容器读写核心：中央目录定位、ZIP64 宽字段回退；供 numpy / torch 复用 | `Archive`、`build_stored` |

## 命名约定

- 适配器文件取格式稳定 slug（与 `FormatKind::short_name` 对齐）：`safetensors`、`gguf`、
  `l2mf`、`torch`、`numpy`；不以实现位置（“自有 / own”）或扩展名缩写命名。
- 跨格式复用的能力按职责命名：`primitives`（原语）、`archive`（容器）。
- 仅单一消费者的辅助实现内联进所属适配器（pickle 栈机 → `torch.rs::pickle`），不单独占文件。
- 每个适配器实现 [`WeightFormat`](mod.rs)，在 `mod.rs` 注册表登记一次，读写分派共用同一查找表。

## 边界

- 探测仲裁（魔数 / 扩展名）在 `weight::probe`，方向为 weight → format，本层不反向回引。
- mmap 零拷贝、单张量按需懒加载、真实后端 FFI 为后续适配点；当前走主机字节段往返。
