# std 基座层架构审计与结构优化

> 范围：`src/std/` 全部源文件与 `std/compress/` 子树。
> 方法：剥离 `#[cfg(test)]` 后抽取生产 `use crate::…` 依赖边；按正交职责聚合度逐段标注；
> 改动只做搬迁 / 解耦 / 合并，不改可观察行为；测试用例随对应子模块迁移，数量前后一致。
> 分层立场（`src/lib.rs:3-28`、`docs/refactor-mediator-analysis.md` §3.4）：`std` 是纯叶子
> 基座，不反向依赖 `device / tensor / dtype / prof` 等上层模块。
>
> 两轮迭代：
> - 第一轮：解 `error ↔ shape` 环、解 `scalar → dtype` 上向边、拆分六职责堆叠的
>   `compress.rs`、剥离混入 `toml.rs` 的 i18n 段。
> - 第二轮：合并过细文件（convert / bits / support）、清扫无外部消费的公开可见性，
>   在不丢职责边界的前提下减少文件数与代码量。

## 1. 闸门基线（优化前）

| 项 | 实测 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning / 0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib 351 + testkit 56（15 ignored）+ xtask 19，0 failed |

## 2. 最终模块清单（第二轮后，15 文件 / 3021 行）

| 文件 | 行数 | 职责 | 生产内部依赖 |
| --- | --- | --- | --- |
| `error.rs` | 98 | 统一 `FrameError` / `Result` | 纯叶子 |
| `shape.rs` | 235 | `Shape / Strides / BlockTile / MemoryLayout` | `std::error` |
| `scalar.rs` | 207 | 标量能力 trait 栈（`Scalar→Zero/One→Numeric→Arithmetic→Comparable→Float`） | 生产零上层依赖 |
| `toml.rs` | 245 | TOML 装载原语 + 取值导航 + `FromSource` 转换契约 + 组合入口 | `std::error` |
| `json.rs` | 365 | 最小 JSON 编解码子集 | `std::error` |
| `sha2.rs` | 284 | SHA-256 流式 / 一次性摘要 | 纯叶子 |
| `name.rs` | 84 | `name_enum!` / `open_label!` 宏原语 | 无 |
| `i18n.rs` | 103 | 文案目录取值 + 占位符插值 | `std::toml`、`std::error` |
| `mod.rs` | 13 | std 根模块声明 | — |
| `compress/mod.rs` | 54 | 子模块声明 + 公共表面 re-export + 测试共享辅助（cfg(test)） | — |
| `compress/crc.rs` | 126 | CRC-32 反射多项式 + 八路查表 + 流式状态 | 叶子 |
| `compress/wire.rs` | 165 | 小端游标读写、LSB-first 定宽位打包；帧/流错误工厂 | `error` |
| `compress/rans.rs` | 308 | 直方图归一化 / 定点倒数转移 / 8 lane rANS 内核 | `error`、`wire` |
| `compress/parallel.rs` | 350 | 切块 / worker 调度 / 块级并行聚合编解码 | `error`、`wire`、`rans` |
| `compress/frame.rs` | 384 | 魔数 / 版本 / 标记闭集 / 可选 CRC 帧尾 / 择优压缩解压 | `crc`、`wire`、`rans`、`parallel` |

规模对比：第一轮端点 18 文件 / 3038 行 → 第二轮端点 15 文件 / 3021 行
（文件 −3，行 −17；删除的中性契约 / 位打包 / 测试辅助主体分别就近折入同职责模块）。

## 3. 诊断与修复

### D1 模块级循环引用：`error ↔ shape`（第一轮，已修复）

- 原 `error.rs` 引入 `Shape`，`ShapeMismatch` 变体直接持有两个 `Shape`；`shape.rs` 又
  引入 `FrameError / Result`，形成 std 内部环。
- 错误基座不应认识形状域类型；环也让两个模块无法独立编译演进。
- **修复**：`ShapeMismatch` 只持 `Vec<usize>` 期望 / 实际维度；新增构造入口
  `FrameError::shape_mismatch(expected: &[usize], actual: &[usize])`，变体字段不外露；
  `error.rs` 不再 `use shape`，依赖方向变为 `shape → error` 单向。
- 同步改造 10 处构造点：`shape.rs` ×3、`dtype/codec.rs`、`nn/layers.rs`、
  `engine/sampler.rs`、`tensor.rs` ×3、`reference/host.rs`、`reference/compare.rs`；
  其中 `codec / layers / sampler` 随之移除不再使用的 `Shape` 导入。

### D2 叶子上向边：`scalar → dtype`（第一轮，已修复）

- 原 `scalar.rs` 生产路径 `use crate::dtype::DType`，`Scalar::DTYPE: DType` 让基座认识
  上层精度枚举，违反叶子单向分层（同文件 error 变体 `UnsupportedDtype` 本来就只持名字符串）。
- **修复**：`Scalar::DTYPE` 改为 `const DTYPE: &'static str` 规范名；登记宏只写名字符串；
  唯一生产消费点 `tensor.rs` 改为 `view.dtype().as_str() != E::DTYPE` 比较。
- 名字一致性守卫下沉到 `#[cfg(test)]`：测试内回引 `DType`，断言
  `<f32 as Scalar>::DTYPE == DType::F32.as_str()`；生产代码路径不再认识 `DType`。
- 未把 `DType` 枚举整体下沉到 std：枚举与 codec 注册表 / 量化块元信息 / 主机解码深度绑定，
  下沉牵动面大、仅换概念分层，留 P2 评估。

### D3 `compress.rs` 单文件六职责堆叠（第一轮拆分，第二轮再合并瘦身）

1323 行单文件内堆叠六段正交职责，段间共享线序 helper 与错误工厂。第一轮按职责拆为
`std/compress/` 子树；第二轮把两张过薄的片折回同职责载体，公共表面路径不变，下游零改动：

| 最终载体 | 第二轮动作 | 职责 | 对兄弟模块依赖 |
| --- | --- | --- | --- |
| `compress/crc.rs` | 保留 | CRC-32 反射多项式 + 八路查表 + 流式状态 | 叶子 |
| `compress/wire.rs` | 并入原 `bits.rs` | 小端游标读写、定宽位打包；错误工厂 | `error` |
| `compress/rans.rs` | 保留 | 直方图归一化 / 定点倒数转移 / 8 lane rANS 内核 | `error`、`wire` |
| `compress/parallel.rs` | 保留 | 切块 / worker 调度 / 块级并行聚合编解码 | `error`、`wire`、`rans` |
| `compress/frame.rs` | 保留 | 魔数 / 版本 / 标记闭集 / 可选 CRC 帧尾 / 择优压缩解压 | `crc`、`wire`、`rans`、`parallel` |
| `compress/mod.rs` | 内联原 `support.rs`（`#[cfg(test)] mod support`） | 子模块声明 + re-export + 测试共享辅助 | — |

- 依赖 DAG：`wire → rans → parallel → frame`，`crc` 叶子；无回边。
- 公开符号保持：`crc32 / Crc32`、`pack_bits / unpack_bits`、
  `CompressParallelConfig`、`FrameConfig / CodecConfig`、
  `compress_with / compress / decompress / mark_code`；内部
  `encode_rans / decode_rans / encode_parallel / decode_parallel` 维持 `pub(crate)`。
- 测试 33 例随段迁移（CRC 3 / wire 5（原 wire 2 + bits 3）/ rANS 2 / parallel 6 /
  frame 17），数量与拆分前一致；跨段测试辅助（`random / skew / blocky` + 帧常量）内联在
  `mod.rs` 的测试段。

### D4 `toml.rs` 混入 i18n 文案目录职责（第一轮，已剥离）

- 原 `toml.rs` 的 `lang / catalog / read / render / substitute` 与档案装载原语无关，
  属文案目录职责。
- **修复**：剥离为独立模块 `std/i18n.rs`（103 行），复用 `toml` 装载原语
  （`load_table / extract / Table / Value`），依赖方向 `i18n → toml → error`。
- 消费点路径：`../xtask/src/main.rs`、`xtask/runner.rs` 的 `std::toml::render` →
  `std::i18n::render`；6 例 i18n 测试随迁。

### C1 中性契约 `convert.rs` 过独立（第二轮，已并入 `toml.rs`）

- 原 `convert.rs`（21 行）只定义 `FromSource / from_source / from_many` 中性契约，唯一
  适配对象就是 TOML `Value`，外部仅 `profile.rs` 一处 trait 边界使用，无第二适配器，属
  过度泛化的单文件边界。
- **修复**：契约就近并入 `std/toml.rs`（`pub(crate)`），删除 `convert.rs`；
  `profile.rs` 导入路径由 `std::convert::FromSource` 改为 `std::toml::FromSource`。

### C2 过薄测试辅助独立成文件（第二轮，已折入 `compress/mod.rs`）

- 原 `support.rs`（23 行）仅 `#[cfg(test)]` 共享 `random / skew / blocky` 与帧常量，
  独立文件只增加模块导航成本。
- **修复**：折入 `compress/mod.rs` 内联 `#[cfg(test)] mod support`；跨段测试路径
  `crate::std::compress::support::…` 保持不变。

### C3 无外部消费的公开可见性降级（第二轮）

- `compress::update`（自由函数）仅由 `Crc32::update` 与本模块测试调用，外部零消费，
  降为模块私有 `fn update`；`Crc32::update` 流式方法保留公开。
- `i18n::lang` 仅 `render` 内部与本模块测试调用，外部零消费，降为模块私有 `fn lang`；
  对外入口仍只有 `render`。
- 预留压缩原语（`Crc32`、`pack_bits / unpack_bits`、`mark_code`）、骨架预留变体
  （`BlockTile / MemoryLayout::Blocked`）与 `Float` 数值契约方法，按 P2 落地需要保留，
  不做投机裁剪。

### D5 其余模块体检结论：保留不动

- `name.rs`：枚举规范名双向映射宏原语，无内部依赖，保留。
- `json.rs`：仅依赖 `error`，重复键拒绝 / 转义闭合 / 键排序确定性，保留。
- `sha2.rs`：纯字节摘要，零内部依赖，保留。
- `shape.rs`：解环后只单向依赖 `error`，保留。

## 4. 优化后 std 依赖图（生产路径）

```text
error（叶子：中性值类型，不认识 shape/dtype）
  ├─ shape → error
  ├─ json  → error
  ├─ compress/wire → error
  │    ├─ rans     → wire, error
  │    ├─ parallel → wire, rans, error
  │    └─ frame    → crc, wire, rans, parallel, error
  ├─ toml（内含 FromSource 契约）→ error
  └─ i18n → toml, error
scalar：生产路径零上层依赖（DTYPE 为规范名字符串）
name / sha2：纯叶子
```

`grep "use crate::" src/std/` 生产路径仅剩一条 `#[cfg(test)]` 内的
`scalar.rs use crate::dtype::DType`（一致性守卫，非生产边）。

## 5. 残留与 P2 项

- `Scalar::DTYPE` 用规范名字符串与 `DType::as_str()` 对齐，靠测试守卫防漂移；若后续
  需要编译期类型绑定，再评估把 `DType` 标签集下沉为 std 叶子枚举（当前不动）。
- `compress` 子树内部 helper 为 `pub(super)`，未对外泄漏；后续若有跨子树复用再提级。
- i18n 的环境语言自动解析、目录配置覆盖、字典解析缓存仍是 P2 占位（沿用原注释口径）。
- 预留公开原语在真实权重量级路径接入前不做裁剪；接入时再按实际调用面收敛可见性。

## 6. 复跑闸门（第二轮后）

| 项 | 实测 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning / 0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib 351 + testkit 56（15 ignored）+ xtask 19，0 failed |
| compress 测试用例 | 33 例，与拆分前一致 |
| std 规模 | 15 文件 / 3021 行（第一轮端点 18 文件 / 3038 行） |
