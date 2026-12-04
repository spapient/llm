# 端口登记（宪法 C4 / T2 / §4A）

- 日期：2026-12-05　来源：`src`/`testkit` 源码测绘（trait 定义点 + impl 计数 + 泛型使用点 grep）。
- 端口定义（C4）：**跨越依赖方向的可替换实现接缝**。端口与 S4 转发层的区别：端口是"接缝"
  （依赖倒置的边界），不是"转发"（同向薄壳）。合法端口即使当前单实现/少消费点也可保留，
  但**必须通过泛型契约测试**（T2：一套泛型契约套件，所有 impl 必过，且经 Q6 canary 自证）。
- §4A：非端口且实现数 <2 或独立消费点 <2 的 trait **即删**；要保留须先登记为端口并补契约测试。
- 独立消费点（C4）：不同模块且从不同公开入口/后端可达；同一入口下的内部调用算 1 个。
  **精确独立消费点计数依赖 R_q 分析器（P0.5-c，未建），本表消费点为定性，不填精确数（F12）。**

---

## 一、已登记端口（可替换实现接缝）

| 端口 trait | 定义点 | impl 数(≈) | 泛型契约测试现状 | 独立消费点(定性) |
|---|---|---:|---|---|
| `QuantCodec` | `src/dtype/codec.rs:17` | 1（统一 codec struct，按族多 static 实例） | 各 codec 单测；无泛型契约套件 | ≥2（`codec()`/`decode`/对拍多入口） |
| `Kernel` | `src/api/operator.rs:62` | 8 | 各 impl 单测；无泛型契约套件 | ≥2（多后端内核入口） |
| `Boundary` | `testkit/src/cases.rs:12` | 14 | **泛型消费** `testkit/iai.rs run<B:Boundary>`、`bench.rs run<B:Boundary>` | ≥2（iai/bench 两 harness） |
| `BoundaryOp` | `testkit/src/cases.rs:37` | 1(grep 口径) | **泛型消费** `run_named<B:BoundaryOp>` | 1（bench harness） |
| `Dataset` | `src/data/dataset.rs:9` | 1 | 无泛型契约套件 | 1（loader） |
| `Communicator` | `src/api/protocol.rs:48` | 1（组合 `CollectiveCommunicator+P2PCommunicator`） | **编译期契约** `cli/protocol.rs:734 assert_port<T:Communicator+Port+Send+Sync>` | 1（transport） |
| `InferenceService` | `src/cli/transport.rs:744` | 1 | 无泛型契约套件 | 1（serve 入口） |
| `Rng` | `src/std/rng.rs:16` | 1 | **泛型消费** `data/loader.rs:124 fisher_yates<R:Rng>` | ≥2（loader/采样） |
| `Backend` | `src/tensor/tensor.rs:31` | 1 | **编译期契约** `tensor/tensor.rs:203 assert_generic_bounds<B:Backend,E:Float,O:KernelOp,M:Forward>` | ≥2（张量/内核） |

> impl 数为 `impl.*Trait.*for` grep 近似口径（不含 blanket impl、不含 `impl Trait for` 换行变体），
> 精确实现数待 R_q/契约分析器复核。`QuantCodec` 虽单 struct 实现，但按量化族有多 static 实例，
> 且是编解码可替换接缝，登记为合法端口。

---

## 二、T2 泛型契约测试缺口（本轮发现，未补齐）

**现状**：端口已有**泛型消费**（`run<B:Boundary>`、`fisher_yates<R:Rng>`）与**编译期契约断言**
（`assert_port<T>`、`assert_generic_bounds<..>`），但**没有** T2 要求的"每端口一套泛型契约测试套件，
所有 impl 必过，且经 Q6 canary（故意写错实现须失败）自证"。

| 端口 | 已有 | 缺口（T2） |
|---|---|---|
| Boundary / BoundaryOp | 泛型消费 harness | 契约套件 + canary |
| Communicator | 编译期 `assert_port` | 运行时契约套件 + canary |
| Backend | 编译期 `assert_generic_bounds` | 运行时契约套件 + canary |
| Rng | 泛型消费 `fisher_yates` | 契约套件 + canary |
| QuantCodec / Kernel / Dataset / InferenceService | 各 impl 单测 | 泛型契约套件 + canary |

**建尺动作（后续轮）**：为每端口抽一套泛型契约套件（如 `fn quant_codec_contract<C:QuantCodec>(codec:&C)`），
所有 impl 调用同一套件，并配 Q6 canary（一个故意写错的 impl 须使套件失败）。**这是 T2 的实质缺口，优先于单纯登记。**

---

## 三、待审：0 实现 trait（§4A / F8 复核，非合法端口）

以下 trait **0 实现**，按 §4A"实现数<2 即删"与 F8"零消费者抽象留着以后用"应删除，
除非能证明是可替换接缝并补实现 + 泛型契约测试。**本轮只登记，不处置（建尺轮不改业务代码）。**

| trait | 定义点 | 处置建议 |
|---|---|---|
| `LayerCore` | `src/nn/layer.rs` | 0 实现，复核删除或补实现+契约 |
| `Forward` | `src/prof/module.rs` | 0 实现，复核（`assert_generic_bounds` 引用，可能仅编译期占位） |
| `KernelOp` | `src/prof/operator.rs` | 0 实现，复核（同上被泛型约束引用） |
| `BackendTensorLike` | `src/tensor/tensor.rs` | 0 实现，复核删除 |
| `TilePrimitiveKernel` | `src/tile/primitives.rs` | 0 实现，复核删除 |

> 注意：`Forward`/`KernelOp` 虽 0 实现，但被 `tensor/tensor.rs:203 assert_generic_bounds` 的泛型约束引用，
> 删除前须确认该编译期断言是否仍需（Q5 删代码前证明无消费者：工作区引用/外部/测试三处均为 0）。

---

## 四、结论

- **9 个端口已登记**（含定义点、impl 数、消费点定性、契约测试现状）。
- **T2 实质缺口**：端口泛型契约套件 + canary 未建（现状为泛型消费/编译期断言）。
- **5 个 0 实现 trait 待审**：按 §4A/F8 应删或证端口，列复核清单。
- 本表为 C4"已登记端口"的合法豁免清单；未在此登记的 trait 不享受端口豁免。
