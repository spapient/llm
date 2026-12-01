# tile — 分块编程 DSL（数据流 / 调度解耦）

硬件无关的 tile 级 IR、内核描述与 lowering 契约。语句只描述「块在哪、搬什么、
算什么」；线程绑定、流水级数、循环展开、张量化等调度空间全部收进
[`ScheduleAnnot`](./desc.rs) 注解，交给 lowering 编译器，内核本体不写死硬件细节。

## 文件职责

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `config.rs` | tile 基线配置：块 / 网格维度、调度注解与可选路由 / 量化默认；`checked`/`validate` 复用各子结构不变量 | `TileConfig` |
| `desc.rs` | tile 维度、内存层级、调度注解、形参绑定；`checked` 构造收口不变量 | `TileDim`、`MemLevel`、`ScheduleAnnot`、`TileBinding` |
| `dsl.rs` | 数据流语句 IR、内核聚合、归约方向、lowering 契约；`validate` 做 IR 良构审计 | `TileStmt`、`TileKernel`、`ReduceKind`、`TileLowering`、`CompiledKernel` |
| `primitives.rs` | 专家路由 / 分组量化 / 门控 / 激活原语，原语内核执行契约 | `TilePrimitive`、`TilePrimitiveKernel`、`RouterConfig`、`QuantBlock`、`RoutingResult` |

## 不变量（构造入口统一校验，错误走 `Result`，禁止 `unwrap` 穿透）

- 维度 `m/n/k` 与绑定行列均为正；元素总数走 checked 连乘，溢出报错不回绕。
- 绑定 / 分配名称非空且在内核内唯一；语句引用的缓冲必须已声明。
- 路由：`num_experts > 0`，`1 ≤ top_k ≤ num_experts`，`group_size > 0`。
- 量化块字节数由目标精度 `byte_len(group_size)` 派生，不允许独立漂移。
- `TileConfig` 装配时块 / 网格维度为正、调度注解不变量成立，可选路由 / 量化按各自规则校验；非 MoE / 非量化场景对应可选项置 `None`。
- 循环区间不倒置；流水级数 ≥1；算子调用至少一个源；分配维度为正。

[`TileKernel::validate`](./dsl.rs) 是良构性收口：维度 / 注解 / 绑定逐一校验，
符号表去重后递归审计全部语句；lowering 与 dispatch 只接收通过审计的内核。

## 抽象边界

- [`TileLowering`](./dsl.rs)、[`TilePrimitiveKernel`](./primitives.rs) 均 `Send + Sync`
  且对象安全；新目标框架实现 lowering 契约，新原语扩展枚举与执行契约，主干遍历不动。
- `MemLevel` / `ReduceKind` 封闭单元枚举经 `name_enum!` 同源生成 `as_str / from_name / Display`，
  新增变体只补一份名表。

## 冻结边界（P2，本层不落地）

真实 lowering 到框架可执行映像、内核发射与线程调度、设备句柄绑定、单张量懒加载、
tile 内反量化 / 混合的设备执行，均属后端与调度层；本层只产出可审计的中性 IR 与契约。
`.cargo/tile/*.toml` 档案装载、`ArchivePaths` 槽位登记与「Default→档案→覆写」三层合并、
lowering 装配时回退默认值，同样留待 P2；`TileConfig` 当前仅为代码侧 typed 默认装配点。
