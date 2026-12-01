# tile 分块 DSL — 三轮架构优化与复评报告

> 对象：`src/tile/`（硬件无关 tile IR、内核描述、lowering 契约）。三轮自主反思、
> 取证 → 落地 → 闸门复核；评分只对层内可验证项给分，冻结边界在子系统总分封顶。

## 1. 基线快照（优化前取证）

| 项 | 基线 |
| --- | --- |
| 文件 | `mod.rs` 9 · `desc.rs` 68 · `dsl.rs` 94 · `primitives.rs` 51；`README.md` 空 |
| 生产代码 | 222 行，**0 条测试**，0 裸 `#[test]` |
| 对外引用 | 除 `lib.rs` 注释外无仓内消费者；属前沿骨架层，真实 lowering / 发射 / 设备执行冻结 P2 |
| 已具备 | 数据流与调度注解分离；`TileLowering` / `TilePrimitiveKernel` 两个 `Send + Sync` 对象安全契约；IR 封闭枚举 |

### 基线缺口（取证结论）

1. **无效态可构造**：维度为 0、绑定名为空、`top_k > num_experts`、`group_size = 0`、流水级数 / 线程数为 0 均无校验；公开字段可直接装配出非法实例。
2. **派生字段可漂移**：`QuantBlock.block_bytes` 与 `dtype / group_size` 并列公开，可被写成与精度不一致的值。
3. **IR 无良构审计**：语句引用未声明缓冲、绑定 / 分配重名、循环区间倒置、算子源为空、流水级数为 0 均不拦截。
4. **测试与文档空缺**：无构造 / 拒绝路径用例；README 空白；封闭枚举无规范名双向映射。
5. **派生不一致**：`TileKernel` 全字段可 `Eq` 却只 derive `PartialEq`；一处可省略生命周期被 clippy 提示。

## 2. 三轮迭代

### round1 — 结构 / 校验 / 命名

- **描述层 `desc.rs`**：`TileDim` / `ScheduleAnnot` / `TileBinding` 各补 `checked` 构造入口，维度为正、名称非空、级数 / 线程 ≥1；`numel_checked` 走 `checked_mul`，溢出报错不回绕。
- **原语层 `primitives.rs`**：`RouterConfig::checked` 收口 `num_experts > 0`、`1 ≤ top_k ≤ num_experts`、`group_size > 0`；`QuantBlock` 字段私有，`block_bytes` 由 `dtype.byte_len(group_size)` 一次派生，暴露只读访问器；`TilePrimitive::GroupQuant` 收敛为持有 `QuantBlock`，删除重复的 `target / group_size` 字段。
- **名表单源**：`MemLevel`、`ReduceKind` 经 `crate::name_enum!` 同源生成 `as_str / from_name / Display`，新增变体只补一份名表。

### round2 — 抽象 / 测试 / 文档

- **IR 良构审计 `dsl.rs`**：
  - `TileKernel::validate`：内核名非空、grid / block 维度合法、注解合法；输入输出绑定逐一 `checked` 并去重；分配名二次去重；符号表递归审计全部语句。
  - `TileStmt::validate`：`Copy / Gemm / Reduce / Clear / Compute` 缓冲引用必须已声明；`Parallel / Pipelined` 索引名非空、区间不倒置、主体递归审计；`Pipelined.stages ≥ 1`；`Compute` 源非空；`Alloc` 维度合法。
  - 循环公共逻辑抽 `check_loop`，避免 `Parallel` / `Pipelined` 两套重复校验。
- **测试**：19 条 `crate::rstest!`（0 裸 `#[test]`）——构造合法 / 拒绝路径、元素数溢出、名表往返、量化块派生字节、合法内核通过、分配→拷贝解析、未声明 GEMM 缓冲、绑定重名、拷贝未知源、并行区间倒置、算子空源、流水线零级数、分配重名。
- **文档**：`README.md` 补齐定位、文件职责表、不变量清单、抽象边界与冻结面；`mod.rs` 门面说明指向审计入口。

### round3 — 自反思复核

- `TileKernel` 补 `Eq`（字段全部可 Eq，与其余聚合一致）；`RoutingResult` 含 `Vec<f32>` 保持 `PartialEq`（f32 非 Eq），不强行 derive。
- 去掉 `resolve` 可省略的显式生命周期（clippy 提示）。
- 复核仓内无其他处把 `tile::QuantBlock` 当公开字段访问（外部 `block_bytes / group_size` 分属 weight `QuantMeta`、dtype codec、paged_kv 等独立类型），字段私有化不破坏既有面。
- 复核保留项：`RoutingResult` 为运行期内核产出载体，一致性校验随 P2 内核落地；`Reduce.dim` 轴界归 lowering 期按秩校验。

## 3. 标杆对照

| 能力 | TileLang | Burn | 本层现状 |
| --- | --- | --- | --- |
| 数据流 / 调度解耦 | 线程绑定 / 布局 / 张量化 / 流水级数收为注解，编译器回填调度 | Record 与后端解耦 | `ScheduleAnnot` 承载调度空间，IR 只描述搬移与计算 |
| 一等 tile IR | tile 为编译器可见的索引 / 搬移 / 复用 / 流水构造 | — | `TileStmt` 封闭枚举：`Alloc / Copy / Gemm / Reduce / Parallel / Pipelined / Compute / Clear` |
| 算子原语 | GEMM / COPY / REDUCE / ATOMIC | ModuleRecord | Gemm / Copy / Reduce / Compute / Clear；原子归 P2 |
| 分配层级 | `alloc_shared` / `alloc_fragment` | — | `Alloc { level, dims, dtype }`，`MemLevel` Global / Shared / Fragment / Local |
| 流水 / 并行 | `Pipelined(num_stages)`、`Parallel` 循环 | — | 同名语句，级数 ≥1、区间不倒置审计 |
| lowering 契约 | IRModule → 目标源码 | 后端无关导入器 | `TileLowering` 对象安全 trait，产出 `CompiledKernel` |
| 良构保证 | 编译器期分析 | 记录构造期校验 | `TileKernel::validate` 装配期符号 / 区间 / 重名 / 不变量收口 |

**主动规避的标杆缺点**：不在 IR 里写死线程数 / 张量化等硬件细节（避免调度与数据流耦合）；派生量不做可漂移公开字段；非法实例无法经 `checked` 入口构造；枚举名表单点维护，不漏映射。

## 4. 闸门证据（round3 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo fmt --check`（tile） | 通过 |
| `cargo clippy --workspace --all-targets` | tile 子系统 0 warning、0 error |
| `cargo test --workspace` | lib **429** passed / 6 ignored；bin **12**；testkit **93** passed / 2 ignored；xtask **19**；**0 failed** |
| tile `rstest!` | **19** 条，0 裸 `#[test]` |
| tile 代码量 | 生产 516 行 / 测试 217 行；`README.md` 36 行 |

> 注：闸门期间曾出现一次并发设备流用例失败（`device::registry` vulkan 条目计数 21 vs 20），
> 属另一在途改动，非 tile 范围；复核时该流已自行补齐，全仓回归 0 failed。

## 5. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| DSL / 架构 | 9.5 | 9.5 | 对齐 TileLang 数据流 / 调度解耦；IR 封闭枚举、两个对象安全契约、分配层级 / 流水 / 并行齐全。扣 0.5：暂无异步拷贝 / 原子 / 屏障语句与别名 / 副作用模型（P2 lowering 边界）。 |
| 可维护性 | 9.5 | 9.5 | 不变量收口到 `checked` 构造与 `validate`；名表单源；派生量私有只读；README 与门面注释齐备；clippy 净。扣 0.5：`RoutingResult` 仍为纯载体，一致性校验随 P2 内核落地。 |
| 可扩展性 | 9.5 | 9.5 | 新目标框架实现 `TileLowering`；新原语扩枚举 + 执行契约；新封闭变体补名表。扣 0.5：lowering 注册表 / dispatch 绑定属 P2；新语句需补 `validate` 匹配臂（封闭枚举的固有成本）。 |
| 可测试性 | 9.5 | 9.5 | 19 条用例覆盖合法装配与 8 类拒绝路径、名表往返、派生字节、溢出。扣 0.5：缺 property / fuzz 与 IR 序列化往返（P2）。 |
| 性能 | 9.0 | 7.0 | 层内：IR 为元数据，审计一次性 O(n)，符号表只存引用不克隆字符串；无热路径。子系统扣 2.0：真实内核发射、异步流水重叠、设备 tile 复用与懒加载均属 P2 冻结边界。 |
| **综合** | **9.40** | **8.90** | 层内骨架已达该抽象层级上限附近；距满分差距集中在 P2 lowering / 执行面与少量 property 测试，非本层可在不越界前提下闭合。 |

## 6. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：异步拷贝 / TMA、原子累加、屏障 / 同步语句；语句别名与副作用（读 / 写 / 累加）标注；布局推断与 tile 推荐 / 约束传播（对标 TileLang FTG）。
- **性能 → 10**：lowering 到目标框架映像；线程 / 流水 / 张量化调度回填；设备端 tile 复用与异步计算重叠；单 tile 懒装配。
- **可扩展性 → 10**：lowering 后端注册表与按目标分派；原语内核工厂注入；档案驱动的 tile 形状 / 分层默认值。
- **可测试性 → 10**：IR 属性 / fuzz 往返；内核 fixture 与 lowering 产物对拍；跨后端同 tile 语义一致性用例。

## 7. 参考来源

- TileLang 解耦数据流与调度空间、tile 一等 IR：<https://arxiv.org/pdf/2504.17577v1>；<https://proceedings.iclr.cc/paper_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf>
- TileLang 算子 / 分配层级 / 流水并行：<https://tilelang.tile-ai.cn/deeplearning_operators/matmul.html>；<https://tilelang.tile-ai.cn/_sources/programming_guides/instructions.md.txt>
- Burn 后端无关记录抽象：<https://docs.rs/burn-store/0.22.0-pre.1/burn_store/>
