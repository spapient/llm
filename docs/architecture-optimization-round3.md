# 架构优化第三轮：诊断落点核对与 P0 闭环

> 输入：`docs/kimi.md`、`docs/glm.md`、`docs/deepseek.md` 三份审计。
> 方法：先按当前仓现状逐条核对诊断锚点（文档行号为旧快照，路径已在前置轮次收拢），
> 区分「已修 / 残留 / 骨架占位」；本轮只落地证据确凿、改动可控的 P0 项，不碰 P2 设备 FFI 与真实后端。
> 测试约定：仅使用自研 `crate::rstest!` 宏，不引入裸 `#[test]`。

## 1. 闸门基线与本轮结果

| 项 | 基线（本轮前） | 本轮结果 |
| --- | --- | --- |
| `cargo check --workspace` | 0 error | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning | 0 warning |
| `cargo fmt --check` | 通过 | 通过 |
| `cargo test --workspace` | lib 351 + cli 8 + testkit 56(15 ignored) + xtask 19 | lib **355** + cli 12 + testkit **56**(15 ignored) + xtask **19**，0 failed |

新增 4 例回归测试：内存池会计、模块回填、模块形状不符报错、二次反传梯度累加。
测试计数未回退；未通过用例 0。

## 2. 已落地改动（按诊断来源归类）

### 2.1 正确性闭环（P0）

| 诊断 | 现状问题 | 本轮修复 |
| --- | --- | --- |
| kimi D3 / glm P1-5 / deepseek P0-4：梯度汇聚取首份、叶子覆盖写 | `autodiff::accumulate` 多份梯度只取首份；`Parameter` 梯度槽被覆盖，静默丢梯度 | `GradGraph::backward` 接收 `&dyn ExecutionContext` 与 `&dyn KernelRegistry`；节点多路径汇聚、叶子二次反传均经 `OpKind::Add` 内核逐元素累加；累加前前置校验形状与精度，不符返回 `shape_mismatch` / `UnsupportedDtype`，不静默广播 |
| deepseek 10.3 缺陷 2：内存池会计不回补 | `release` 只挂回空闲链，`allocated_bytes` 单调增长，OOM 阈值误判 | `release` 按借出字节 `saturating_sub` 回补；空闲链复用块再次 `alloc` 命中时不重复入账；补会计回归测试 |
| deepseek P0-4：`zero_like` 硬编码 F32 / 4 字节 | 优化器状态与不可微梯度槽按 F32 宽度分配，非 F32 视图宽度错配 | 两处 `zero_like`（`reference.rs`、`train/optimizer.rs`）改为按 `view.dtype().scalar_bytes().max(1)` 取宽，存储精度随视图 |
| kimi D1 / glm 5.3：`Module::load` 不回填、形状不符静默跳过 | 加载只清梯度，不写回权重；形状不符被忽略 | 形状一致时 `set_tensor` 回填数据并清旧梯度；形状不符返回 `shape_mismatch`；补回填成功 / 形状不符两例测试 |

### 2.2 接缝解耦（P0）

| 诊断 | 现状问题 | 本轮修复 |
| --- | --- | --- |
| kimi D5 / glm P0-3 / deepseek P0-3：执行接缝依赖具体 `Context` | `KernelRegistry::run/run_named`、`Dispatcher::run/run_named/run_any`、`pipeline::run_one`、`Layer::forward/forward_one`、`Optimizer::step` 均签名为 `&Context`，上游被钉死在具体上下文 | 中立 `ExecutionContext` trait 补 `capability()` 默认 `None` 方法；上述执行面全部收窄为 `&dyn ExecutionContext`；`Context` 仅作为装配期具体类型保留在 `PipelineStage` / `VMExecutor` 内部；仅测试模块保留 `Context::new` 构造导入 |

### 2.3 参考内核性能（P0）

| 诊断 | 现状问题 | 本轮修复 |
| --- | --- | --- |
| deepseek P0-1：matmul `i-j-p`、B 列跨步、内层重算下标 | 内沿遍历 B 列，跨步访问且每元素重算坐标 | 循环序改 `i-p-j`，按行扁平下标直取；B 行与输出行连续扫描；删除已无消费的 `Slice::at` 坐标访问器 |
| deepseek P0-2 / P-H3：`read_view` 逐元素新建坐标 `Vec` | 每个扁平下标 `unroll` 分配一次坐标向量 | 抽出 `unroll_into` 复用坐标缓冲；`read_view` / `read_ids` / `binary` / `reduce_to` 全部在循环外建缓冲复用 |
| deepseek P0-3：softmax 每行新建 `exps` 临时向量 | 每行一次额外堆分配 | 指数先写入输出缓冲，行内二次遍历归一，去掉 `exps` 临时向量 |
| deepseek P0-8：采样两次全量排序 | top-k 也走全量 `sort_by` | top-k 改 `select_nth_unstable_by` 部分选择；top-p 仍需按概率累计，保留排序 |

### 2.4 结构收拢（P1）

| 诊断 | 现状问题 | 本轮修复 |
| --- | --- | --- |
| glm P0-1 / kimi D6：配置反查全表线性扫描 | `config_by_kind` 对 `op_configs.values()` 逐个 `find` | `Dispatcher` 新增 `kind_index: HashMap<OpKind, String>`，注册配置时同步建索引，族路径反查 O(1) |
| —（死代码清扫） | `src/cli/lib.rs` 空文件 + `pub mod lib;` 零消费，触发 `special_module_name` 警告 | 删除空嵌套模块与文件；cli 经外部 crate 路径 `llm2::…` 引用库，不依赖该模块 |

## 3. 依赖与分层核对

- 执行接缝解耦后，`contract` / `registry` / `pipeline` / `nn` / `optimizer` 不再反向持有具体 `Context`；具体装配仍由 `Context` 实现 `ExecutionContext`。
- `train` 依赖 `contract::KernelRegistry` 做梯度累加，方向合法（train 在 contract 之上）；`prof` 未新增对 contract 的反向依赖，未形成环。
- 生产路径无新增对 `device / tensor / dtype` 上层的反向依赖。

## 4. 暂缓项（已记录，不在本轮扩张范围）

| 项 | 暂缓原因 |
| --- | --- |
| `OpKind` 族名双映射手写收拢到 `name_enum!` 派生 | 宏当前只支持无载荷单元变体；`OpKind::Custom(String)` 带载荷，且 `from_name` 带「未命中落 Custom」回退语义。需先扩展宏支持混合载荷变体，牵动全部 6 个枚举用户，列入后续轮次 |
| Layer `eps` 下沉到归一化内核 | 需选核路径携带算子属性链（当前 `forward` 只收输入视图），属接线改造；本轮未动 |
| `Scheduler` 双列表线性扫描、`waiting` 每步重建 | 骨架任务量小，索引结构待真实调度负载出现后再建 |
| `rstest!` 宏测试参数透传 | 现状全部用例传 `[]`，改宏语法牵动全部用例；P2 |
| `reference.rs`（2140 行）物理拆分 | host / kernels / bridge / compare 曾拆目录后并回；待内核数量与稳定度足够后再分 |
| 预留公开原语（`Crc32`、`pack_bits`、`BlockTile`、`Float` 数值契约方法） | 为 P2 真实权重路径预留，不做投机裁剪 |
| VM 帧回收 | 现状每次 `run` 重置帧表，无只增不回收泄漏 |

## 5. 自检清单

- [x] 编译 `cargo check --workspace` 0 error
- [x] `cargo clippy --workspace --all-targets` 0 warning / 0 error
- [x] `cargo fmt --check` 通过
- [x] `cargo test --workspace` 0 failed，既有用例计数未回退
- [x] 新增用例覆盖本轮修复点（会计 / 回填 / 形状报错 / 二次累加）
- [x] 未引入裸 `#[test]`，未触碰 P2 设备 FFI 与真实后端占位
- [x] 未删除预留公开契约；未改变参考内核可观察数值结果
