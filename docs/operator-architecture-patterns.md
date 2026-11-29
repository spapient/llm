# 算子链路架构优化：设计模式 × 配置文件深度分析

> 范围：`llm2` 骨架仓的算子注册、资格判定、策略选核、回退链、候选变体与调优缓存。
> 方法：先联网对标 PyTorch / ONNX Runtime / TVM / TensorRT / CUTLASS / SGLang / vLLM / Burn 与 Rust 静态注册表实践，再回读本仓 `prof/operator.rs`、`config/operator.rs`、`config/policy.rs`、`pipeline/dispatch.rs`、`device/framework.rs`、`operators.toml`，逐条映射到可落地的类型与字段。
> 立场：骨架期不引新依赖；P0 改动全部为纯结构体 + 纯函数，可被现有 `rstest` 真值表穷举；P1/P2 标注前置条件，不把占位当已实现。

---

## 1. 结论速览

| 维度 | 标杆主流做法 | 本仓现状 | 本轮建议 | 优先级 |
| --- | --- | --- | --- | --- |
| 注册 | `(op, dispatch_key) → kernel` 静态表；工厂闭包构造 | `Dispatcher` 三张表（exact / fallback / named）+ 按名绑定 | 保留表结构；候选描述符挂资格谓词与工厂 | P0 |
| 资格判定 | ORT `Supports` 类型/设备谓词；SGLang 能力矩阵 | 仅 `accepts_dtype` 单点过滤 | 抽 `KernelEligibility` 结构化谓词（精度/布局/ISA/能力/形状区间） | P0 |
| 策略选核 | TVM `FTVMStrategy(target, attrs, types)`；策略链 + 代价 | `strategy_rank` → `autotune_cost`（默认 0） | 资格过滤在前；策略链排序居中；画像/缓存分在后 | P0/P1 |
| 候选变体 | CUTLASS 搜索空间（tile/cluster/pipeline）；TRT tactic 列表 | 一个算子一条 `KernelPolicy`（单组 tile/threads/isa） | 引入 `CandidateSpec` 清单；骨架期解析为一条默认候选 | P0 结构 / P1 多候选 |
| 回退 | PyTorch redispatch + fallback kernel；ORT EP 级降级 | 算子名级 `fallback` 链（存在性/环路已校验） | 补同算子内核级 redispatch；保留算子名链 | P1 |
| 调优缓存 | TRT timing cache；CUTLASS JIT 编译缓存；实测计时复用 | `BenchSpec` 只登记示例形状与估算 ops/bytes | 调优结果条目化落盘；冷启动用画像启发式 | P1 |
| 扩展点 | PyTorch PrivateUse；Burn `#[backend_extension]`；inventory 跨 crate 提交 | `OpKind::Custom`、`Framework` 开放字符串 | 开放位保留；跨 crate 静态注册留 P2 决策 | P2 |

**一句话判断**：本仓注册表、策略链、回退链三条主干方向正确，与标杆同构；最大的架构缺口是**资格谓词单薄**（只能判精度）与**候选模型单一**（一个算子只有一组调参）。最该先做的是把"能不能跑"从散落的 `if` 收敛成结构化规格对象，把"用哪组参数"从单值扩成候选清单——这两步纯配置化、不碰 FFI，且能直接减少分发层的条件分支代码。

---

## 2. 标杆机制拆解（含出处）

### 2.1 PyTorch Dispatcher：中心化 schema + 派发键优先级 + redispatch

- `native_functions.yaml` 是算子事实源：每条登记签名与各后端实现，代码生成声明、绑定与派发表；运行时按 `(operator, dispatch key)` 查表。
- 每个张量携带 `DispatchKeySet`（CPU/CUDA/Autograd…），活动键集 = 张量键 ∪ 线程局部包含集 − 排除集；键编号决定优先级，最高优先级键的内核先跑，之后 **redispatch** 到后端内核。
- 后端扩展用保留键 `PrivateUse1/2/3`；可注册 **fallback kernel**，新后端缺的算子回退 CPU 保证可用性。
- 出处：<https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/>、<https://pytorch.org/tutorials/advanced/extend_dispatcher>、<https://docs.pytorch.org/tutorials/advanced/privateuseone.html>

**对本仓的映射**：`OpKey{kind, device, dtype, layout}` 对应 `(op, dispatch key)` 表；`named_fallback` + `fallback` 对应 fallback kernel；`OpKind::Custom` 对应 PrivateUse 扩展位。差距：redispatch 目前只到算子名链，未到同算子多候选内核。

### 2.2 ONNX Runtime：工厂 + 能力谓词 + EP 优先级

- 每个执行提供者（EP）注册一组 `OpKernel` 工厂；内核在构造/适配阶段用 **类型约束与能力检查**（输入输出类型、设备、属性支持度）声明自己能否处理该实例。
- EP 按优先级排列，逐 EP 尝试；内核可选注册（不支持的算子跳过，不报错），未命中回退 CPU。
- 出处：ORT 代码库 `src/onnxruntime/core/framework/op_kernel.h` / `execution_provider.h`（搜索结果：<https://onnxruntime.ai/docs/execution-providers/>）

**对本仓的映射**：`accepts_dtype` 是能力谓词的雏形，但只有一维。资格谓词应扩成与 ORT `OpKernel::Supports` 同构的结构化检查对象。

### 2.3 TVM Relay/Relax：算子注册表挂策略属性；策略函数按 target+属性+类型选核

- 算子在注册表上挂多个属性：`compute`、`schedule`、`FTVMStrategy`；策略函数签名 `(attrs, inputs, out_type, target)` 决定目标上用哪套 compute/schedule 实现。TOPI 只放纯 compute/schedule 函数，不含派发逻辑。
- BYOC 被统一成 `IRModule ⇒ IRModule` 的 pass：划分、代码生成、外部符号调用都走同一个变换接口，智能搜索可作为独立 pass 叠加。
- Relax VM 只做控制流编排（`Call/Ret/Goto/If` 四条指令），数学计算全部派发到底层 TIR 内核或外部库。
- 出处：<https://discuss.tvm.apache.org/t/relay-op-strategy/5247/5>、<https://discuss.tvm.apache.org/t/discuss-byoc-under-relax/14246>、<http://raw.githubusercontent.com/apache/tvm/main/docs/arch/index.rst>

**对本仓的映射**：`KernelOp::def` + `forward` 对应 compute/schedule 分离；`graph.rs` 的 VMExecutor 对应 Relax VM 编排位。策略选择应能读取 target（设备/能力）+ attrs + 输入类型，而不是只看偏好链位次。

### 2.4 TensorRT / Torch-TRT：tactic 候选 + 构建期实测 + 计时缓存

- 构建期枚举全部 tactic，按实测延迟选最快；`setAvgTimingIterations` 控制平均迭代数；**timing cache** 把"某层配置 → 延迟"记录下来，同配置复用，跨构建保持确定性。
- 优化级别控制 tactic 搜索时长；Torch-TRT 的搜索算法分 `fast`（一次改一个旋钮）/ `full`（笛卡尔积）/ `mixed`（先 fast 再对有效旋钮组合），并带精度阈值与余弦校验。
- 出处：<https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html>、<https://docs.pytorch.org/TensorRT/user_guide/performance_tuning.html>

**对本仓的映射**：`BenchSpec{m,k,n,ops,bytes}` 是画像登记位，但没有实测结果回填。调优缓存的键应是 `(算子, 形状画像, 设备, 栈, 精度, 候选)`，值是候选 + 实测 ns + 分块；`min_gain` 门槛避免在收益不足时切换。

### 2.5 CUTLASS / cuBLASDx：参数化搜索空间，编译一次缓存复用

- 搜索空间显式参数化：MMA tile（M/N/K）、cluster 形状、流水线深度、TMA 拷贝、2-CTA 指令等；不同形状/精度需要不同参数组合。
- 大 tile 提高数据复用，但寄存器占用随 `M·N` 增长；流水线深度超过 K-tile 数不再带来重叠，只白占共享内存。
- 内核编译有开销，必须 `compile()` 一次后缓存 JIT 执行体复用。
- 出处：<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/autotuning_gemm.html>、<https://docs.nvidia.com/cuda/cublasdx/performance_guide_coarse_solution.html>

**对本仓的映射**：`KernelPolicy{tile_m,tile_n,tile_k,threads,isa}` 已是参数占位，但只有单组值；应演进为候选清单，每个候选带自己的 tile 组合与形状适用区间。tile 不是越大越好，资格谓词里应能按形状区间约束候选。

### 2.6 SGLang：能力矩阵 + 条件化自动选后端 + 显式覆写 + 分阶段后端

- 未指定后端时，按**硬件架构 × 模型架构 × 精度 × page size × 滑窗/多模态**条件自动选；后端能力以矩阵声明（是否支持 page size 1、FP8 KV、滑窗、多模态）。
- 可 `--attention-backend` 显式覆写；`--attention-backend-config` 接受配置文件 / JSON 串 / 键值对；prefill 与 decode 可挂不同后端，混合封装器按阶段调度。
- 出处：<https://sgl-project.github.io/advanced_features/attention_backend.html>、<https://docs.sglang.io/docs/advanced_features/attention_backend.md>

**对本仓的映射**：设备档案 `DeviceEntry{dtypes, isas, frameworks, accelerator}` 是能力矩阵雏形；`OperatorConfig` 可补"适用栈/能力标志/形状区间"声明；运行时覆写路径已有三层合并（默认 → 档案 → overlay）。

### 2.7 Burn：Tensor → Bridge → Dispatch → Backend；装饰器堆叠后端

- 后端 trait 定义原始算子；用户张量与模块运行时擦除派发；`burn-dispatch` 按运行时张量与设备选后端，并路由 autodiff/检查点上下文；扩展用 `#[backend_extension]` 生成 Dispatch 实现。
- Autodiff、kernel fusion 是**装饰器**包裹在具体后端之外，可组合（Fusion ∘ Autodiff ∘ Cube）。
- 出处：<https://burn.dev/books/burn/advanced/backend-extension/>、<https://burn.dev/books/contributor/project-architecture/tensor.html>、<https://crates.io/crates/burn/0.21.0>

**对本仓的映射**：`pipeline → dispatch → device/framework` 与该栈同构；`Backend` trait 装饰位（autodiff/fusion）留 P2。

### 2.8 Rust 静态注册表实践：inventory / linkme 分布式切片

- `inventory::submit!` 可在任意源文件提交插件条目，`inventory::iter::<T>` 跨文件聚合，无需中央清单；`linkme::distributed_slice` 由链接器把分散元素聚合成连续静态切片。
- 配合 proc-macro 可由类型签名自动生成注册条目（RisingWave `#[function]` 模式）。
- 出处：<https://docs.rs/inventory/latest/inventory/>、<https://docs.rs/linkme/0.3.38/linkme/>、<https://risingwave.com/blog/simplifying-sql-function-implementation-with-rust-procedural-macro/>

**对本仓的判断**：骨架期唯一直接依赖是 `toml`，当前 `HashMap` 注册表足够；跨 crate 静态注册等真实后端插件出现后再决策，不提前引依赖。

---

## 3. 设计模式选型：用什么、不用什么、为什么

### 3.1 采纳并落地的模式

| 模式 | 本仓落点 | 说明 |
| --- | --- | --- |
| **注册表 Registry** | `Dispatcher{exact, fallback, named, named_fallback, op_configs}` | 内核按 `OpKey` 与按名双轨注册；新增内核不改编发主干。 |
| **策略 Strategy** | `KernelStrategy` 四档 + `KernelOp/Operator` 多态 trait | 同一算子多套实现；偏好链决定位次。 |
| **规格/谓词 Specification** | 待抽 `KernelEligibility`（P0） | 把"精度/布局/ISA/能力/形状区间是否满足"收敛成一个可组合、可单测的谓词对象，取代散落条件。 |
| **工厂 Factory** | 候选构造闭包（P1 显式化） | 档案声明候选档位，注册表持 `Fn() -> Arc<dyn Kernel>`；骨架期由装配桥直接构造。 |
| **职责链 CoR** | `OperatorConfig.fallback` 算子名链 + 策略链 | 两级链：栈内候选策略链 → 算子名降级链；启动期已做存在性与环路校验。 |
| **备忘录/缓存 Cache** | 待加调优结果表（P1） | `(画像,设备,栈,精度) → 候选/计时/tile`，冷启动命中缓存，避免重复测量与编译。 |
| **装饰器 Decorator** | `Backend`/`Context` 包裹位（P2） | autodiff、fusion、profiling 作为外层装饰组合，不改内核。 |
| **门面 Facade** | `Dispatcher::run` / `run_named` | 注册/过滤/排序/回退/执行收口，调用方只看两个入口。 |
| **模板方法 Template Method** | `KernelOp::def` + `forward` | 契约固定签名，调参经 `KernelPolicy` 注入；内核只填实现。 |
| **插件/扩展点** | `OpKind::Custom`、`Framework` 开放字符串 | 新算子/新栈走档案与开放名，不具名枚举；静态注册机制留 P2。 |

### 3.2 明确不采用的模式及理由

- **Singleton**：全局唯一注册表由装配期构造 + `Arc` 传递；需要时用 `OnceLock`，不搞 GoF 单体。
- **Visitor**：算子族是封闭枚举 + `Custom` 兜底，`match` 足够；双分派 Visitor 在 Rust 里得不偿失。
- **Builder**：配置已是"默认值 → 档案 → overlay"三层合并（`ProfileConfig::merge`），比链式 builder 更适合档案驱动。
- **命令模式**：图 IR 的 `VMInstruction` 已承担命令角色，不必再抽一层。

---

## 4. 本仓现状对照与差距矩阵

### 4.1 现状组件（源码事实）

- 契约层 `prof/operator.rs`：`OpKind`（21 内置族 + `Custom(String)`）、`AttrMap/AttrValue`（i64/f32/bool/str/shape + 五类访问器）、`OpDef{kind,name,inputs,outputs,attrs}`、单态 `KernelOp<B,E>`、擦除态 `Operator`。
- 配置层 `config/operator.rs`：`TensorSpec{rank,dims,dtype,layout}`、`ToleranceSpec`、`BenchSpec{name,m,k,n,fill,sample_size,measure_secs,ops,bytes}`、`OperatorConfig`、`OperatorSetConfig`（按名合并 + 唯一性/回退存在性/环路校验）。
- 策略 `config/policy.rs`：`KernelStrategy{Reference,Vectorized,Blas,Vendor}`、`KernelPolicy{strategy,tile_m,tile_n,tile_k,threads,isa}`。
- 调度 `pipeline/dispatch.rs`：`OpKey{kind,device,dtype,layout}`、`Kernel`（`key/strategy/autotune_cost`）、`Dispatcher`；`select_name` 先取 cfg 偏好覆盖设备/精度/布局，再按 `accepts_dtype` 过滤，`pick_best` 按策略位次 → 代价排序，随后 `named_fallback` → `fallback` 名链降级。
- 适配 `device/framework.rs`：`Capability{fp16,bf16,fp8,int8,tensor_core,shared_mem_bytes,max_threads}`、`FrameworkAdapter`、`FrameworkRegistry{register,select,resolve,frameworks_for}`、`compiled()` 六条 feature 门控。
- 档案 `operators.toml`：21 算子；`matmul` 链 `[Reference,Blas,Vendor]`；`gemv/attention` 回退 `[matmul]`；rms_norm `eps=1e-5`；基准档与容差按 dtype 登记。

### 4.2 差距清单（按架构影响排序）

| # | 差距 | 现状代码位置 | 标杆对照 | 影响 |
| --- | --- | --- | --- | --- |
| G1 | **资格谓词只有精度一维**：`accepts_dtype` 是唯一过滤条件；布局/设备/ISA/能力标志/形状区间不参与候选资格判定 | `OperatorConfig::accepts_dtype`；`select_name` 过滤段 | ORT `Supports`；SGLang 能力矩阵 | 不匹配的候选也会进排序；错误原因只能笼统报 "no kernel registered" |
| G2 | **候选模型单一**：一个算子一条 `KernelPolicy`，tile/threads/isa 单组值；无变体清单与形状适用区间 | `KernelPolicy`；`OperatorConfig.policy` | CUTLASS 搜索空间；TRT tactic 列表 | 小形状与大形状共用同一组 tile，形状越界时无备选 |
| G3 | **打分维度不足**：排序 = 策略位次 → `autotune_cost`（默认 0）；无形状画像匹配度、无能力契合度、无实测计时 | `pick_best` | TVM strategy；TRT 实测选优 | 同档位候选退化为注册顺序，确定性差 |
| G4 | **回退只到算子名级**：同算子多候选失败后不 redispatch 到下一候选；`select` 精确键落空直接族回退 | `select_name_inner`；`select` | PyTorch redispatch + fallback kernel | 一个候选启动失败即整体降级，浪费已匹配的候选 |
| G5 | **签名双份维护**：`OpDef`（`inputs/outputs: Vec<Shape>`）与 `OperatorConfig`（`inputs/outputs: Vec<TensorSpec>`）各填一份；装配时两处对齐 | `OpDef` / `OperatorConfig` | PyTorch 单一 schema 源 | 签名漂移风险；映射代码重复 |
| G6 | **无调优结果缓存**：bench 只有估算工作量，无实测 ns 回填；同画像重复测量 | `BenchSpec` | TRT timing cache；CUTLASS JIT cache | 冷启动重复编译/测量；结果不可复现 |
| G7 | **能力画像未参与选核**：`Capability` 由档案派生，但选核不读 `fp16/int8/tensor_core` 等标志 | `entry_capability`；`select_name` | SGLang 硬件条件选择 | 无 tensor_core 的设备也可能排到 Vendor 档 |
| G8 | **编译门控与资格未贯通**：`compiled()` 六条 `cfg!` OR 在适配装配侧；候选资格不读栈是否已编译 | `framework.rs::compiled` | ORT EP 可用性检查 | 档案登记了未编译栈时，解析侧靠装配顺序兜底 |

### 4.3 不变量（本轮及后续都不得破坏）

- `device.toml` 22 设备、`operators.toml` 21 算子；matmul 策略链 `[Reference,Blas,Vendor]`；`gemv/attention` fallback `["matmul"]`；rms_norm `eps=Some(1e-5)`；matmul/gemv/attention 各 1 基准档。
- 档案未知键拒绝；子配置内部不变量 + 跨配置对账（量化方案 ↔ 存储精度族）；`[meta] schema_version` 锚点。
- 测试只走自研 `rstest!` / `bench!` / `iai!`，禁止裸 `#[test]`；断言体不允许 `?`。
- 生产代码无 `unwrap/expect`（仅 `#[cfg(test)]` 夹具内允许）。

---

## 5. 目标分层架构

```
┌─────────────────────────────────────────────────────────────┐
│ 配置画像层  config/                                            │
│  OperatorConfig · CandidateSpec · KernelPolicy · TensorSpec  │
│  BenchSpec · ToleranceSpec · 资格谓词装配（档案 → typed 结构） │
├─────────────────────────────────────────────────────────────┤
│ 契约层  prof/                                                 │
│  OpKind · AttrMap · OpDef · KernelOp<B,E> · Operator(dyn)    │
│  KernelEligibility（纯数据规格，无后端依赖）                  │
├─────────────────────────────────────────────────────────────┤
│ 调度层  pipeline/dispatch/                                    │
│  Registry → Eligibility 过滤 → 策略链排序 → 画像/缓存打分     │
│  → 候选 redispatch → 算子名 fallback 链 → 错误归因            │
├─────────────────────────────────────────────────────────────┤
│ 适配层  device/framework/                                     │
│  FrameworkAdapter · Capability（档案派生 + P2 实测校正）      │
└─────────────────────────────────────────────────────────────┘
```

依赖方向保持：`config` → `prof`/`device`/`dtype`/`std`；`pipeline` 依赖以上；`device` 不回引上层；`prof` 不回引 `pipeline`。资格谓词是纯数据 + 纯判定函数，放在 `config` 或 `prof`（不依赖后端 trait），调度层只读取不构造规则。

---

## 6. 配置文件 schema 演进（TOML，v1 兼容）

### 6.1 设计原则

- 新增字段全部缺省兜底；旧档案（`schema_version = 1`）继续可解析，缺省行为等价现状。
- 未知键仍拒绝；候选/资格段在 `validate` 阶段做合法性（策略名、栈名、维度非负、候选不重复）。
- 配置只声明"能跑什么、偏好什么"，**不绑定实现**；内核仍按名注册到 `Dispatcher`。

### 6.2 v2 草案（增量字段，不改动既有断言字段）

```toml
[meta]
schema_version = 2

[[operator]]
name = "matmul"
kind = "matmul"
enabled = true
dtypes = ["f32", "f16", "bf16"]
layout = "row_major"
fallback = ["gemv"]
tolerance = { atol = 1e-5, rtol = 1e-5 }

# 候选变体清单：同一算子可登记多个档位；过滤 → 排序 → 择优
[[operator.candidate]]
strategy = "blas"
framework = "cuda"            # 适用栈；缺省 = 设备档案所列栈均可
isa = "vendor"
tile_m = 128
tile_n = 128
tile_k = 32
threads = 0

# 资格谓词（缺省字段 = 不限制）
[operator.candidate.requires]
dtypes = ["f16", "bf16"]
layouts = ["row_major"]
min_m = 64
min_n = 64
min_k = 16
capability = ["tensor_core"]   # 对应 Capability 标志位

# 形状画像：供冷启动启发式就近匹配；与 bench 对齐
shape_profile = { m = 128, k = 128, n = 128 }

[[operator.candidate]]
strategy = "reference"         # 兜底候选：无 requires，任何形状/精度放行

# 调优缓存段（P1；骨架期可只落内存表）
[tuning]
cache_file = ".cargo/tuning/matmul.cache.toml"
search = "fast"               # fast | full | mixed（对标 Torch-TRT）
avg_iterations = 4
min_gain = 0.03                # 收益不足 3% 不切换候选

[[tuning.result]]
op = "matmul"
framework = "cuda"
dtype = "f16"
shape = [256, 256, 256]
candidate = "blas"
tile = [128, 128, 32]
ns = 4120
```

### 6.3 字段映射到现有类型

| 档案字段 | 目标类型 | 现状对应 |
| --- | --- | --- |
| `candidate.strategy` | `KernelStrategy` | `KernelPolicy.strategy` 单值 |
| `candidate.framework` | `Framework` 开放字符串 | 设备档案 `frameworks` |
| `candidate.tile_m/n/k`、`threads`、`isa` | `KernelPolicy` | 现有单组值移入候选 |
| `requires.dtypes/layouts/isas` | `KernelEligibility` | `accepts_dtype` 扩维 |
| `requires.capability` | `Capability` 标志子集 | `entry_capability` 派生 |
| `requires.min_*` | 形状下界 | `TensorSpec.dims` 扩展为区间 |
| `shape_profile` | 画像三元组 | `BenchSpec{m,k,n}` |
| `tuning.result.ns/tile` | 缓存条目 | 暂缺 |

---

## 7. 落地路线（按前置条件分级）

### P0：骨架内可落地（纯结构体/纯函数，不引依赖，不碰 FFI）

1. **抽 `KernelEligibility` 规格对象**
   - 字段：`dtypes: Vec<DType>`、`layouts: Vec<MemoryLayout>`、`isas: Vec<IsaPreference>`、`capability: Vec<&'static str>`、形状下界 `min_m/min_n/min_k`。
   - 方法 `matches(dtype, layout, isa, capability: &Capability, shape: &[usize]) -> bool`；空集合放行。
   - 从 `OperatorConfig` 派生（`dtypes` 复用，其余缺省）；真值表用 `rstest!` 穷举命中/错型/越界。
   - **质量收益**：资格判定集中一处；**代码减量**：`select_name` 内散落条件收敛为一次 `eligible.matches(..)`。

2. **选核管线接入资格过滤**
   - `pick_best` 前置过滤：候选必须过 `KernelEligibility`；`Capability` 从活动适配读取参与判定。
   - 不命中时错误归因细化：缺精度 / 缺布局 / 缺能力 / 形状过小，进 `FrameError::Dispatch.reason`。
   - **性能收益**：不匹配候选不进排序比较；**质量收益**：排障信息可定位。

3. **签名单一事实源**
   - `OpDef` 由 `OperatorConfig` 派生（装配桥一处构造：kind/name/attrs/shape 引用），删除双向手工对齐。
   - **代码减量**：消除两处签名填充与潜在漂移。

4. **画像启发式打分（无实测时的静态 tie-break）**
   - 同策略位次内，按 `shape_profile` 与输入形状的距离（归一化最大相对差）排序；距离近者优先。
   - **性能收益**：小形状不再被大 tile 候选占用；仅作静态启发式，实测缓存到位后让位。

5. **`CandidateSpec` 清单结构预留**
   - 档案可声明多候选；骨架期无候选清单时由现有 `KernelPolicy` 生成一条默认候选，行为与现状等价。
   - 为 P1 多变体选型铺路，避免后续改注册表键结构。

### P1：需要内核/FFI 配合

6. **内核级 redispatch**：同算子候选依次尝试；某候选 `forward` 返回 `Dispatch` 类错误时，顺延下一 eligible 候选；全部失败再走算子名 fallback 链。
7. **调优结果缓存**：内存表 `(op, shape 画像, device, framework, dtype) → 候选/ns/tile`；`BenchSpec` 驱动冷启动；`min_gain` 门槛；条目可序列化（TOML 先行，JSON codec 属既定 P2）。
8. **多候选变体选型**：`CandidateSpec` 全量解析；形状区间约束生效；tile 组合按画像命中。
9. **Capability 实测校正**：运行时探测线程数/共享内存/精度支持，校正档案静态画像。

### P2：扩展与外部编译

10. **跨 crate 静态注册**：评估 `inventory`/`linkme`，厂商后端在各自 crate 提交条目，主仓不维护中央清单。
11. **JIT 内核编译缓存**：编译一次缓存执行体（对标 CUTLASS `cute.compile` 缓存）。
12. **BYOC 式外部编译 pass**：子图划分 → 外部代码生成 → 符号调用，统一为 IRModule ⇒ IRModule 变换。
13. **装饰器堆叠**：autodiff / fusion / profiling 作为外层装饰组合后端。

---

## 8. 风险与自检

### 8.1 风险控制

- **配置兼容**：v2 新字段全部缺省；v1 档案解析路径不变；`schema_version` 校验先行。
- **不过度抽象**：P0 只抽资格谓词与候选结构，不提前实现 autotune/跨 crate 注册；模式落地以当前代码缺口为准。
- **性能不回退**：资格过滤是纯比较，开销为 O(候选数 × 谓词字段数)；打分只在同档位 tie-break 时计算距离。
- **测试口径**：新谓词/派生结构全部配 `rstest!` 真值表；既有 21 算子档案断言保持绿。

### 8.2 本轮自检清单

- [x] 每个标杆结论附出处 URL（见 §2）。
- [x] 每条建议映射到本仓具体类型/字段（§4.1、§6.3）。
- [x] 区分 P0（骨架可做）/ P1（需内核）/ P2（外部扩展），不把占位当已实现。
- [x] 未新增运行时依赖；未改动档案断言字段。
- [ ] P0 落地前需复跑门禁：`cargo check` 双形态、`clippy` 0、`fmt` 干净、`cargo test --workspace --all-targets` 全绿；测试计数变化同步 README。

### 8.3 待决策项（需要后续轮次拍板）

- 资格谓词归属：`config`（随档案装配）还是 `prof`（随契约层）；倾向 `config`，谓词读取配置字段，调度层只读。
- 缓存序列化格式：TOML 先行还是等 JSON codec；倾向 TOML 与现有档案链路复用同一解析原语。
- 候选工厂签名：`Fn() -> Arc<dyn Kernel>` 还是带 `&Context` 构造；待真实后端接入时定。

---

## 9. 参考来源

- PyTorch Dispatcher：<https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/>、<https://docs.pytorch.org/tutorials/advanced/dispatcher.html>、<https://pytorch.org/tutorials/advanced/extend_dispatcher>、<https://docs.pytorch.org/tutorials/advanced/privateuseone.html>、<https://docs.pytorch.org/docs/2.12/accelerator/operators.html>
- ONNX Runtime：<https://onnxruntime.ai/docs/execution-providers/>
- TVM：<https://discuss.tvm.apache.org/t/relay-op-strategy/5247/5>、<https://discuss.tvm.apache.org/t/discuss-byoc-under-relax/14246>、<http://raw.githubusercontent.com/apache/tvm/main/docs/arch/index.rst>
- TensorRT / Torch-TRT：<https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html>、<https://docs.pytorch.org/TensorRT/user_guide/performance_tuning.html>
- CUTLASS / cuBLASDx：<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/autotuning_gemm.html>、<https://docs.nvidia.com/cuda/cublasdx/performance_guide_coarse_solution.html>
- SGLang：<https://sgl-project.github.io/advanced_features/attention_backend.html>、<https://docs.sglang.io/docs/advanced_features/attention_backend.md>、<https://sgl-project.github.io/diffusion/performance/attention_backends.html>
- Burn：<https://burn.dev/books/burn/advanced/backend-extension/>、<https://burn.dev/books/contributor/project-architecture/tensor.html>、<https://crates.io/crates/burn/0.21.0>、<https://docs.rs/burn/0.22.1/burn/backend/index.html>
- Rust 注册表：<https://docs.rs/inventory/latest/inventory/>、<https://docs.rs/linkme/0.3.38/linkme/>、<https://risingwave.com/blog/simplifying-sql-function-implementation-with-rust-procedural-macro/>
- GEMM 分块与形状边界：<https://docs.mthreads.com/musa-sdk/version-5.2.0/programming_guide/performance_tuning/gemm_gemv_optimization/>、<https://arxiv.org/html/2605.29752>、<https://rocm.blogs.amd.com/software-tools-optimization/mi450-asm-fp4-gemm-opt/README.html>
