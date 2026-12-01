# nn 层抽象与配置化架构设计文档

> 适用范围：`src/nn`（模型层组件）。目标是在复用 `src/prof`（模块 / 参数 / 算子契约）与
> `src/device`（档案登记 / 适配注册表 / 正交轴）既有优点的前提下，把模型层重构为
> **泛型双轨、档案驱动、工厂装配、样板最小、长期不腐化** 的抽象体系。
>
> 事实口径：本文所有现状结论均回链源码锚点；现状未实现的能力一律标注「源码未明确体现」，
> 不把提案写成既有事实。调研对标来自公开框架文档，引用链接见 §3。

---

## 0. 现状定位与设计立场

### 0.1 模块定位（现状）

`src/nn` 是经典神经网络层集合：线性、嵌入、归一化、激活、组合容器。每层只声明参数与
前向契约，具体计算经 `KernelRegistry` 选核下发，层定义不绑定注册表结构、设备内核或厂商后端
【`src/nn/contract.rs:25`】。层参数树复用 `prof::Module`（参数唯一所有者 `ParamStore`），
前向计算走 `pipeline::run_one`【`src/nn/layers.rs:79`】。

### 0.2 设计立场

1. **不另造参数树 / 算子契约**：参数注册、state dict、按名回填沿用 `prof::Module`；算子族、
   属性、签名沿用 `prof::operator`。nn 只做「层」这一层抽象。
2. **配置与实现分离**：层蓝图（超参、参数规格、子层引用、算子链）进档案；内核仍按名登记进
   `Dispatcher`，档案不绑实现【对标算子层既有口径：配置只登记签名 / 偏好 / 回退，内核另行绑定
   `src/pipeline/dispatch/registry.rs:120-125`】。
3. **开闭原则落地**：新增一种网络层 = 新增一个工厂实现 + 一条档案条目；核心 trait、注册表、
   解析器不改。核心代码里不出现按具体层类型的 `match` 分支。
4. **静态 / 动态分工**：装配边界用 `dyn Layer` 擦除；后端 / 精度单态计算留在泛型轨，不进 vtable。
5. **样板只写一次**：参数 / 子模块遍历、state dict 递归、按名校验由通用机制派生，叶子层只声明
   字段、超参与前向本体。

---

## 1. 现状盘点（源码事实）

> 本节为重构前基线快照：层实现原集中在旧单文件 `nn.rs`（已删除并按关注点拆分为
> `kind/core/spec/contract/layers`，见附录 A）；下列行号为快照行号，落地后状态以附录 B 为准。

### 1.1 既有层清单

| # | 层 | 结构体 | 构造 | `Layer` 实现 | `Module` 实现 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 线性 `y = xW + b` | `Linear` `src/nn/layers.rs:26` | `new` | `forward_one` | `Module` 委托 core | 有参数，偏置可选 |
| 2 | 嵌入查表 | `Embedding` `src/nn/layers.rs:122` | `new` | `forward_one` | `Module` 委托 core | 有参数 |
| 3 | RMS 归一化 | `RmsNorm` `src/nn/layers.rs:186` | `new` | `forward_one` | `Module` 委托 core | 有参数，`eps` 进 attrs |
| 4 | 层归一化 | `LayerNorm` `src/nn/layers.rs:256` | `new` | `forward_one` | `Module` 委托 core | 有参数，`eps` 进 attrs |
| 5 | Softmax | `Softmax` `src/nn/layers.rs:328` | `new` | `forward_one` | `Module` 委托 core | 无参数 |
| 6 | GELU | `Gelu` `src/nn/layers.rs:368` | `new` | `forward_one` | `Module` 委托 core | 无参数 |
| 7 | 门控 MLP | `GatedMlp` `src/nn/layers.rs:404` | `new` | `forward_one` | 子层递归 | 组合 3 个线性层 |
| 8 | 顺序容器 | `Sequential` `src/nn/layers.rs:466` | `new/push` | `forward_one` | 子层递归 | 子层 `Vec<Box<dyn Layer>>` |
| 9 | 残差包装 | `Residual` `src/nn/layers.rs:537` | `new` | `forward_one` | 子层递归 | 单子层包装 |

> 【事实】9 个生产层各 1 份 `impl Layer` + 1 份 `impl Module`；测试桩 `StubLayer`
> 另见 `:531-568`（其 `impl Layer` `:545`、`impl Module` `:556`，不计入生产层）。

### 1.2 既有抽象接缝

| 接缝 | 现状 | 锚点 |
| --- | --- | --- |
| 层 trait | `Layer: Module + Send + Sync + 'static`；`forward(ctx, registry, &[TensorView]) -> Result<Vec<TensorView>>` 数组签名，默认包装 `forward_one` | `src/nn/contract.rs:25-58` |
| 参数树基类 | `Module`：name / parameters / parameters_mut / children / children_mut，叶子默认空实现；`state_dict` / `load_state_dict` 递归 | `src/prof/module.rs:12-75` |
| 递归收集 | `collect`（参数 + 子模块点分路径）/ `load`（按名回填） | `src/prof/module.rs:43-69` |
| 参数 | `Parameter`：name / tensor / requires_grad / grad；`trainable` / `frozen` 两态 | `src/prof/parameter.rs:10-36` |
| 参数集合 | `ParameterSet`：迭代 / trainable 过滤 / 按名 `get` | `src/prof/parameter.rs:85-120` |
| 算子族 | `OpKind`：封闭单元变体 + `Custom(String)` 开放兜底；`as_str` / `from_name` 双向映射 | `src/prof/operator.rs:15-114` |
| 属性表 | `AttrMap`：I64 / F32 / Bool / Str / Shape 五类值，类型化访问器 | `src/prof/operator.rs:119-183` |
| 算子签名 | `OpDef { kind, name, inputs, outputs, attrs }` | `src/prof/operator.rs:187-206` |
| 泛型单态算子 | `KernelOp<B: Backend, E: Scalar>`：关联定义 + 单态前向 | `src/prof/operator.rs:227-233` |
| 擦除算子契约 | `Operator`（dyn vtable）；`Kernel` 扩选核键 / 策略 / 代价 | `src/pipeline/dispatch/contract.rs:22-69` |
| 模块泛型前向 | `Forward<B, E>`：后端关联张量单态前向 | `src/prof/module.rs:81-84` |
| 选核执行 | `KernelRegistry`：select / select_name / run / run_named / config | `src/pipeline/dispatch/contract.rs:88-129` |
| 单算子便捷路径 | `run_one(ctx, registry, OpKind, inputs, label)` → `registry.run` 后取首输出 | `src/pipeline/pipeline.rs:52-61` |
| 设备档案 | `DeviceEntry` 三轴（身份 / 软件 / 画像）+ `validate` 不变量 + overlay 合并 | `src/device/registry.rs:41-217` |
| 适配注册表 | `FrameworkAdapter` dyn 契约 + `FrameworkRegistry::from_archive / register / select / resolve` | `src/device/framework.rs:112-362` |
| 档案解析口径 | 未知键拒绝（`DEVICE_KEYS` 白名单）、`reject_unknown`、缺省兜底、最优值必须落在清单内 | `src/device/registry.rs:239-254,301-315` |
| 配置 trait | `Config::validate(&self) -> Result<()>` | `src/config/mod.rs:41-43` |
| 算子档案 | `OperatorConfig`：签名 / 精度集 / 能力要求 / attrs / 策略 / 回退链 / 容差 | `src/config/operator.rs:291-325` |

### 1.3 现状缺口（事实，非推断）

| 编号 | 缺口 | 证据锚点 | 后果 |
| --- | --- | --- | --- |
| D1 | **样板重复**：每个叶子层手写 `name()` + `parameters()` + `parameters_mut()`；容器手写 `children()` + `children_mut()` | `Linear :87-107`；`Embedding :150-162`；`RmsNorm :200-212`；`LayerNorm :250-262`；`Softmax :292-296`；`Gelu :320-324`；`GatedMlp :360-373`；`Sequential :422-441`；`Residual :479-492` | 新增一层约 15–25 行 trait 胶水；遍历逻辑分散，易漏写可变侧 |
| D2 | **属性通道断裂**：`eps` 存进结构体但前向丢弃（`let _ = self.eps;`），未进 `OpDef.attrs` | `RmsNorm :168,189`；`LayerNorm :218,239`；`OpDef.attrs` 字段 `src/prof/operator.rs:193`，构造时恒为默认空表 `:203` | 归一化超参无法下沉内核；档案里的 `attrs`（如 `eps`、`heads`）到不了执行路径 |
| D3 | **单 IO 契约**：`forward` 只收一个 `&TensorView`、返回一个 `TensorView`（基线）；本轮已改数组签名 `&[TensorView] -> Vec<TensorView>` | `src/nn/contract.rs:40-58` | 注意力（Q/K/V 多输入）、门控路由（gate + 专家列表）、RoPE、concat/gather 可在不破坏 trait 的前提下表达 |
| D4 | **无声明式装配**：层构造直接收 `Parameter`；无超参配置结构、无按名权重解析器、无档案工厂；模型级装配入口不存在 | `Linear::new :37-49`；`Embedding::new :115-122`；全仓 `nn::` 消费仅 prelude 再导出 `src/lib.rs:73` | 加层必须手写构造与接线；无法从蓝图 / 权重包递归装配整模型 |
| D5 | **参数 / 子模块双份登记口径**：容器子层清单手写一遍，参数清单手写一遍；与 `ModuleTree` 的容器化登记未统一 | `GatedMlp :366-372`；`Sequential :428-440`；`Residual :485-490`；对照 `ModuleTree` `src/prof/module.rs:88-133` | 子层增减要同步改两处遍历；state dict 路径依赖手写清单正确性 |
| D6 | **泛型后端轨未对接**：`Forward<B,E>` 已定义但 nn 层未实现；层全擦除；`LayerCore<B,E>` 仅预留 trait | `src/prof/module.rs:81-84`；`src/nn/contract.rs:64` | 后端 / 精度标记在层边界丢掉；后续单态计算要再补一层适配 |
| D7 | **导出漂移**：prelude 列 7 层，实际 9 层（基线）；本轮已对账补齐 9 层再导出 | `src/lib.rs:73` | 公共 API 与实现面已一致 |
| D8 | **状态分类未声明**：无 buffer / 持久化状态概念；无无状态标记；`Parameter` 的 `trainable / frozen` 两态未在层蓝图层声明 | `src/prof/parameter.rs:19-36` | 归一化 running 统计、掩码等持久化张量无处挂载；蓝图无法区分可训练 / 冻结参数 |
| D9 | **算子链隐式**：组合层前向手写调用序列（gate → silu → mul → down），无声明式步骤表 | `src/nn/layers.rs:438-442`；`op_chain` 字段见 `src/nn/spec.rs:45` | 图编译、形状校验、对拍基准无法从层蓝图静态推导 |
| D10 | **属性档案未贯通**：算子档案已解析 `attrs` 进 `OperatorConfig`，但 `OpDef` 构造时未回填 | 解析 `src/config/loader.rs:144,198-208`；配置字段 `src/config/operator.rs:305`；`OpDef::new` 空 attrs `src/prof/operator.rs:197-205`；参考桥 `src/pipeline/reference/bridge.rs:36` | 配置—执行之间断了一截；层属性下沉后需一并接通这段 |

> 【源码未明确体现】真实后端单态前向、权重按名自动匹配装配、模型级蓝图档案、层级 buffer
> 注册、声明式算子链的图 lowering，当前仓均无实现。

---

## 2. 设计目标（可度量）

| 编号 | 目标 | 度量口径 |
| --- | --- | --- |
| G1 | **抽象纯度** | `Layer` 契约只含身份、参数树、属性、前向；不引用具体注册表类型、设备句柄、后端张量类型；层内不写厂商 / 设备分支 |
| G2 | **样板最小** | 叶子层不再手写 `parameters / parameters_mut / children` 遍历；参数 / 子模块由容器或宏派生；单份注册源同时服务 state dict、前向访问、装配校验 |
| G3 | **配置驱动** | 层蓝图（kind、超参、参数规格、子层引用、算子链）进 TOML 档案；`LayerRegistry` 按蓝图递归装配；新增层不改核心 trait 与解析器 |
| G4 | **泛型双轨** | 擦除 `dyn Layer` 承担装配 / 组合；`LayerCore<B, E>` 承担后端单态计算；两轨在装配桥转换，泛型约束不进 vtable |
| G5 | **对象安全与零成本** | `dyn Layer` 上界为 `'static + Send + Sync`【`src/nn/contract.rs:25`】；擦除边界只传 `TensorView`；泛型核心可内联，无虚调用污染单态热点 |
| G6 | **长期防腐** | 开放层名走 `Custom(String)` 兜底；核心无按层 `match`；档案未知键装配期拒绝；参数 / 子模块关系派生不双写；轴正交扩展互不牵动 |

---

## 3. 业界对标调研

> 以下为公开框架在模块层的通行做法，作为本设计的参照系；本仓取舍见 §4、§6。

### 3.1 PyTorch `nn.Module`

- 参数 / 子模块 / buffer 三类持久对象统一注册：`register_parameter`、`register_module`、
  `register_buffer`；Python 侧把属性赋为 `nn.Parameter` 即自动登记，C++ 前端需显式注册
  （Rust 无反射，对应本仓应走容器 / 宏登记，而非依赖属性探测）。
- `named_parameters(recurse)` / `children()` / `state_dict` 按层级点分路径递归；
  `load_state_dict(strict)` 按名回填；`ParameterList` / `ParameterDict` 作为容器化登记手段。
- 来源：PyTorch Modules 文档 <RichMediaReference>["https://docs.pytorch.org/docs/2.14/notes/modules.html","https://pytorch.org/docs/1.13/generated/torch.nn.Module.html","https://docs.pytorch.org/tutorials/advanced/cpp_frontend.html"]</RichMediaReference>

### 3.2 candle（Rust）

- `Module` trait：`forward(&Tensor) -> Result<Tensor>` 单入单出；`ModuleT` 带 train/eval 标志；
  `FuncT` 把闭包包成层；每层配独立 `*Config`（如 `LayerNormConfig`、`ConvTranspose1dConfig`）。
- `VarBuilder` / `VarMap`：构造期按路径取权重；`vs.pp("ln1")` 给子模块加前缀；权重可从
  safetensors / varmap / 张量表按名解析，形状不符即报错；模型结构体由构造函数把各子层
  `VarBuilder` 前缀挂好。
- 来源：candle-nn 文档与 VarBuilder 文档 <RichMediaReference>["https://docs.rs/onde-candle-nn/0.11.1/candle_nn/","https://docs.rs/candle-nn-mold/0.9.10/candle_nn_mold/var_builder/type.VarBuilder.html","https://huggingface.github.io/candle/print.html"]</RichMediaReference>

### 3.3 HuggingFace config.json / 架构注册表

- `config.json` 只存结构超参（hidden_size、num_heads、num_hidden_layers、intermediate_size、
  vocab_size、rope_theta、rms_norm_eps、dtype 等），不存训练设置与权重。
- 架构字符串（`architectures[0]` / `model_type`）在一张 `ARCHITECTURES` 注册表里映射到
  `(Config 类, Model 类)`；配置类用 `read_cfg(类型, 键, 默认值)` 做类型化读取与缺省兜底；
  别名键（n_layer ↔ num_hidden_layers 等）在归一化层映射；标准装配顺序为
  embedding → blocks → norm → head。
- 来源：MAX 读取 HF 模型配置文档、ExLlamaV3 架构注册表、transformers.js 模型类型系统
  <RichMediaReference>["https://docs.modular.com/max/develop/read-model-config/","https://deepwiki.com/turboderp-org/exllamav3/3.1-command-line-interface","https://deepwiki.com/huggingface/transformers.js/3.1-model-type-system"]</RichMediaReference>

### 3.4 对标结论（对本仓的取舍）

| 维度 | 业界做法 | 本仓取舍 |
| --- | --- | --- |
| 参数登记 | PyTorch 属性探测 / candle 容器传入 | Rust 无反射：P0 用 `ParamStore` 容器显式登记；P1 上 `nn_module!` 宏；P2 再评估 derive 过程宏 |
| 超参结构 | candle 每层 `*Config`；Burn 式 `Config` 派生 | 每层一个 `LayerConfig` 结构，实现 `config::Config::validate`；缺省值兜底 |
| 权重装配 | candle `VarBuilder` 按名取前缀权重 | 引入蓝图 + 工厂；按名解析对接既有 `WeightBag` / `ParameterSet` |
| 架构注册 | HF 架构字符串 → (Config, Model) | `LayerKind` + `LayerFactory` 注册表；档案声明层名，工厂按名解析 |
| 前向签名 | 多数框架单入单出；注意力 / MoE 在模型层手工多分支 | trait 直接给多入多出数组签名，单入单出由默认包装兼容存量层 |
| 配置事实源 | config.json 只描述结构，不绑权重实现 | 层档案只声明规格 / 超参 / 子层引用；内核仍归 dispatch 注册表 |

> 【说明】Burn 的 `#[derive(Module)]` 字段自动收集与 `#[derive(Config)]` 构造模式在调研中
> 作为目标形态参照；本轮未取得可回链的官方文档 URL，其字段收集思路在 §6.5 作为 P2 方向
> 描述，不作为既有事实引用。

---

## 4. 从 prof / device 借鉴的优点映射

### 4.1 借鉴 `src/prof`（模块 / 参数 / 算子契约）

| prof 既有优点 | 现状锚点 | nn 落点 |
| --- | --- | --- |
| `Module` 默认空参数 / 空子模块，叶子与容器各覆写所需侧 | `src/prof/module.rs:17-28,72-74` | `Layer` 继承 `Module`；叶子默认无参数无子层；容器只覆写子模块侧 |
| state dict / 按名回填递归只写一份 | `src/prof/module.rs:31-69` | nn 不另写遍历；层参数 / 子模块登记进同一容器后自动复用 |
| `Parameter` 区分可训练 / 冻结 | `src/prof/parameter.rs:19-36` | 层蓝图 `ParamSpec.trainable` 声明；工厂据此选 `trainable` / `frozen` |
| `OpKind` 封闭族 + `Custom(String)` 开放兜底，名表双向同源 | `src/prof/operator.rs:15-114` | `LayerKind` 同构：稳定层进封闭枚举，实验层 / 第三方层走开放名 |
| `AttrMap` 五类值 + 类型化访问器，类型不符返回 `None` | `src/prof/operator.rs:127-183` | 层持有 `AttrMap`；`eps / heads / bias / activation / top_k` 等超参全部经此通道 |
| `OpDef` 承载签名与属性 | `src/prof/operator.rs:187-206` | 层前向把 `self.attrs()` 解包后填入 `OpDef.attrs`，闭合 D2 / D10 断裂 |
| `KernelOp<B, E>` 泛型核心不进 vtable，擦除适配在装配边界转换 | `src/prof/operator.rs:227-233`；桥接范式 `src/pipeline/dispatch/contract.rs:73-81` | `LayerCore<B, E>` 同构：单态核心 + 擦除适配器 |
| `Forward<B, E>` 模块单态前向契约 | `src/prof/module.rs:81-84` | 泛型轨前向签名对齐此契约；后续后端落地时直接对接 |

### 4.2 借鉴 `src/device`（档案登记 / 适配注册表 / 正交轴）

| device 既有优点 | 现状锚点 | nn 落点 |
| --- | --- | --- |
| 档案条目承载纯事实，`validate` 装配期对账不变量 | `src/device/registry.rs:41-72,168-209` | `LayerSpec` 条目 + `validate`：参数名唯一、子层名唯一、IO 弧数一致、eps>0、heads 可整除等 |
| 未知键白名单拒绝，不静默忽略拼写漂移 | `src/device/registry.rs:92,111,239-254` | 层档案键白名单 `LAYER_KEYS`；解析走同一 `reject_unknown` 口径 |
| 开放标签字符串 vs 封闭能力枚举：开放事实轴不封闭化 | `Framework` `src/device/framework.rs:26-53`；`CapabilityFlag` `:89-102` | 层名开放 `Custom`；稳定层族封闭枚举；资格 / 状态标志走封闭枚举 |
| `FrameworkAdapter` dyn 契约：framework / supports / handle / capability | `src/device/framework.rs:112-121` | `LayerFactory` dyn 契约：kind / build；装配期按蓝图构造 |
| 注册表 `from_archive` 常驻参考路径 + 档案遍历登记；`select / resolve` 解析兜底 | `src/device/framework.rs:268-353` | `LayerRegistry::from_archive / register / resolve / assemble`；内置层工厂常驻 |
| 编译门控与档案归属正交：`compiled()` 一处映射，档案只管归属 | `src/device/framework.rs:224-242` | 层 `enabled` 开关与档案归属正交；是否可用由注册 / 门控决定，档案不绑实现 |
| overlay 按键合并，同键整条覆盖、新条目并入 | `src/device/registry.rs:212-236` | 层蓝图档案 `merge(base, overlay)` 同构 |
| 反向关系全部派生，不在条目重复存字段 | `src/device/registry.rs:136-165` | 子层参数经 `children` 递归派生；叶子不重复登记下游参数 |
| 最优值必须落在支持清单内，缺省单项兜底 | `src/device/registry.rs:296-315` | 层超参枚举（激活类型等）必须落在该层支持集合内；省略时单项兜底 |
| 配置 trait 统一 `validate` 入口 | `src/config/mod.rs:41-43` | 每层 `LayerConfig` 实现同一 `Config` trait |

---

## 5. 目标态总体架构

### 5.1 分层与依赖方向

```
┌─────────────────────────────────────────────────────────────────────┐
│ 档案配置层  config / nn-spec                                          │
│  LayerSpecArchive · LayerSpec · ParamSpec · OpStep · LayerConfig      │
│  解析 → validate 不变量 → overlay 合并（档案只声明事实，不绑实现）        │
├─────────────────────────────────────────────────────────────────────┤
│ nn 契约层  src/nn/contract.rs（提案）                                   │
│  LayerKind · Layer(trait) · LayerFactory(trait) · LayerRegistry       │
│  LayerCore<B,E>（泛型单态轨）                                          │
│  复用 prof: Module · Parameter · ParameterSet · AttrMap · OpKind        │
├─────────────────────────────────────────────────────────────────────┤
│ 层实现层  src/nn/layers/（提案，按族拆文件）                            │
│  Linear · Embedding · RmsNorm · LayerNorm · Softmax · Gelu ·          │
│  GatedMlp · Sequential · Residual；后续 Attention / MoE / RoPE …       │
├─────────────────────────────────────────────────────────────────────┤
│ 调度执行层  pipeline / dispatch（现状，不变）                         │
│  KernelRegistry · Dispatcher · OpDef attrs 下沉 · run_one              │
└─────────────────────────────────────────────────────────────────────┘
```

依赖方向保持：`config → prof / dtype / std / tensor`；`nn` 依赖 `prof`、`pipeline` 契约接口；
`pipeline` 不回引 `nn`；层实现不持有后端句柄，设备 / 能力经 `Context` 读取
【现状口径 `src/pipeline/context.rs:140-158`】。

### 5.2 四轴正交（对标 device 三轴口径）

| 轴 | 取值 | 扩展时牵动谁 |
| --- | --- | --- |
| 组合轴 | 叶子层 / 容器层（Sequential、Residual、GatedMlp） | 只动 children 登记，不动参数轨 |
| 状态轴 | 无状态 / 可训练参数 / 冻结参数 / buffer（P2） | 只动 ParamSpec 与注册容器 |
| IO 轴 | 单入单出 / 多入多出 | 只动前向签名包装，不动参数树 |
| 计算轨 | 擦除 `dyn Layer` / 泛型 `LayerCore<B,E>` | 只动装配桥，互不污染 |

任一轴扩展不牵动另外三轴的解析、校验与遍历代码。

### 5.3 装配数据流（提案闭环）

```
LayerSpecArchive (TOML)
   │  from_table → validate（键白名单 / 名唯一 / 弧数 / 超参集合）
   ▼
LayerRegistry::from_archive（内置工厂常驻 + 档案条目对账）
   │  assemble(spec, weight_bag) 递归：解析子层 → 工厂 build → 参数按名挂载
   ▼
Box<dyn Layer>（参数树经 ParamStore 登记；attrs 填入层实例）
   │  forward(ctx, registry, inputs)
   ▼
OpDef { kind, attrs: 层属性下沉 } → KernelRegistry.run → 内核
```

---

## 6. 核心抽象设计（提案）

> 本章类型 / 方法名为建议草案；落地时以编译期对象安全、`Config` 校验与既有命名口径为准。
> 现状已有类型在锚点列回链。

### 6.1 `LayerKind`：层族标识

对标 `OpKind` 【`src/prof/operator.rs:15-114`】与 `Framework` 开放串
【`src/device/framework.rs:26-53`】：

- 稳定层族进封闭单元变体：`Linear / Embedding / RmsNorm / LayerNorm / Softmax / Gelu /
  GatedMlp / Sequential / Residual`；
- 实验层、第三方层、未来层走 `Custom(Box<str>)` 开放兜底；
- 单元变体名表用既有 `name_enum!` 宏生成 `as_str / from_name`，名表只写一份
  【`src/std/name.rs:17-36`】；`Custom` 保留手写映射（对标 `OpKind::Custom`）。

```rust
crate::name_enum!(LayerKind {
    Linear => "linear",
    Embedding => "embedding",
    RmsNorm => "rms_norm",
    LayerNorm => "layer_norm",
    Softmax => "softmax",
    Gelu => "gelu",
    GatedMlp => "gated_mlp",
    Sequential => "sequential",
    Residual => "residual",
});
// LayerKind::Custom(Box<str>) 开放兜底，手写 as_str / from_name。
```

### 6.2 `ParamSpec`：参数规格

对标 `TensorSpec` 【`src/config/operator.rs:13-35`】：

```rust
pub struct ParamSpec {
    pub name: String,               // 层内参数名（state dict 点分路径的末段）
    pub rank: usize,
    pub dims: Vec<usize>,           // 空表 = 该轴任意（对标 TensorSpec.dims）
    pub dtype: Option<DType>,
    pub trainable: bool,            // true → Parameter::trainable；false → frozen
}
```

校验：秩非负；`dims` 非空时各维 > 0；`dtype` 空表示继承画像精度。

### 6.3 `LayerSpec`：层蓝图档案条目

对标 `DeviceEntry` 【`src/device/registry.rs:41-72`】与 `OperatorConfig`
【`src/config/operator.rs:291-325`】：

```rust
pub struct LayerSpec {
    pub kind: LayerKind,
    pub name: String,                       // 实例名（同级唯一，进 state dict 路径）
    pub inputs: usize,                     // 输入弧数，缺省 1
    pub outputs: usize,                    // 输出弧数，缺省 1
    pub attrs: AttrMap,                    // eps / heads / bias / activation / top_k …
    pub params: Vec<ParamSpec>,
    pub children: Vec<LayerSpec>,          // 嵌套子蓝图；P1 后期可支持按名引用
    pub op_chain: Vec<OpStep>,             // 声明式算子链（可选，见 6.8）
}

pub struct OpStep {
    pub op: OpKind,
    pub inputs: Vec<String>,               // 上游张量名（层内中间量 / 参数名 / "x"）
    pub output: String,
}
```

`validate`（对标 `DeviceArchive::validate` 【`src/device/registry.rs:168-209`】）：

1. `name` 非空；同层内参数名、子层名唯一；
2. `inputs / outputs` ≥ 1；
3. `attrs` 键类型与层族约定一致（如 `rms_norm` 的 `eps` 必须可解为 f32 且 > 0）；
4. 枚举型属性（激活类型等）必须落在该层支持集合内（对标 `ensure_optimal_in_list`
   【`src/device/registry.rs:301-315`】）；
5. 递归校验子蓝图；算子链引用的上游名必须已定义。

### 6.4 `Layer`：层契约（演进后的擦除轨）

`Layer: Module + Send + Sync + 'static` 【`src/nn/contract.rs:25`】，在保持对象安全前提下扩展：

```rust
pub trait Layer: Module + Send + Sync + 'static {
    /// 层族标识（注册表 / 档案对账锚点）。
    fn kind(&self) -> LayerKind;

    /// 层属性表；无属性层返回 `None`，有属性层返回 `Some(&map)`（默认方法，对标
    /// Operator::kind 默认实现【src/pipeline/dispatch/contract.rs:25-27】）。引用借用自
    /// 层实例自身字段，不返回临时表，避免悬空借用。
    fn attrs(&self) -> Option<&AttrMap> { None }

    /// 多入多出前向；输入输出均为视图句柄。
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>>;
}
```

**兼容包装（消除 D3 断裂，存量层零改动）**：保留单入单出辅助方法 `forward_one`，由默认实现
把单元素输入 / 首元素输出在数组间转换；现有 9 层的 `forward` 改写为 `forward_one` 本体，
`trait` 默认方法承接多 IO 数组签名。容器层（Sequential / Residual / GatedMlp）直接实现数组签名。

### 6.5 `ParamStore`：模块参数存储（样板消除主路径）

参数侧归属抽到 prof 通用件 [`ParamStore`]，`ModuleTree` 与 nn 叶子层复用同一实现，
nn 不自造第二个参数容器【`src/prof/param_store.rs`】：

```rust
// prof/param_store.rs
pub struct ParamStore {
    name: String,
    params: Vec<Parameter>,
}

impl ParamStore {
    pub fn new(name: impl Into<String>) -> Self;
    /// 登记参数，返回下标；嵌入方据此取只读引用。
    pub fn add_param(&mut self, param: Parameter) -> usize;
    // name / param(i) / parameters / parameters_mut
}

impl Module for ParamStore {
    // 参数侧；children 默认空
}
```

- `ModuleTree { store: ParamStore, children }`：参数侧委托存储，children 覆写
  【`src/prof/module.rs`】。
- 叶子层持有一个 `store: ParamStore` 字段，`Module` 实现委托到 `store`；不再手写四份遍历
  （消除 D1 / D5）。
- 子层由容器字段持有，参数经 `children` 递归派生，叶子不重复登记下游参数（对标 device
  反向关系派生【`src/device/registry.rs:136-165`】）。
- state dict / 按名回填继续走 `Module::collect / load` 既有递归，不另写
  【`src/prof/module.rs:43-69`】。

**样板消除三步演进**（避免一次性上过程宏）：

| 阶段 | 手段 | 代价 / 收益 |
| --- | --- | --- |
| P0 | `ParamStore` 显式 `add_param`；组合节点再挂 `children` | 无宏依赖；遍历逻辑单点；叶子胶水从四份遍历缩到字段登记 |
| P1 | `nn_module!` 声明宏（对标既有 `name_enum!` / `scalar_impl!` 宏文化 `src/std/name.rs:17`、`src/std/scalar.rs:127`）：展开 name / params / children 委托 | 编译期展开，无 proc-macro 依赖；新增层只列字段表 |
| P2 | `derive(Module)` 过程宏（Burn 式字段自动收集，参照 §3.4） | 仅在 P1 宏暴露不足时引入；字段可见性 / 条件收集需单独论证 |

### 6.6 `LayerFactory`：层工厂契约

对标 `FrameworkAdapter` 【`src/device/framework.rs:112-121`】：

```rust
pub trait LayerFactory: Send + Sync + 'static {
    /// 工厂负责的层族（注册表键）。
    fn kind(&self) -> LayerKind;

    /// 按蓝图 + 已解析参数 + 已装配子层构造实例。
    fn build(
        &self,
        spec: &LayerSpec,
        params: &ParameterSet,
        children: Vec<Box<dyn Layer>>,
    ) -> Result<Box<dyn Layer>>;
}
```

- 参数由装配层按 `ParamSpec` 从权重包解析（对接 `WeightBag` 按名取值
  【`src/weight/mod.rs:381-406`】与 `ParameterSet::get` 【`src/prof/parameter.rs:106-108`】）；
  工厂只做形状 / 一致性对账，不重复做权重查找。
- 子层由注册表递归装配后传入；工厂不自行 `new` 子层，保证容器路径统一。

### 6.7 `LayerRegistry`：蓝图装配注册表

对标 `FrameworkRegistry` 【`src/device/framework.rs:268-362`】与 `Dispatcher`
双轨登记口径【`src/pipeline/dispatch/registry.rs:86-109`】：

```rust
pub struct LayerRegistry {
    factories: HashMap<LayerKind, Arc<dyn LayerFactory>>,
}

impl LayerRegistry {
    pub fn new() -> Self;
    /// 内置层工厂常驻；遍历档案条目对账族是否有工厂、子层蓝图可解析。
    pub fn from_archive(archive: &LayerSpecArchive) -> Result<Self>;
    pub fn register(&mut self, factory: Arc<dyn LayerFactory>);
    pub fn resolve(&self, kind: &LayerKind) -> Option<&Arc<dyn LayerFactory>>;
    /// 递归装配：解析子层 → 取工厂 → build；按蓝图名挂前缀。
    pub fn assemble(&self, spec: &LayerSpec, weights: &WeightBag) -> Result<Box<dyn Layer>>;
}
```

- **解析兜底口径**：族未注册时回带明确错误（层名 / 蓝图路径），不静默构造空层；对标算子
  选核「no kernel registered」错误归因【`src/pipeline/dispatch/registry.rs:155-159`】。
- **enabled 正交**：档案层 `enabled = false` 在装配期跳过并回带原因（对标算子禁用拒绝
  【`src/pipeline/dispatch/registry.rs:238-244`】），与归属登记分两层。
- **档案合并**：`LayerSpecArchive::merge(base, overlay)` 按层名键整条覆盖、新条目并入
  （对标 `DeviceArchive::merge` 【`src/device/registry.rs:212-217`】）。

### 6.8 声明式算子链 `op_chain`（D9 消解，P1 后期）

- 纯函数层（Softmax / Gelu / 归一化）可由工厂按族固定编排，不必逐条写链；
- 组合层（GatedMlp 等）把前向序列落成 `OpStep` 表：每步声明算子族、上游张量名、输出名；
  图编译 / 形状校验 / 基准画像从该表静态推导，不再从手写前向反推。
- 算子链只描述层内数据流，不绑定内核策略；策略仍归 `KernelPolicy` 【`src/config/operator.rs:233-242`】。

### 6.9 泛型单态轨 `LayerCore<B, E>`

对标 `KernelOp<B, E>` 【`src/prof/operator.rs:227-233`】与 `Forward<B, E>`
【`src/prof/module.rs:81-84`】：

```rust
pub trait LayerCore<B: Backend, E: Scalar>: Send + Sync + 'static {
    fn forward_core(
        &self,
        backend: &B,
        inputs: &[B::Tensor<E>],
    ) -> Result<Vec<B::Tensor<E>>>;
}
```

- 泛型核心不进 `dyn Layer` vtable；装配桥在边界把 `B::Tensor<E>` ↔ `TensorView` 转换
  （沿用 `KernelOp` ↔ `Operator` 既有桥接范式【`src/pipeline/dispatch/contract.rs:73-81`】）。
- 擦除轨与泛型轨的关系：`Layer` 是装配 / 组合 / 状态树视图；`LayerCore` 是后端单态计算视图；
  同一层可同时提供两者，经适配器互相包装。

---

## 7. 层档案配置 schema（TOML v1 草案）

### 7.1 设计原则（沿用算子 / 设备档案口径）

- 新增字段全部缺省兜底；`schema_version = 1` 旧档案继续可解析；版本核对走既有
  `validate_meta`【`src/config/meta.rs:16-33`】。
- 未知键装配期拒绝；键白名单集中一处（对标 `DEVICE_KEYS` 【`src/device/registry.rs:239-254`】）。
- 配置只声明「层是什么、有哪些参数 / 子层、超参取值」，不绑内核、不绑后端设备。
- 档案与算子档案同名对账：层 `op_chain` 引用的算子族必须能在算子档案 / 注册表解析。

### 7.2 草案样例

```toml
[meta]
schema_version = 1

[[layer]]
kind = "linear"
name = "mlp.down"
inputs = 1
outputs = 1
enabled = true

[layer.attrs]
bias = true

[[layer.params]]
name = "weight"
rank = 2
dims = [4096, 11008]
dtype = "f32"
trainable = true

[[layer.params]]
name = "bias"
rank = 1
dims = [11008]
trainable = true

# 子层引用（容器层填写；叶子层省略本块）
# [[layer.children]]
# kind = "gelu"
# name = "act"

# 声明式算子链（可选；纯函数层可省略，由工厂按族固定编排）
[[layer.op_chain]]
op = "matmul"
inputs = ["x", "weight"]
output = "y"

[[layer]]
kind = "rms_norm"
name = "norm"

[layer.attrs]
eps = 1e-5
```

### 7.3 决策归属：纯配置 vs 必须写代码

| 场景 | 纯档案可解 | 必须写代码 |
| --- | --- | --- |
| 已有层族换超参 / 换形状 / 换子层拓扑 | ✅ 改 `LayerSpec` 条目 | — |
| 已有族接入新权重包 | ✅ 按名解析挂载 | — |
| 新增一个已有族的实例（复用工厂） | ✅ 追加 `[[layer]]` | — |
| 新增一种网络层（新算子组合 / 新参数形态） | ❌ | 新 `LayerFactory` + 新 `LayerConfig` + 档案条目 |
| 新层依赖的内核尚未注册 | ❌ 档案只声明 | 内核实现并登记进 `Dispatcher`（归 dispatch 层） |
| 后端 / 设备适配 | ❌ 层档案不管 | 归 `device` 适配层【`src/device/framework.rs:112-121`】 |

### 7.4 校验不变量（装配期拒绝）

1. 层名 / 参数名 / 子层名非空，同级唯一；
2. 参数秩与维度一致；`dtype` 可解析；
3. 枚举属性落在支持集合内；`eps > 0`；heads 整除隐藏维等族特定约束；
4. 子蓝图递归通过校验；`op_chain` 上游名已定义；
5. 档案层族在注册表有工厂；`enabled` 状态明确；
6. 未知键、未来 schema 版本直接报错，不静默忽略。

---

## 8. 泛型与零成本抽象

### 8.1 静态 / 动态分派分工（现状依据）

- **动态擦除边界**：`dyn Layer` / `dyn KernelRegistry` 只见 `TensorView` 擦除签名
  【`src/nn/contract.rs:25-58`】【`src/pipeline/dispatch/contract.rs:88-129`】。
- **静态单态核心**：`KernelOp<B, E>`、`Forward<B, E>` 在装配边界恢复后端 / 精度类型
  【`src/prof/operator.rs:227-233`】【`src/prof/module.rs:81-84`】。
- 【提案】`LayerCore<B, E>` 遵循同一分工：跨层组合边界只传 `TensorView`，不传后端张量类型；
  单态核心留在实现侧可内联。

### 8.2 泛型约束粒度

- 层工厂 / 擦除轨上界：`'static + Send + Sync`（与 `Backend` 上界一致
  【`src/tensor.rs:175`】；`Scalar` 要求 `Copy + Default + Send + Sync + 'static`
  【`src/std/scalar.rs:24`】）。
- 精度 / 能力约束由蓝图规格与资格谓词施加，不进层 trait 上界（对标设备能力标志独立于适配
  trait【`src/device/framework.rs:64-102`】）。
- 注册表键 `LayerKind` 要求 `Eq + Hash + Clone`（沿用 `CandidateTable` 键约束范式
  【`src/pipeline/dispatch/registry.rs:36`】）。

### 8.3 对象安全保障

- `Layer` / `LayerFactory` 不引入泛型方法、不返回泛型关联类型到 vtable；保持可装箱
  `Box<dyn Layer>`（已有编译期对象安全断言【`src/nn/layers.rs:871-876`】，并
  扩展到工厂）。
- 泛型后端张量只出现在 `LayerCore` 单态轨；擦除适配器在边界做类型转换，类型不泄漏到 vtable
  （对标 `Operator` ↔ `KernelOp` 分工【`src/pipeline/dispatch/contract.rs:18-21`】）。

### 8.4 生命周期与所有权

- 层参数所有权归层实例；`Parameter` 内部持 `TensorView`（`Arc<Storage>` 共享）
  【`src/prof/parameter.rs:10-15`】；层间不复制权重字节。
- 子层装箱 `Box<dyn Layer>` 由容器持有；`Sequential` 现有 `Vec<Box<dyn Layer>>` 口径保留
  【`src/nn/layers.rs:466-469`】。
- 【提案】泛型轨落地时，后端缓冲所有权归后端 / `Context` 池，层只持有视图引用，不在层内
  自建裸指针；裸指针封装规则沿用仓内 mmap 块既有 `Send/Sync` 手工论证口径。

---

## 9. 性能设计

| 机制 | 现状依据 | 后续要点 |
| --- | --- | --- |
| 视图零拷贝 | `TensorView` 共享 `Arc<Storage>`，视图不复制字节【`src/tensor.rs:18,93`】 | 层间传递视图句柄；装配 / 前向不序列化权重 |
| 参数树遍历 | `state_dict` 一次递归收集【`src/prof/module.rs:31-52`】 | 容器登记单一注册源，避免双重遍历；遍历结果可缓存为扁平索引 |
| 选核执行 | `run_one` 单算子路径复用【`src/pipeline/pipeline.rs:52-61`】 | 层前向仍逐算子走注册表，不在层内旁路自研内核 |
| 资源池化 | `MemoryPool` 尺寸类空闲槽复用【`src/pipeline/context.rs:52-79`】 | 层不自行分配中间缓冲；中间量经 `Context` 结果表 / 池流转 |
| 装配解析 | 注册表按设备选适配【`src/device/framework.rs:331`】 | 【提案】`LayerRegistry` 族→工厂用 `HashMap` 索引，装配查询 O(1) |
| 单态内联 | release `opt-level=3` + thin LTO【`Cargo.toml:19-21`】 | 泛型核心保持单态可内联；擦除边界不污染热点 |
| 权重查找 | `ParameterSet::get` 线性 `find`【`src/prof/parameter.rs:106-108`】 | 【提案】装配期按名建索引；前向热路径不重复按名扫描 |

> 【事实】骨架期无真实设备后端与性能基准；上表为预留机制，真实提速比须待后端落地后以基准
> 复核，当前不得据骨架路径下性能结论。

---

## 10. 质量设计

1. **统一错误通道**：跨层返回 `Result<T, FrameError>`，边界禁止 `unwrap` 穿透；装配 / 解析
   失败回带层名、参数名、原因（沿用仓内错误口径）。
2. **装配期强校验**：蓝图不变量、键白名单、版本核对、枚举集合对账全部在 `validate` 阶段拒绝
   （对标设备档案校验【`src/device/registry.rs:168-209`】）。
3. **oracle 对拍**：主机参考内核作为策略链末位回退，同输入可复算；新层落地后补参考内核并纳入
   对拍（对标算子对拍口径【`src/pipeline/reference/bridge.rs:73-99`】）。
4. **属性类型安全**：`AttrMap` 访问器类型不符返回 `None`【`src/prof/operator.rs:146-183`】；
   层属性下沉 `OpDef.attrs` 时按族约定取类型，取不到回带配置错误而非静默用默认值。
5. **测试分层**：主仓 `rstest!` 登记单测（既有层用例【`src/nn/layers.rs:817-1053`】）；新层应补：
   档案解析用例、蓝图装配用例、参数树递归用例、前向对拍用例。测试框架只准用自研 `rstest!`，
   不引入裸 `#[test]`。
6. **导出对账**：prelude 导出清单与实现层族一一对账，消除 D7 漂移；注册表族名作为唯一事实源。
7. **版本锚点**：层档案 `schema_version` 核对，拒绝未来 / 过期档案【`src/config/meta.rs:16-33`】。

---

## 11. 防腐设计（长期不腐化的约束）

### 11.1 开闭落地规则

- 新增网络层：实现 `LayerFactory` + 该层 `LayerConfig` + 档案条目，**不修改** `Layer` 契约、
  `LayerRegistry` 解析器、既有层实现。
- 新增稳定层族：在 `LayerKind` 封闭枚举追加变体（同步 `name_enum!` 名表）；实验层先走
  `Custom` 开放名，稳定后再收编进枚举。
- 新增算子依赖：层只声明 `OpStep` / 调 `KernelRegistry`；内核登记归 dispatch 层，层内不写内核。

### 11.2 禁止腐化的反模式

| 反模式 | 禁止理由 | 正确做法 |
| --- | --- | --- |
| 在层注册表 / 契约里写具体层 `match` | 每加一层改核心，违反 OCP | 族→工厂 `HashMap` 派发；新层经 `register` 进入 |
| 叶子层手写参数 / 子模块遍历 | 遍历逻辑分散，可变侧易漏 | `ParamStore` 登记单一注册源（P0）→ 宏委托（P1） |
| 层内重复存下游参数 / 重复画像 | 双写漂移 | 子层参数经 `children` 递归派生 |
| 把层名加进封闭枚举承载实验层 | 开放事实轴封闭化，扩展必改代码 | 实验层走 `Custom(String)`；稳定后再收编 |
| 层持有设备句柄 / 自建内存分配 | 层级越界 | 设备 / 能力经 `Context` 读取；缓冲归后端 / 池 |
| 泛型后端张量漏进 `dyn Layer` vtable | 对象安全破裂、类型泄漏 | 装配桥降为 `TensorView`；单态留 `LayerCore` |
| 超参硬编码在层前向里（如 `let _ = self.eps`） | 属性通道断裂，配置到不了内核 | 超参进 `AttrMap`，前向填入 `OpDef.attrs` |
| 档案绑定具体内核 / 后端实现 | 配置与实现耦合，换后端要改档案 | 档案只声明规格；内核归 dispatch 注册表 |
| 子层拓扑手写死在工厂外 | 容器路径分叉，state dict 路径易错 | 子层由注册表按蓝图递归装配 |

### 11.3 轴正交的长期收益

组合、状态、IO、计算轨四轴独立演进：新拓扑只动组合轴，新持久化张量只动状态轴，多 IO 层
只动 IO 轴，后端单态化只动计算轨；任一轴扩展不牵动另外三轴的解析、校验与遍历。

---

## 12. 接入场景与最小代码面

### 12.1 场景 A：已有层族换超参 / 形状 / 拓扑

**动作：仅追加 / 修改档案条目。** 不改 Rust；条目过 `validate` 后由 `LayerRegistry::assemble`
装配。前提：该层工厂已注册、对应内核已登记。

### 12.2 场景 B：复用已有族组装新模型

**动作：模型蓝图档案 + 权重包按名挂载。** 子层拓扑在 `[[layer.children]]` 声明；权重经
`WeightBag` 按点分路径解析；无新代码（参数规格 / 前缀对齐既有 state dict 口径
【`src/prof/module.rs:43-52`】）。

### 12.3 场景 C：新增一种网络层（如 Attention / MoE / RoPE）

**最小代码清单**，代码集中在新增文件，核心抽象零修改：

| # | 代码面 | 落点 | 说明 |
| --- | --- | --- | --- |
| 1 | `LayerConfig` 超参结构 | `nn/layers/<kind>.rs` | 实现 `config::Config::validate`；缺省兜底 |
| 2 | 层结构体 + `LayerCore`/`Layer` 实现 | 同上 | 字段登记进 `ParamStore`；前向走 `KernelRegistry` |
| 3 | `LayerFactory` 实现 | 同上 | `kind()` + `build()` 对账规格 / 挂载参数与子层 |
| 4 | 工厂注册 | 装配入口 | `registry.register(Arc::new(<Kind>Factory))` |
| 5 | 层档案条目 | 层蓝图 TOML | 族名 / 超参 / 参数规格 / 子层引用 / 算子链 |
| 6 | 依赖内核 | dispatch 层 | 缺失族（Attention / Gate / RouteTopK / RoPE 等）先补内核登记 |
| 7 | 测试 | 主仓单测 + testkit 对拍 | 解析、装配、参数树递归、前向对拍 |

### 12.4 代码量对照（现状 → 目标态）

- **现状**：单个叶子层 ≈ 结构体字段 + 构造 + `Layer::forward` + 手写 `Module` 四份遍历
  （以 `Linear` 计：结构体 / 构造 / 访问器 `:31-57`，`Layer` `:60-85`，`Module` `:87-107`）。
- **目标态**：叶子层 = 超参字段 + 前向本体 + 工厂 `build`；遍历委托 `ParamStore` / 宏展开；
  单份注册源同时服务 state dict、前向访问与装配校验。
- **通用机制只写一次**：档案解析、校验、注册表、装配桥、参数树递归、属性下沉、对拍 oracle；
  单层差异 = 该层配置 + 工厂 + 前向本体 + 对应内核。

---

## 13. 演进路线与风险

### 13.1 分级路线

**P0（改动小、收益大，契约对齐，不动档案）**

- P0-1 ✅ 已落地：`ParamStore` 作为参数唯一所有者（`add_param` 返回下标，层内只存下标）；
  叶子遍历委托 core；容器子层仍由字段持有（D1、D5）。
- P0-2 🟡 部分落地：`Layer` 增加 `kind()` / `attrs()`，归一化 `eps` 等超参已进 `AttrMap`；
  但层 `attrs` 回填到 `OpDef.attrs` / 内核的链路未通（`run` 签名不带 attrs，属 dispatch 层改动，D2、D10 残余）。
- P0-3 ✅ 已落地：前向改 `&[TensorView] -> Vec<TensorView>` 数组签名，默认包装
  `forward_one`；存量 9 层平移到 `forward_one`（D3）。
- P0-4 ✅ 已落地：prelude 导出与层族对账补齐；对象安全断言覆盖 `Layer` 与 `LayerFactory`（D7）。

**P1（模块级闭环，配置驱动装配）**

- P1-1 🟡 部分落地：`LayerKind` + `LayerSpec / ParamSpec / OpStep` + `validate` 不变量已在内存侧
  实现；TOML 档案解析、键白名单、overlay 合并未实现。
- P1-2 🟡 部分落地：`LayerFactory` + `LayerRegistry`（内置九族工厂常驻）已实现；
  `from_archive / assemble` 递归装配与 `WeightBag` 按名取权重未实现（D4 残余）。
- P1-3 每层 `LayerConfig` 超参结构（`Config::validate`）；按名权重解析器（candle
  `VarBuilder` 式前缀路径）。
- P1-4 声明式 `op_chain`；图编译 / 形状校验从蓝图推导（D9）。
- P1-5 `nn_module!` 宏展开遍历委托，进一步收叶子胶水。

**P2（架构级演进）**

- P2-1 `LayerCore<B, E>` 泛型轨落地，擦除适配器对接 `Forward / KernelOp` 单态闭环（D6）。
- P2-2 评估 `derive(Module)` 过程宏；条件收集（冻结参数 / buffer）论证后引入。
- P2-3 buffer / 持久化状态注册（归一化 running 统计、掩码等）；状态轴完备（D8）。
- P2-4 模型级蓝图档案：embedding → blocks → norm → head 标准装配；架构字符串注册表
  （对标 HF `architectures` 映射）。
- P2-5 Attention / MoE / RoPE 等多 IO 层在新契约落地，补齐对应参考内核与对拍。

### 13.2 风险与回退

| 风险 | 缓解 |
| --- | --- |
| 多 IO 签名一次定不稳，后续层返工 | P0 先用数组签名 + 默认包装走通；单入单出路径保留，新层按需用多 IO |
| 工厂装配与现有手写构造并存期双轨漂移 | P0 保持手写构造可用；P1 装配闭环后再把存量层迁入工厂，逐层迁移不中断编译 |
| 泛型轨边界约束定不稳 | P2 先以 CPU 后端把 `LayerCore ↔ Layer` 转换走通，再扩设备栈 |
| 档案规格膨胀与实现耦合 | 档案只存事实；内核策略 / 设备归属分别归 dispatch、device 层，层档案不越界 |
| 宏 / 过程宏能力估计不足 | P0 容器方案无宏依赖即可落地；宏为增量优化，不阻塞装配闭环 |
| 权重名路径与现有 state dict 口径不一致 | 沿用 `join_path` 点分路径【`src/prof/mod.rs:8`】；前缀规则与 `Module::collect` 对齐 |

---

## 附录 A：现状锚点索引

| 主题 | 锚点 |
| --- | --- |
| 层契约 / 泛型轨预留 / 工厂 / 注册表 | `src/nn/contract.rs:25-108` |
| 层族标识 `LayerKind`（内置九族 + `Custom`） | `src/nn/kind.rs:8-55` |
| 蓝图规格 `ParamSpec / OpStep / LayerSpec` + `validate` | `src/nn/spec.rs:12-117` |
| 九族内置层 + 单元工厂 + `builtin_registry` | `src/nn/layers.rs:26-1053` |
| 层前向便捷路径 | `src/pipeline/pipeline.rs:52-61` |
| 参数树基类 / 递归收集 / 泛型前向 | `src/prof/module.rs:13-86` |
| 参数存储 `ParamStore`（参数唯一所有者，下标式存取） | `src/prof/param_store.rs:14-71` |
| 容器化登记范式 `ModuleTree`（组合 `ParamStore` + 子模块） | `src/prof/module.rs:88-133` |
| 参数 / 参数集合 | `src/prof/parameter.rs:10-120` |
| 算子族 / 属性表 / 算子签名 / 泛型内核 | `src/prof/operator.rs:15-233` |
| 擦除算子 / 内核 / 注册表契约 | `src/pipeline/dispatch/contract.rs:22-129` |
| 注册表双轨 / 选核 / 错误归因 | `src/pipeline/dispatch/registry.rs:36-160,197-336` |
| 设备档案条目 / 校验 / 合并 / 键白名单 | `src/device/registry.rs:41-254,296-315` |
| 适配契约 / 注册表 / 编译门控 | `src/device/framework.rs:112-121,224-242,268-362` |
| 执行上下文 / 能力查询 / 内存池 | `src/pipeline/context.rs:13-158` |
| 配置 trait / 算子档案配置 | `src/config/mod.rs:41-43`；`src/config/operator.rs:13-325` |
| 档案属性解析 / 版本校验 | `src/config/loader.rs:144,198-208`；`src/config/meta.rs:16-33` |
| 名表宏 / 标量宏文化 | `src/std/name.rs:17-36`；`src/std/scalar.rs:127` |
| 权重包按名存取 | `src/weight/mod.rs:381-406` |
| 后端 / 标量约束 | `src/tensor.rs:175`；`src/std/scalar.rs:24` |
| prelude 导出清单（现状漂移点） | `src/lib.rs:73` |

## 附录 B：接口落地状态

| 模块 | 端口 / 类型 | 状态 |
| --- | --- | --- |
| `nn` | `Layer` 契约（`kind/attrs`、多 IO 数组签名 + `forward_one` 包装）、9 层、`Sequential/Residual` 容器 | 已落地（本轮）；参数经 `ParamStore` 单点登记、下标式存取；容器子层仍由字段拥有 |
| `prof` | `Module`、`ParamStore`、`ModuleTree`、`Parameter`、`ParameterSet`、`Forward<B,E>` | 已落地；参数侧由 `ParamStore` 单点实现，`ModuleTree` 与 nn 叶子复用；nn 尚未对接泛型前向 |
| `prof` | `OpKind`、`AttrMap`、`OpDef`、`KernelOp<B,E>` | 已落地；层 `attrs` 尚未回填到 `OpDef.attrs`/内核（`run` 路径未穿 attrs，属 dispatch 层后续） |
| `device` | 档案 / 适配注册表 / 能力画像 | 已落地端口 + CPU 参考；真实 FFI 句柄属 P2 |
| `nn` | `LayerKind`、`ParamSpec`、`LayerSpec`、`OpStep` + `validate` 不变量 | 已落地（本轮）；TOML 档案解析、键白名单、overlay 合并未实现 |
| `nn` | `LayerFactory`、`LayerRegistry`、`builtin_registry` | 已落地（本轮）；`WeightBag` 按名权重解析装配、递归 `assemble` 未实现 |
| `nn` | `LayerCore<B,E>` 泛型轨 | 预留 trait（无内置实现），单态闭环属 P2 |
| `nn` | 层蓝图 TOML 档案、模型级架构注册表 | 未实现 |

## 附录 C：源码未明确体现清单

- 真实后端单态前向与设备内核；层到后端张量的转换桥。
- 权重按名自动匹配 / 前缀解析装配；模型级蓝图档案与架构字符串注册表。
- 层级 buffer / 持久化状态注册；无状态标记的蓝图层声明。
- 声明式算子链到图 lowering / 形状校验 / 融合的静态推导。
- Attention / MoE / RoPE / 路由 / 通信族的参考层实现（算子族已枚举，层与内核均未落
  【`src/prof/operator.rs:33-46`】）。
- 层级 autotune 代价模型与多后端层选型。
