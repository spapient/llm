# prof — 算子 / 模块 / 参数核心契约层

模型与算子的中性契约：算子族与签名、单态内核 trait、参数持有、模块树与扁平
state dict。本层只定义「是谁、有什么、怎么遍历 / 回填」，不落地任何后端内核
发射与设备张量运算；编译期单态核心与擦除态 dyn vtable 之间的装配桥见
[`crate::contract`](../contract.rs)。

## 文件职责（扁平布局，按职责命名）

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `operator.rs` | 算子族、派发标签、属性表、算子签名；局部反向契约与编译期单态内核契约 | `OpKind`、`OpLabel`、`AttrValue`、`AttrMap`、`OpDef`、`Adjoint`、`KernelOp` |
| `module.rs` | 模块树契约：参数 / 子模块注册、递归 state dict、按名回填；泛型前向契约 | `Module`、`Forward`、`ModuleTree` |
| `param_store.rs` | 模块参数存储：模块身份 + 直接持有参数，`Module` 参数侧委托 | `ParamStore` |
| `parameter.rs` | 参数（张量 + 梯度标记 + 梯度槽）、优化步遍历条目、参数集合视图 | `Parameter`、`GradEntry`、`ParameterSet` |
| `mod.rs` | 共享点分路径拼接 `join_path`（state dict 递归路径同一规则） | `join_path` |

## 不变量（构造入口收敛，错误走 `Result` / `FrameError`）

- 路径拼接经 `join_path(prefix, name)`：空前缀不加点，非空前缀以 `.` 连接；
  state dict 递归路径统一走此规则。
- [`ParamStore`](./param_store.rs) 是参数的唯一所有者；嵌入方其余字段只存
  `add_param` 返回的登记下标，不复制 [`Parameter`](./parameter.rs) 实例，
  保证梯度槽与张量写回落到同一份参数上。
- `ParameterSet::grad_entries` 只放行「可训练且已挂梯度」的参数；冻结参数与
  无梯度参数统一在此跳过，优化器 / 反向累加不再重复同一道资格判断。
- `Module::load` 按名匹配 state dict：缺键跳过；形状不符返回
  `FrameError::shape_mismatch` 并中止当前回填；形状一致时回填权重并清掉旧梯度。
- [`KernelOp`](./operator.rs) 为编译期单态核心，不进 dyn vtable；注册到擦除态
  [`crate::contract::Operator`](../contract.rs) 前由装配桥把 `B::Tensor<E>` 转成
  [`TensorView`](../tensor.rs)，在单态边界恢复类型。
- [`OpKind`](./operator.rs) 经 `open_enum!` 开放：`from_name` 未命中内置族即回退
  `Custom`，不在契约层拒绝拼写漂移；白名单拼写校验在装配层按档案拦截。

## 抽象边界

- `Module`、`ParamStore`、`KernelOp`、`Adjoint` 均 `Send + Sync`；新后端实现
  `KernelOp<B, E>` 接入单态链路，新模块实现 `Module` / `Forward` 挂进模块树，
  主干遍历与回填逻辑不动。
- `OpKind` 为开放枚举（`Custom(String)`），新增内置族只补一份名表；`OpLabel`
  三种公共构造器覆盖「仅族 / 族:名 / 仅名」标签口径，统一 Display 不再混用
  变体 Debug 名与裸字符串。
- 参数容器角色分立：`ParamStore` 是模块所有者（按下标取只读引用），
  `ParameterSet` 是优化器 / 注册表的按名视图；两者不抽共享内层访问器，避免
  为复用付出抽象税。

## 冻结边界（P2，本层不落地）

真实后端内核发射与设备张量写回、梯度累积接入 AccumulateGrad 节点、参数名
唯一性拒绝、`OpDef` 名称 / 形状实质校验、`ParameterSet` 哈希索引、优化器
状态挂接，均属后端内核、autodiff 与装配层；本层只产出可遍历、可回填、
可审计的中性契约。
