# 整体深度审计：架构 / 质量 / 性能 / 代码精简（2026-12-03）

> 范围：仓根主 crate `llm`（`src/`）+ 工作区成员 `xtask / testkit / agent`。
> 方法：先测绘规模与依赖边，再联网对标 Burn（Rust 训练/推理框架）、vLLM（分页注意力 + 连续批处理）
> 与 Rust 生产工程最佳实践；所有结论附文件：行号锚点；改动只做搬迁 / 去重 / 解耦，不改可观察行为。
> 冻结边界：真实设备 FFI、设备内核发射、低精度落库、图 lowering 仍属 P2，本轮不伪造接通。

## 0. 闸门基线（改动前后实测）

| 门禁 | 本轮结果 |
| --- | --- |
| `cargo test --workspace` | lib 538 passed / 6 ignored，cli 23，testkit 128，xtask 36，agent 18，**0 failed** |
| `cargo clippy --workspace --all-targets` | 0 warning / 0 error |
| `cargo fmt --check` | 干净 |
| `cargo check --features opencl` | 编译通过（vendor 装配臂在门控内被类型检查） |
| `cargo check --all-features` | 编译通过，0 error |

规模基线（自研脚本：去空行与纯 `//` 注释行）：

| 子树 | 文件 | LOC | NCLOC |
| --- | --- | --- | --- |
| `src/`（主 crate） | 92 | 32 971 | 26 721 |
| `testkit/src/` | 19 | 6 823 | 5 354 |
| `xtask/src/` | 5 | 1 290 | 1 061 |
| `agent/src/` | 4 | 1 321 | 1 098 |
| 合计 | 120 | 42 406 | 34 234 |

依赖面：运行时仅 `toml 1.2`、`sha2 0.11`；`cudarc / libloading` 与 Apple `objc2 / block2` 栈均为
optional，按 feature 门控；无 `serde_json`，复用自研 `std::json` 子集。

## 1. 全局依赖图谱（单向分层核对）

`src/lib.rs:3-28` 声明的自底向上分层：
`engine/pipeline → nn/train/graph/tile → api/registry/strategy/profile/reference → weight/format
→ context/meta/device → tensor/storage/shape/dtype/std`。

实测核对：

- **std 叶子保持干净**：`src/std/` 生产代码仅回引 `std::error / std::toml / std::crc / std::wire`；
  唯一对 `dtype` 的回引在 `src/std/scalar.rs:187`，位于 `#[cfg(test)] mod tests`，生产路径不认识
  `DType`，与 `error.rs:3-4` 的分层口径一致。
- **装配期跨层回引集中在 cfg 臂内**：`src/device/driver.rs` 各后端 `mod` 在 feature 门控臂内
  `use crate::reference::host`、`crate::registry::Dispatcher`（如 `driver.rs:838`、`:1426-1427`、
  `:1788-1789`）。这是装配桥，不是生产热路径依赖；但分层文档未显式承认这条装配回边，属可澄清项（P1-A2）。
- **错误基座不回引域模块**：`FrameError`（`src/std/error.rs:9-44`）只持字符串 / 整数 / 维度向量，
  `ShapeMismatch` 持 `Vec<usize>`，无 `Shape / DType` 回引；`Chained` 变体保留根因链，
  `Error::source()` 可回溯（`error.rs:114-120`）。

## 2. 业界对标

### 2.1 Burn：后端装饰器叠层 + 运行时分派

Burn 用可组合装饰器叠后端（`Autodiff<Fusion<Wgpu>>`），`Router<(Wgpu, NdArray)>` 做多后端路由；
用户侧 `Tensor` 运行时分派，不暴露后端泛型；链路为 `Tensor → Bridge → Dispatch → Backend`
（Burn backend-extension 文档、burn-cubecl crate 说明）。

本仓对应实现：

| Burn 概念 | 本仓锚点 | 成熟度 |
| --- | --- | --- |
| Backend trait 抽象 | `api::Kernel / Operator`、`device::framework::FrameworkAdapter`、`DeviceProbe` | 骨架 trait 面齐备，设备内核未接通 |
| 装饰器叠层（Autodiff） | `train::autodiff` 反向记录 + `reference` 兜底轨 | 反向记录在主 crate 内闭环 |
| 多后端路由 | `registry::Dispatcher` 选核（精确键 → 策略 → 参考兜底双轨） | 配置驱动，档案校验在装配期 |
| Bridge 擦除接缝 | `reference::bridge::HostKernel<H>` 单态化 → `dyn Kernel` vtable | 接缝在位，真机工厂属 P2 |

差距：无计算图融合（Fusion 后端）；选核目前按档案键 + 策略，未做运行时能力画像动态择优。

### 2.2 vLLM：分页 KV + 连续批处理

vLLM 把 KV 切成固定块（默认 16 token），逻辑块表映射到非连续物理块；按需分配；前缀共享经引用计数
CoW；内存浪费从连续预分配的 60–80% 降到约 4%；调度器 FCFS / 优先级，waiting / running 双队列；
内存不足时 all-or-nothing 逐出，可换出 CPU 再换回（PagedAttention SOSP'23、vLLM anatomy、Runpod 指南）。

本仓对应实现：

| vLLM 概念 | 本仓锚点 | 差距 / 边界 |
| --- | --- | --- |
| 固定物理块池 + 空闲队列 | `engine::paged_kv::PagedKvManager.free: VecDeque`（`paged_kv.rs:49,57-68`） | 块池在位 |
| 逻辑块表 → 物理块 | `ReqEntry.table: Vec<usize>`（`paged_kv.rs:40-43`） | 在位 |
| 引用计数共享 | `refcount: HashMap<usize, usize>`（`paged_kv.rs:51,86`） | fork 为纯共享引用；**写时复制属 P2**（`paged_kv.rs:6`） |
| 连续批处理 prefill/decode | `engine::scheduler::Batch { prefill, decode }`（`scheduler.rs:41-45,82-141`） | 双组拆分在位 |
| 策略排序 | FCFS / Priority / CacheAwareLongestPrefix（`scheduler.rs:13-21,99-112`） | 在位 |
| 批大小 + token 预算 | `max_batch / token_budget` 双重约束（`scheduler.rs:127-128`） | 在位 |
| 块预留 / 逐出 / 换出 | — | **未实现**：准入仅判 `kv.available() > 0`（`scheduler.rs:129`），未按 prompt 预留块；无抢占 / swap |

### 2.3 Rust 生产工程口径

生产代码只在测试 / `main` / 可证明不变量处用 `unwrap/expect`，可恢复错误走 `Result` + `?`；
库侧用类型化错误变体，避免 `String` 全包；热点路径减少 `.clone()`、按引用传参、复用缓冲；
避免到处 `String` 键，优先 `&str / Cow`（Rust idioms / anti-pattern 指南）。

本仓实测：

- 生产路径 panic 点已极度收敛：剥离 `mod tests` 后，`.unwrap()/.expect()/panic!/unreachable!`
  共 23 处，其中 7 处为 `tensor.rs` 测试模块误判；真正生产点约 16 处，且多为固定长度字节切片
  `try_into().unwrap()`（长度已由构造保证）、随仓档案装载的构建期不变量、以及单点空值守卫。
- `.clone()` 生产侧 167 处，集中在 `device/registry.rs`(18)、`profile.rs`(18)、`train/optimizer.rs`(16)、
  `registry.rs`(12)，多为档案 / 状态快照 / 配置装配，非内核热循环。

## 3. 四维评分卡

评分口径：骨架成熟度，不是生产就绪度；每维给证据锚点与扣分项。

### 3.1 架构（Architecture）— 82 / 100

**强项**

- 单向分层经实测保持；std 叶子无生产上向回引（§1）。
- Trait 抽象 + 泛型单态化到位：`FromSource<'a, S>` 静态分派（`std/toml.rs:21-33`），
  `HostKernel<H>` 单态化后擦除到 `dyn Kernel`（`reference.rs:1552-1556`）。
- TOML 档案为单一事实源：设备 / 栈 / 驱动 / 固件 / 格式 / 算子 / 门禁全部由 `.cargo/**/*.toml` 驱动，
  代码不硬编码清单（`Cargo.toml:72-89` metadata 锚点）。
- feature 门控 L1（编译门控）+ L2（绑定档案接线）分层，后端 optional 依赖默认零后端编译。

**扣分项**

- **大文件聚合**：`device/driver.rs` 3 479 行，单文件内聚 8 个后端 cfg 子模块
  （`libload / native / metal / cuda / musa / opencl / rocm / vulkan / sycl`，锚点 `driver.rs:349,464,1396,1765,1937,2128,2617,2724,3095`）；
  `reference.rs` 2 487、`profile.rs` 1 941、`device/registry.rs` 1 822 同为超重文件。
- **装配回边未在分层文档显式化**：device 装配臂回引 reference / registry（§1），文档把分层画成纯单向。
- **引擎抢占 / 换出缺失**：见 §2.2，准入不预留块，内存压力下无 all-or-nothing 逐出路径。

### 3.2 质量（Quality）— 80 / 100

**强项**

- 测试闸门全绿：538 lib + 23 cli + 128 testkit + 36 xtask + 18 agent，0 failed；clippy 0 warning；fmt 干净。
- 类型化错误链：`FrameError` 12 变体 + `Chained` 根因回溯；未知键解析期拒绝（`std/toml.rs:153-160`）；
  档案装配后过 `validate()` 不变量对账（`device/registry.rs:1174-1204`）。
- 既有质量门禁：gradcheck 梯度检验、模型金标准前向对拍、采样分布统计性质、序列化 / 检查点字节往返、
  快照黄金样本、属性组合 + witness 回放、Welch t 显著性、逐 feature 编译矩阵、解析 fuzz 靶、数值退化值矩阵。

**扣分项**

- 占位 / `NotImplemented` 标记约 45 处，集中在 `device/framework.rs`(14)、`format/container.rs`(5)、
  `device/driver.rs`(4)；随 P2 落地需逐条核销。
- 设备 / 工具链边界残留：P2-16 跨后端矩阵 harness 已闭环，CPU 基线 + Metal + Win CUDA/OpenCL/SYCL/Vulkan 五栈三形状实测匹配；仅 region41 V100、sha1 S4000 容器离线待恢复后回填，ROCm 占位。P2-9 真实 libfuzzer 进程 + 反馈 corpus 本机已闭环（`fuzz/` crate 9 靶 + xtask 有界阶段）。P2-13 部分闭环：本机 miri 已覆盖 host_slice 守卫矩阵、工厂层纯守卫与类型化正向借用（8 例 0 UB），
  存储层类型化缓冲对齐边界已闭环；桥缺符号等 forward 拒绝臂仍属真机边界（#58）。
- 部分可恢复边界仍用 `Internal(String) / Format(String)` 字符串打包，未拆成可匹配变体。

### 3.3 性能（Performance）— 62 / 100

**强项**

- 分页 KV 按需分配 + 引用计数复用；块字节连乘溢出走 `checked_mul`（`paged_kv.rs:25-35`），不回绕。
- 参考内核按视图切片计算，零拷贝主机视图传递；基准取 min-of-N 剔除抖动（`test.rs:276-286`）。
- release `opt-level = 3` + `thin LTO`（`Cargo.toml:38-40`）；有限性预检在量化打包前拦截 NaN/Inf。

**扣分项**

- 真实设备内核未接通，有效算力 / 内存带宽不可实测；性能分反映骨架设计，不代表可达吞吐。
- 配置 / 状态路径存在可收敛的 `.clone()`（§2.3）；优化器 / 档案装配可按引用传参、复用缓冲。
- 调度准入未按 prompt 预留 KV 块（`scheduler.rs:129`）；无计算图融合、无算子级 plan 缓存。
- 个别清单迭代走 `HashMap`，依赖顺序的断言已用键排序规避，但热路径仍宜用有序容器或预排序。

### 3.4 代码精简（Lean）— 74 / 100

**强项**

- 运行时零重依赖：解析只留 `toml`，自研最小 JSON；整数转换经 `int_source!` 宏单份实现（`std/toml.rs:90-100`）。
- 取值导航 / 转换契约 / 装配辅助在 `std/toml` 单处收敛；本轮把重复的档案装载三段断言与本地
  `extract_or` 上提归位（§4）。
- 测试夹具就近收敛到 `src/test.rs`，跨层 harness 外置 `testkit`，单向 path 依赖。

**扣分项**

- 四个超重文件（§3.1）内联了本可拆分子模块的装配段；`extract(...).unwrap_or(...)` 散落在
  `format/format.rs:114,126,140,143`、`meta.rs` 等处，未全部复用 `extract_or`。
- 占位代码与文档承诺需随 P2 同步核销，避免休眠设施反向被描述为已接通（前轮已清过一轮内存池类休眠设施）。

## 4. 本轮落地切片（已验证）

### 4.1 档案装载器上提去重

重复点：`driver.rs` vendor `kernel_map` 与 `reference::bridge::shipped_kernel_archive` 各自内联
同一组「`archive_paths().registry` → `load_table` → `KernelArchive::from_table`」三段断言。

- 新增中立装载入口 `device::registry::shipped_kernel_archive()`（`src/device/registry.rs:1207-1220`），
  三段构建期不变量断言集中一次；运行期可恢复错误仍由 `from_table` 返回 `Result`。
- `driver.rs` vendor `kernel_map` 改调共享入口，移除本地装载样板与不再使用的 `KernelArchive` 导入
  （`driver.rs:834,875-880`）。
- `reference.rs` 删除本地 `shipped_kernel_archive`，装配入口与测试用例改调中立入口
  （`reference.rs:1700,2464`）。

### 4.2 `extract_or` 归位 `std::toml`

- `std/toml.rs` 新增 `pub(crate) fn extract_or`（`std/toml.rs:138-145`），与 `extract` 同族。
- `profile.rs` 删除本地 `extract_or` 与其专属 `FromSource` 导入，22 处调用点不变，改走 std 入口
  （`profile.rs:27`）。

### 4.3 回归实测

- `cargo test --workspace`：538 / 23 / 128 / 36 / 18，0 failed。
- `cargo clippy --workspace --all-targets`：0 warning；`cargo fmt --check`：干净。
- `cargo check --features opencl`、`cargo check --all-features`：编译通过。
- 主 crate NCLOC 26 721 / 92 文件；本轮净变化 +31 / −32，全树 NCLOC 34 239 → 34 234（−5）。

## 5. 改进台账（P0 / P1 / P2）

### P0（阻塞 / 正确性）

- 默认构建无开放 P0：闸门全绿，无生产 panic 穿透边界。

### P1（架构 / 质量 / 精简，低风险可在本机落地）

| 编号 | 维度 | 事项 | 锚点 / 切口 | 风险 |
| --- | --- | --- | --- | --- |
| P1-A1 | 架构 / 精简 | 拆 `driver.rs` 单体为 `src/device/driver/{libload,native,metal,cuda,musa,opencl,rocm,vulkan,sycl}.rs`，cfg 臂原样搬迁 | `driver.rs:349,464,1396,1765,1937,2128,2617,2724,3095` | 中：需核对跨子模块共享 helper 的可见性 |
| P1-A2 | 架构 | 分层文档显式标注「装配期 cfg 桥回引 reference/registry」这条边，区分生产依赖与装配依赖 | `driver.rs:838,1426,1788` | 低：仅文档 |
| P1-A3 | 性能 / 正确性 | 调度准入按 prompt 预留 KV 块；块不足时把请求留 waiting，补「预留失败」错误口径 | `scheduler.rs:127-136`、`paged_kv.rs:71-89` | 中：需补准入失败测试 |
| P1-Q1 | 质量 | 把可恢复边界的 `Internal/Format(String)` 拆成可匹配类型变体；随调用点标注上下文 | `std/error.rs:26,38` | 低-中：错误变体演进 |
| P1-L1 | 精简 | `format/format.rs`、`meta.rs` 剩余 `extract(...).unwrap_or(...)` 迁到 `extract_or` | `format.rs:114,126,140,143`、`meta.rs:29,86,93-95,136,142,148` | 低：纯等价替换 |
| P1-P1 | 性能 | 优化器 / 档案装配热点 `.clone()` 改按引用传参或复用缓冲；先以基准定位再动 | `train/optimizer.rs`(16 clone)、`profile.rs`(18) | 中：需基准防回归 |

### P2（设备 / 工具链边界，需真机或外部工具链）

| 编号 | 事项 | 现状锚点 | 阻塞条件 |
| --- | --- | --- | --- |
| P2-9 | 真实 libfuzzer 进程 + 覆盖率反馈 corpus（本机已闭环） | `testkit/src/fuzz.rs` 公共 `EXECUTORS/executor/feed` 分发；`fuzz/` 独立 crate 9 靶 + 种子语料；xtask `fuzz` 阶段逐靶有界驱动 | 仅余：深度长时模糊留手动 `cargo fuzz run`；需 nightly 工具链 |
| P2-13 | miri 与桥负向矩阵（部分闭环） | `driver.rs` slice_guard 8 例；`storage.rs` OwnedBuffer 类型化缓冲 + host_f32/host_u16 访问器。miri 守卫 + 正向借用 8 例 0 UB | 剩余：桥缺符号/arity/秩/k 拒绝臂需真机桥句柄（#58）；存储层类型化对齐边界已闭环（#59） |
| P2-16 | 跨平台六后端数值一致性对拍（矩阵 harness 已闭环，五栈真机回填） | `reference/compare.rs` 逐元素容差比对；`testkit/src/cross.rs` 配置驱动跨后端矩阵（`verify.toml [cross.shapes]` 共享 f32 matmul 形状），按栈遍历 `backend_factories`，厂商命中双跑对账、桥缺失回退参考档记 skip，聚合 `CrossReport`（matched/skipped/failed + max_abs/max_rel）。已实测：cpu-reference 3 形状 abs=0；Metal `gpu:apple:0` 3 形状匹配（64³ abs=1.103e-6 / rel=6.930e-4）；Win A3000 CUDA + UHD750 OpenCL/SYCL/Vulkan 四栈各 matched=6 skipped=0，三形状容差内匹配（明细见 `src/device/README.md` 矩阵表） | 待回填：region41 V100 CUDA、sha1 S4000 MUSA 容器当前离线（SSH connection refused）；ROCm 骨架占位；Win 采集树为 12/02 旧快照仅定向同步矩阵三件套，整树当前仓复测待容器恢复；f16 hgemm 对拍仍由各栈驱动单测覆盖 |
| P2-E1 | paged_kv 写时复制（CoW）写路径 | `paged_kv.rs:6,40-53` fork 纯共享引用 | 设备可写物理块落地后接线 |
| P2-E2 | 内存抢占 / GPU↔CPU 块换出 | `scheduler.rs` 无逐出臂 | 块预留（P1-A3）先行 |
| P2-E3 | 计算图融合 / 算子 plan 缓存 | 无 Fusion 后端 | 图 lowering 落地后 |

## 6. 自检结论

- 分层、错误链、装配校验、测试闸门四项经实测成立；生产 panic 与重复装载样板已收敛。
- 主要技术债集中在：单文件聚合（P1-A1）、引擎内存管理深度（P1-A3 / P2-E1/E2）、热点克隆（P1-P1）。
- 性能维度当前不可实测为骨架边界所致，不计入代码质量扣分；待真机内核接通后按 P2-16 对拍复测。
