# 设备常驻 Storage 抽象设计（主机块 ↔ 设备常驻缓冲接缝）

状态：设计定稿，未动代码。锚点：`src/storage.rs`（`Storage` / `StorageKind` / `MemoryBlock`）、`src/context.rs`（上下文仅 device/framework/adapter 三槽，池簿籍为 P2 预留）、`src/device/framework.rs`（`FrameworkAdapter` / `NativeHandle`）、`src/device/driver.rs`（桥 C ABI / `host_unregister` Drop 联动）。

## 1. 现状与目标

### 1.1 现状（已核对）

- `Storage { kind: StorageKind, dtype, device, align, byte_len }`；`StorageKind` 三态：
  - `Owned { bytes: Vec<u8> }`：本进程持有主机字节向量；
  - `Slice { base: Arc<dyn MemoryBlock>, byte_offset, len }`：mmap / 外部块零拷贝切片；
  - `Device { buffer_id: BufferId }`（`BufferId = usize`，与 `NativeHandle.raw` 同口径）：设备常驻缓冲标识簿籍，主机侧不解引用；`alloc` 在非 CPU 设备上以零值 `buffer_id: 0` 占位，**仅登记占用，无真实设备分配**（D1a 已落中立簿籍；D1b 已落后端 `alloc_buffer` / `free_buffer` 端口 trait 缺省实现，真实设备分配仍 P2 未接通）。
- `host_bytes()`：`Owned` / `Slice` 返回主机字节块，`Device` 返回 `None`；reference 主机内核读视图在此显式拒绝设备存储。
- Drop 联动：非 CPU 且 `host_bytes()` 存在时，`Storage::drop` 调 `driver::host_unregister(ptr, len)`，把释放区间广播给所有已加载 native 桥，注销桥内持久 pin 注册表；CPU / Device 无 host 注册，直接返回；设备 buffer 释放走后端端口，骨架态 no-op、零值不解引用。
- 池簿籍属 **P2 预留**：`context.rs:3-4` 注释明令骨架期不在上下文预埋池 / 休眠设施，当前 `Context` 仅持 `device / framework / adapter` 三槽，无尺寸类空闲槽、字节记账或容量字段。下列 ADR-S-002 / S-003 描述的 `MemoryPool` 簿籍层为后端落地时的设计目标，非现状在位实现。
- `FrameworkAdapter` 现有端口：`framework / supports / native_handle / capability`；`NativeDriver` 端口族经 D1b 补 `alloc_buffer`（缺省 `UnsupportedDevice`）/ `free_buffer`（缺省幂等 `Ok`）与 `CopyDirection { HostToDevice / DeviceToHost / DeviceToDevice }` 方向枚举；**统一 `copy` 数据通路与桥 buffer 符号仍留 P2-3**。`NativeHandle { raw: usize }` 为上下文 / 队列不opaque句柄，零值占位。
- 桥统一 C ABI 现有符号：`llm_dev_count / llm_dev_name / llm_dev_handle / llm_cap_flags / llm_sgemm / llm_hgemm / llm_softmax / llm_host_unregister`；无设备 buffer `alloc / free / copy` 符号。
- `TensorView` 持有 `Arc<Storage>`；reshape / slice 只改视图元数据，不复制字节。

### 1.2 真机事实依据

F20 / F21 在 S4000 真机分段测量：f32 4096³ full 42.8ms → noH2D 11.7ms → kernel 9.84ms（H2D A+B ≈31.1ms）；f16 52.8ms → noH2D 3.31ms → kernel 1.85ms（H2D ≈49.5ms）。**每轮 H2D A/B 上行是端到端绝对主瓶颈**，D2H 回程与 kernel 占比很小。消除重复上行（权重 / 激活设备常驻）是端到端最大收益项；该能力当前冻结在 Storage / 接线层 P2。

### 1.3 目标

- 中立 `Storage` 能表达一块归属设备的常驻缓冲，视图复用既有 `Arc<Storage>` 零拷贝路径。
- 分配 / 拷贝 / 释放原语收口到后端适配端口，中立层不反向依赖具体后端类型。
- 权重长期驻留与激活临时池化两条生命周期分簿籍，互不污染。
- 骨架期不预埋未接线的具体后端 buffer 实现；缺省端口返回 `None` / `Unsupported`，不静默出数。

## 2. 需求摘要

### 功能需求

- 表达设备常驻缓冲：记录 dtype / device / align / 字节长 / 后端 buffer 标识；主机侧不解引用。
- 两类生命周期：权重加载期一次 H2D 驻留、Drop 才释放；激活经池槽复用、前向结束回收。
- 拷贝原语方向：H2D（host → device）、D2H（device → host）、D2D（device → device），由后端端口实现。
- 设备 buffer 释放与 `Storage` 生命周期绑定；共享视图经 `Arc` 引用计数收口。

### 非功能需求

- 中立层热路径（视图取字节 / 形状 / dtype）零后端分发；后端原语只在分配 / 拷贝 / 释放边界进入。
- 依赖单向：`storage` 中立层不 `use` 任何后端具体类型；后端端口定义在 `device` 层回调中立抽象。
- 新增栈只实现后端 buffer 端口一次；中立 Storage 结构不改。
- 失败语义沿用既有口径：缺后端 / 设备不受支持 → `Result::Err(Unsupported*)`，不在切片上 `unwrap` / `panic`。

## 3. 结构

```mermaid
graph TD
    subgraph 中立层["storage（不依赖后端）"]
        ST["Storage<br/>kind / dtype / device / align / byte_len"]
        K1["Owned { Vec<u8> }"]
        K2["Slice { Arc&lt;MemoryBlock&gt; }"]
        K3["Device { buffer_id }<br/>(P2 新增)"]
        ST --> K1
        ST --> K2
        ST --> K3
    end

    subgraph 设备层["device（后端适配端口）"]
        AD["FrameworkAdapter 扩展端口<br/>alloc / free / copy（P2, 缺省 None）"]
        BR["桥 C ABI<br/>llm_dev_buffer_alloc/free/copy（P2 补契约）"]
        AD --> BR
    end

    subgraph 簿籍层["context MemoryPool"]
        POOL["尺寸类槽 + 字节记账<br/>host / device 分簿籍（P2）"]
    end

    K3 -- "buffer_id 经端口解析" --> AD
    POOL -- "槽号记账，不持指针" --> ST
    AD -- "Drop: free(buffer_id)" --> K3
    K1 -- "Drop: host_unregister(pin 注销)" --> BR
```

## 4. 关键决策（ADR）

### ADR-S-001 设备缓冲作为 Storage 新 kind，中立层不定义泛型 buffer trait

- **现状**：`Foreign { opaque }` 是设备侧占位，无分配语义；`FrameworkAdapter` 无 buffer 端口。
- **决策**：在 `StorageKind` 新增 `Device { buffer_id: BufferId }`（`BufferId` 为后端分配回写的不透明标识，类型取 `usize` / 后端句柄位，与 `NativeHandle.raw` 同口径）。中立 `Storage` 只簿籍 dtype / device / align / byte_len / buffer_id，不持有具体后端指针类型。真实 `alloc / free / copy` 由 `device` 层后端端口实现。
- **后果**：视图层 `Arc<Storage>` 路径对设备缓冲零改动；中立层无后端回边。后端 buffer 类型不进 `storage` 模块。
- **备选**：
  - *中立层定义泛型 `DeviceBuffer` trait 由后端实现* —— 否决。骨架期无真实后端落地，预埋 vtable / 泛型方法表属重复抽象，与 F3（`CommunicatorOf`）、F7（`ParameterOptimizer<E>`）收口教训同构；待第三种原生精度 / 真实后端落地再补单态对应物。
  - *每后端在 `StorageKind` 存具体指针 enum* —— 否决。`storage` 中立层反向枚举 cuda/metal/musa 指针类型，破坏 §2 依赖方向。

### ADR-S-002 权重常驻与激活临时缓冲分簿籍，不共用一条回收路径

- **现状**：池簿籍尚未落地（骨架期上下文无池槽）；真机证据显示重复 H2D 主因是激活 / 权重每轮重上行，P2 池化需先区分两类生命周期。
- **决策**：两类设备缓冲分簿籍：
  - **权重常驻（persistent）**：权重加载期经一次 H2D 落到设备 buffer，模型存活期内驻留；不进激活空闲链，Drop（模型卸载）才走后端 `free`。对齐 Burn persistent memory：长期驻留张量独立于临时池。
  - **激活临时（scoped）**：前向中间量经 `MemoryPool` 尺寸类槽复用；前向结束回收入空闲链，供下一轮同尺寸类命中复用。
- **后果**：权重免每轮上行（主瓶颈消除）；激活复用避免显存膨胀。两条路径在簿籍层可分别记账常驻字节 / 在借临时字节。
- **备选**：
  - *激活也全部常驻不回收* —— 否决。显存随序列长度 / 批宽无界增长，无碎片回收。
  - *权重与激活共用单一空闲链* —— 否决。权重被回收入槽会导致下一轮重新 H2D，常驻收益落空；两类回收触发条件不同，混簿籍易误释放。

### ADR-S-003 MemoryPool 保持簿籍层，真实设备指针由后端 buffer 句柄托管

- **现状**：骨架期无池实现；下列簿籍口径（出槽号不持指针、容量上限、字节记账）为 P2 落地目标，当前源码不存在 `next_slot` / 空闲链 / `cap` / `allocated_bytes` 字段。
- **决策**：池职责不变——尺寸类匹配 + 槽号分配 + 字节记账。设备 buffer 的真实指针 / VA / USM 地址由后端端口返回的 `BufferId` 托管，池只记录槽号与字节数。P2 接通时按 `device` 分簿籍（host 池与各 device 池分立），`cap` 由探测显存 × `gpu_memory_utilization` 回填。
- **后果**：池为中立簿籍层，落地后后端替换不影响簿籍算法；尺寸类策略沿用现有 `size_class`（对齐到幂二）。
- **备选**：*池直接持有后端 buffer 指针* —— 否决。池在 `context` 中立层，持有指针会把后端类型引入簿籍层；且 host mmap 块与设备 buffer 生命周期语义不同，不宜同结构。

### ADR-S-004 拷贝原语收口为后端适配端口，Storage 自身不内联 memcpy

- **现状**：桥内 sgemm/hgemm 路径由调用方把主机切片直传桥；无独立拷贝符号。
- **决策**：在 `FrameworkAdapter`（或其 `NativeDriver` 端口族）扩展 buffer 原语：`alloc(device, bytes, align) -> BufferId`、`free(device, BufferId)`、`copy(direction, src, dst, bytes)`；方向枚举 `H2D / D2H / D2D`。缺省实现返回 `None` / `UnsupportedDevice`。桥 C ABI P2 阶段补 `llm_dev_buffer_alloc / free / copy` 符号位（与既有 `llm_host_unregister` 同按需导出口径）。
- **后果**：Storage 不感知 memcpy 细节；跨设备拷贝显式走 D2D，不允许跨设备共享视图。拷贝与提交绑定当前 `Context` 所持 Stream。
- **备选**：*在 `Storage` 上内联 `copy_to_device` 方法* —— 否决。Storage 中立层无后端句柄，内联拷贝方法被迫回调后端，接缝上移到设备层更清晰。

### ADR-S-005 Drop 释放按存储归属分流：host pin 注销 vs 设备 buffer 释放

- **现状**：`Drop` 只处理 host `host_bytes()` 的 pin 注销；`Foreign` 无释放动作。
- **决策**：`Storage::drop` 按 `kind` 分流：
  - `Owned / Slice`：维持现有 `host_unregister` 区间注销联动（CPU 直接返回）；
  - `Device { buffer_id }`：经后端端口 `free(device, buffer_id)`；无端口（骨架态）为 no-op，`buffer_id` 零值占位不解引用。
- **后果**：既有 host pin 链路不改写；设备 buffer 释放与 `Arc<Storage>` 最后一次 drop 对齐，共享视图不提前释放。`BufferId` 生命周期与分配它的后端上下文同寿（沿用 ADR-L3-004：库 / 句柄同生命周期口径）。
- **备选**：*统一一个 `release` 端口处理两类* —— 否决。host 注销是区间匹配注册表，设备 free 是句柄释放，语义不同；分流在 Drop 单点收口更直接。

### ADR-S-006 流与并发归属 Context；骨架期单流同步，多流异步留 P2

- **现状**：骨架期 `Context` 未持流 / 队列（`context.rs:3-4`）；桥内 gemm 提交后同步等待。多流队列为 P2 预留，当前源码不存在 `StreamQueue`。
- **决策**：buffer 分配 / 拷贝 / 内核提交绑定 `Context` 当前流；设备 buffer 不跨流共享未同步的写入。骨架期维持同步口径；多流并发、计算 / 拷贝异步重叠（pinned 路径可再评估，见 F21）随激活池化落地一并接入。
- **后果**：骨架期无竞态窗口；异步流水不预埋未接线的流依赖。
- **备选**：*buffer 自持有独立流队列* —— 否决。流归属执行上下文，buffer 自管流会造成上下文 / 缓冲两套调度口径。

## 5. 分期落地路径（P2）

| 阶段 | 内容 | 冻结边界 |
| --- | --- | --- |
| P2-1 标识与端口契约 | `StorageKind::Device` + `BufferId` 簿籍；后端 `alloc/free` 端口 trait 方法与缺省实现；方向枚举；桥 C ABI 补 buffer 符号位；Drop 分流骨架。**D1a 已落**：Device 变体 + BufferId + `from_device` + `buffer_id()` + Drop 骨架 no-op；**D1b 已落**：`NativeDriver::alloc_buffer/free_buffer` 缺省实现 + `CopyDirection` 枚举；**留 P2-3**：统一 `copy` 数据通路（host 指针 / BufferId 双形态签名）与桥 `alloc/free/copy` 符号位 | 不接具体后端分配；`buffer_id` 零值占位；无生产调用方 |
| P2-2 权重常驻 | `WeightBag` 加载 → H2D 一次 → `Device` buffer 驻留；模型卸载 Drop 释放；权重簿籍独立计数 | 激活池化尚未落地；单流同步 |
| P2-3 激活池化 | `MemoryPool` 按 device 分簿籍；设备槽尺寸类复用；H2D / D2H 拷贝端口接通；前向结束回收 | 多流异步重叠仍留后续 |
| P2-4 并发与回填 | 多流队列接通；池 `cap` 按探测显存 × 利用率回填；碎片策略（精确尺寸优先 → 最小可容纳回退新块，对齐 Burn chunk/slice） | 跨设备 D2D 视确有分布式需求再开 |

## 6. 风险与缓解

- **句柄悬垂**：`Arc<Storage>` 共享期间 `BufferId` 有效；后端上下文 / 库与 buffer 同生命周期托管（ADR-L3-004 口径）；Drop 后不再分发该视图。
- **显存碎片**：尺寸类 + 精确匹配优先，空闲块按可容纳最小块回退；常驻权重与临时激活分簿籍，避免大块权重被切进激活空闲链。
- **跨设备误用**：D2D 为显式端口调用；视图 `device` 不匹配时内核派发返回 `UnsupportedDevice`，不做隐式跨设备拷贝。
- **骨架期死代码**：`Device` 端口缺省 `None`，不预埋 cuda/metal/musa 具体 buffer 实现；接线随 P2 阶段逐栈补齐，未接线路径不留伪接通。
- **口径漂移**：buffer 标识 / 字节长 / align 以 `Storage` 簿籍为单一事实源，后端端口返回值回写 `BufferId`，不在桥侧另存副本。

## 7. 对照标杆

- **Burn**：后端各自持有 buffer 类型（CPU `Bytes` / GPU 后端缓冲）；内存池 chunk/slice 两级，精确尺寸命中优先、最小可容纳回退新 chunk；Persistent Memory 把模型常驻张量与临时池分离。本设计 ADR-S-002 / S-003 / P2-4 与其同构。
- **vLLM / PyTorch 口径**：权重加载一次驻留 VRAM，KV cache 与激活经块池复用；H2D 只发生在加载与必要回拷。本设计权重常驻（P2-2）对齐该口径。
- **本仓既有约束**：依赖单向、擦除 facade + 泛型核心双层、缺省 `None` 不伪接通、脏字节只返 `Result`——设备缓冲抽象沿用同一套骨架期纪律。
