# CLI 命令行入口（`src/cli`）

> 范围：`src/cli/` 全部源码 + 根清单 `[[bin]]` 目标。
> 口径：标注【事实】的内容可在对应文件 / 符号中直接读到；标注【P2】的为预留未落地。
> 锚点约定：只记「文件 + 公共符号」，不记行号——行号随编辑漂移，文件路径与符号名稳定。

## 1. 定位

- 根包 `llm` 的**二进制入口**：根清单 `[[bin]]` 指向 `src/cli/main.rs`【事实，`Cargo.toml`】；`cli` 不挂载进 `llm` lib，`src/lib.rs` 无 `cli` 模块声明。
- 当前只做**随仓档案 / 画像检视**：读取 `ProfileConfig` 装载结果并打印，不启设备句柄、不跑真实推理 / 训练【事实，`app.rs`】。
- 调用方式：`cargo run -- <command>`，或构建后运行产物 `target/debug/llm <command>`。

### 1.1 分层与依赖方向（自上而下，下层不反向引用上层）

```text
main.rs   进程边界：收集 argv，经 #[path] 挂载 lib.rs，转交 cli::run，零解析 / 派发逻辑
 └─► lib.rs   CLI 单元根：子模块声明 + 入口薄再导出，本身不含编排 / 解析 / 处理器逻辑
       ├─► cli.rs   编排根：目录自检 → 解析 → 按表装载画像 → 动作绑定 → 退出码
       ├─► cmd.rs   纯解析：命令目录表 + 封闭动作轴 + 选择结果 + 失败分流 + 健康自检
       ├─► app.rs   处理器：Ctx 上下文 + 各检视 Action 渲染
       ├─► wire.rs        线协议：信封 / 张量帧 / HTTP 自描述字节帧编解码，不绑流类型
       ├─► transport.rs   TCP 传输：连接状态机、按 peer 分锁连接矩阵、信封收发与服务端 TCP 端
       └─► protocol.rs  通信后端装配：进程内集合 / P2P、TCP RPC 后端，按配置装配 concrete 通信器
 └─► llm lib       通信 / 传输件只依赖 lib 公开端口（api::protocol、engine 服务端口与 DTO）
```

`cmd.rs` 不依赖 `app.rs` 与档案装载；`app.rs` 不做参数解析与退出码编排；进程边界只在 `main.rs`。

## 2. 文件与职责

| 文件 | 符号 | 职责 |
| --- | --- | --- |
| `main.rs` | `main` | bin 根：`#[path = "lib.rs"] mod cli`，收集 `env::args().skip(1)` 后调 `cli::run`，按返回码退出 |
| `lib.rs` | `run`（薄再导出）、`app` / `cli` / `cmd` 子模块 | CLI 单元根：声明子模块并把编排入口 `cli::run` 再导出到根；本身不写编排逻辑 |
| `cli.rs` | `run`、`ExitCode`、`execute`、`run_action`、`handler_for`、`fail`、`command_list`、`print_help`、`print_command_help` | 编排：健康自检、解析分流、按 `needs_profile` 装载画像、绑定动作、退出码映射 |
| `cmd.rs` | `Command`、`Handler`、`COMMANDS`、`Selection`、`ParseFailure`、`parse`、`health` | 命令目录事实源与参数解析；选择层纯函数，不触档案、不启进程 |
| `app.rs` | `Ctx`、`Action`、`version`、`list_devices`、`list_profile`、`list_operators`、`list_frameworks`、`list_drivers`、`list_firmwares`、`list_kernels`、`list_compress` | 检视处理器：从上下文取画像并格式化写屏；返回 `Result<()>` |
| `wire.rs` | `MessageKind`、`Envelope`、`TensorFrame`、`HttpMethod`、`HttpRequest`、`HttpResponse` | 线协议：自描述字节帧序列化 / 反序列化，不绑流类型、不持连接状态；游标复用 lib `std::wire` |
| `transport.rs` | `ConnState`、`PeerConnection`、`ConnectionTable`、`TcpServer` | TCP 传输：连接生命周期状态机、按 peer 分锁连接矩阵、信封收发原语与推理服务 TCP 端 |
| `protocol.rs` | `LocalCommunicator`、`RpcCommunicator`、`CommBackend`、`CommConfig` | 通信后端装配：进程内集合 / P2P 与 TCP RPC 后端 concrete 实现及配置工厂；端口契约在 lib `api::protocol` |

## 3. 命令目录（与 `cmd::COMMANDS` 一一对应）

> 下表是 `COMMANDS` 表的可读镜像；新增 / 删除命令时两处必须同步。

| 命令 id | 处理器（`app.rs`） | 需要画像 | 输出内容 |
| --- | --- | --- | --- |
| `version` | `version` | 否 | 包版本与档案 schema 版本，不解析任何 TOML 档案 |
| `devices` | `list_devices` | 是 | 档案登记的设备画像清单 |
| `profile` | `list_profile` | 是 | 活动设备与精度 / 量化 / 并行 / 引擎预算画像 |
| `operators` | `list_operators` | 是 | 算子名、族、允许精度、必备能力标志、输入 / 输出签名与属性 |
| `frameworks` | `list_frameworks` | 是 | 栈登记条目：feature 门控、接通阶段、平台、链接模式、从属栈、绑定依赖 |
| `drivers` | `list_drivers` | 是 | 驱动条目：绑定族、句柄类别、同步标记、库路径、探测 / 驱动原语与符号表 |
| `firmwares` | `list_firmwares` | 是 | 固件条目：驱动 / 运行时版本、健康原语、能力实测是否在册 |
| `kernels` | `list_kernels` | 是 | 内核条目：算子族、策略档位、后端、回退标记、允许精度、厂商预置入口 |
| `compress` | `list_compress` | 是 | 帧校验策略与块级并行编解码预算 |

### 3.1 输出格式（照 `app.rs` 渲染，不另造格式）

- `version`：两行——`llm <包版本>`、`schema <SCHEMA_VERSION>`。
- `devices`：每台设备一行

  ```text
  <kind>:<vendor>:<model> | frameworks=<逗号分隔栈清单> dtypes=<逗号分隔精度> isas=<逗号分隔指令集>
  ```

- `profile`：五行

  ```text
  active: <device> [<framework>]
  precision: compute=<dtype> storage=<dtype> kv_cache=<dtype>
  quant: scheme=<方案> group_size=<整数>
  parallel: data=<rank>/<world> tensor=<rank>/<world> pipeline=<stage>/<world>
  engine: batch=<批大小> seq=<序列长> block=<块长> util=<显存占比> budget=<新 token 上限> memory=<字节|auto>
  ```

- `operators`：每个算子一行

  ```text
  <name> [<族>] dtypes=<逗号分隔允许精度> requires=<逗号分隔必备能力标志> inputs=<规格,…> outputs=<规格,…> attrs=<key=value,…>
  ```

  输入 / 输出规格：`[dims,…]:<dtype|->:<layout|->`；属性按 key 升序渲染。

- `frameworks`：每条栈登记一行

  ```text
  <name> | feature=<crate feature|none> status=<阶段> platforms=<逗号分隔平台> link=<链接模式> requires=<逗号分隔从属栈> deps=<crate@版本,…>
  ```

- `drivers`：每条驱动一行

  ```text
  <name> | binding=<绑定族> handle=<句柄类别> sync=<yes|no> libs=<逗号分隔库路径> probe=<探测原语> driver=<驱动原语> probe_sym=<key=value,…> driver_sym=<key=value,…>
  ```

  符号表按 key 升序渲染；空表落空串。

- `firmwares`：每条固件一行

  ```text
  <name> | driver=<驱动版本符号> runtime=<运行时版本符号|n/a> health=<健康原语> capability=<yes|no>
  ```

- `kernels`：每条内核一行

  ```text
  <name> | kind=<算子族> strategy=<策略档位> backend=<后端> fallback=<yes|no> dtypes=<逗号分隔允许精度> preset=<字段:符号,…>
  ```

  预置入口字段固定顺序 `mps,cublas,musa,sycl,opencl,vulkan`；未登记落空串。

- `compress`：两行

  ```text
  frame: checksum=<yes|no>
  parallel: enabled=<yes|no> block=<块字节> min=<最小并行字节> workers=<整数|auto>
  ```

## 4. 开关与解析规则（`cmd::parse`）

| 输入 | 归类 | 行为 |
| --- | --- | --- |
| `--help` / `-h` | 全局开关 | 置 `help`；命中命令时打印单命令帮助，否则进入全局帮助视图 |
| `--list` / `-l` | 全局开关 | 置 `list`，只列命令目录 |
| `--version` / `-V` | 全局开关 | 置 `version`，等同 `version` 子命令，不装载画像 |
| 首个非开关词 | 位置参数 | 命中 `COMMANDS` 的命令 id；未命中返回 `ParseFailure::UnknownCommand` |
| 命令之后的非开关词 | 尾随参数 | 收入 `Selection::trailing`（预留，当前不消费） |
| 其余 `-` / `--` 前缀词 | 开关 | 未识别即返回 `ParseFailure::UnknownFlag`，不当作命令名 |

- 空参、`--help`、`--list` 且无命令时：编排层回退帮助视图，退出码 `0`。
- `llm <command> --help`：打印该命令用法、用途与是否需要画像，退出码 `0`。
- 解析失败分两支：`UnknownCommand`（附可选命令清单）与 `UnknownFlag`（提示 `--help`），提示文案在 `cli.rs` 渲染。

## 5. 退出码（`cli::run` / `ExitCode`）

| 码 | 枚举 | 含义 | 触发 |
| --- | --- | --- | --- |
| `0` | `ExitCode::Ok` | 成功 | 帮助视图，或处理器 `Ok(())` |
| `1` | `ExitCode::Fail` | 执行 / 档案失败 | 画像装载或处理器返回 `Err(FrameError)`，错误透传 stderr |
| `2` | `ExitCode::Usage` | 目录缺陷 / 未知命令 / 未知开关 | `health` 自检失败、`UnknownCommand`、`UnknownFlag` |

退出码以 `ExitCode` 封闭枚举分类，`as_i32()` 落进程整数；错误统一经 `fail(FrameError)` 一处映射到 stderr 与 `ExitCode::Fail`，处理器内不重复写退出逻辑。

## 6. 内部抽象

- `Command`：目录条目，字段 `id` / `summary` / `handler` / `needs_profile`；`needs_profile` 是执行类别轴，入口据此决定是否装载画像，派发臂不为「免档案命令」与「检视命令」分别写分支。
- `Handler`：封闭动作轴枚举（`Version / Devices / Profile / Operators / Frameworks / Drivers / Firmwares / Kernels / Compress`）；编排层 `handler_for` 将其绑定到 `app.rs` 的 `Action`。
- `Selection`：解析结果（命中命令、`help`、`list`、`version`、`trailing`）。
- `ParseFailure`：解析失败封闭枚举（`UnknownCommand` / `UnknownFlag`）。
- `ExitCode`：退出码封闭枚举（`Ok / Fail / Usage`），`as_i32()` 落 0 / 1 / 2。
- `Ctx<'a>`：处理器上下文，持 `Option<&ProfileConfig>`；`Ctx::profile()` 在缺档时返回类型化 `InvalidState`，不取 `expect/unwrap`。
- `Action`：统一处理器签名 `fn(&Ctx) -> Result<()>`。
- `health`：目录自洽校验——id 唯一、`id` 与 `summary` 非空；入口启动期调用，目录漂移早失败。

### 6.1 运行数据流

```text
run(args)
  ├─ health() 目录自检（失败 → ExitCode::Usage 2）
  ├─ parse(args) → Selection（失败 → 分流提示，ExitCode::Usage 2）
  ├─ version 开关 → run_action(Version, None)（ExitCode::Ok 0，不装画像）
  ├─ list / 无命令 → print_help（ExitCode::Ok 0）
  ├─ <command> --help → print_command_help（ExitCode::Ok 0）
  ├─ 按 command.needs_profile 决定是否 ProfileConfig::load_shipped()
  │     └─ 装载失败 → fail(FrameError)（ExitCode::Fail 1）
  ├─ 装配 Ctx { profile }
  └─ handler_for(handler)(&Ctx) → Ok(()) 退出 0 / Err → fail 退出 1
```

## 7. 扩展一个新命令（最小步骤）

1. `cmd.rs::Handler` 追加一个变体；
2. `cmd.rs::COMMANDS` 追加一行：`id`、`summary`、`handler`、`needs_profile`；
3. `app.rs` 按 `Action` 签名新增一个处理器（需要画像时经 `Ctx::profile()` 取引用）；
4. `cli.rs::handler_for` 补一条 `Handler::变体 => app::处理器` 映射。

不新增厂商 / 后端分支；命令的执行类别由表内 `needs_profile` 声明，解析层与处理器不重复判断。

## 8. 边界与预留（P2）

- `Selection::trailing`：命令后的位置参数，预留给未来档案覆写通道，当前不消费【P2】。
- 尚无环境变量 / 命令行参数覆写档案的通道；CLI 不读环境配置【P2】。
- 无 `run` / `serve` 一类推理或训练执行命令；真实设备装配、句柄与内核执行不在本层【P2】。

## 9. 防漂移约定

- 命令集合以 `cmd.rs::COMMANDS` 为唯一事实源；本文件 §3 表必须与之逐项对齐，新增命令两处同改。
- 输出格式以 `app.rs` 各处理器的 `println!` 为准；调整格式时同步 §3.1。
- 文档不记行号；符号改名时同步本文件的符号引用。
- 测试沿用仓内自研 `llm::rstest!`，禁止裸 `#[test]`；解析、分流、健康自检与退出码用例在 `cmd.rs` / `cli.rs` 各自 `#[cfg(test)]` 模块内。
