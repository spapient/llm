# TLS 远程客户端加固方案（R67）

日期：2026-12-04　feature：`remote-tls`　环：远程装载客户端（L0 `src/std/remote.rs`）

## 1. 现状锚点

| 件 | 位置 | 口径 |
| --- | --- | --- |
| rustls 依赖 | `Cargo.toml:20` | 0.23，`default-features=false`，features `ring/std/tls12` |
| Mozilla 根集 | `Cargo.toml:21` | `webpki-roots = 1.0` optional |
| 自签夹具 | `Cargo.toml:24` | `rcgen 0.14` ring，仅 loopback 对拍用 |
| feature 聚合 | `Cargo.toml:59` | `remote-tls = [dep:rustls, dep:webpki-roots, dep:rcgen]` |
| 生产接线 | `src/std/remote.rs:632-664` `wrap_tls` | OnceLock 单例 `Arc<ClientConfig>`；webpki 根；`with_no_client_auth`；SNI；同步 `complete_io` 握手循环 |
| 直连超时 | `remote.rs:549-559` `connect_tcp` | `set_read_timeout` / `set_write_timeout` 复用 `RemoteConfig.timeout_ms` |
| 代理隧道 | `remote.rs:562-585` `connect_via_proxy` | CONNECT 2xx 隧道后再叠加 TLS |
| 测试夹具 | `remote.rs:1088-1115` | 显式 `ring::default_provider()` + `builder_with_provider` + `with_safe_default_protocol_versions` |
| 关闭分支 | `remote.rs:666-671` | 未开 feature 时 https 显式 `InvalidState` 拒绝 |

## 2. 联网调研结论（rustls 0.23.47）

- **Crypto provider**：0.23 内置 `aws_lc_rs`（默认）与 `ring` 两个 provider；`default-features=false` 移除 aws-lc-rs 隐式依赖。`ClientConfig::builder()` 取**进程全局默认 provider**；显式路径为 `builder_with_provider(provider.into())`，不依赖 `install_default()` 注册顺序。两个内置 provider 同时参与编译会运行时 panic，本仓只编 ring，安全。<RichMediaReference>["https://docs.rs/rustls/0.23.47/rustls/","https://docs.rs/rustls/latest/rustls/crypto/struct.CryptoProvider.html"]</RichMediaReference>
- **TLS 版本**：0.23 无独立 `tls13` feature；1.3 由所选 provider 默认启用，`tls12` feature 仅开关 1.2。`with_safe_default_protocol_versions()` 给出 1.2+1.3 安全默认集。<RichMediaReference>["https://docs.rs/crate/rustls/latest/source/src/lib.rs"]</RichMediaReference>
- **ALPN**：构造 `ClientConfig` 后写 `config.alpn_protocols: Vec<Vec<u8>>`；本客户端为 HTTP/1.1 Range 传输，通告 `http/1.1`，避免被对端协商到未实现的 h2。
- **系统原生根**：`rustls-native-certs::load_native_certs()` 合并 macOS Keychain / Windows 证书库 / Linux openssl 路径（`SSL_CERT_FILE` 优先）；官方更推荐 `rustls-platform-verifier`，但后者 API 面向平台校验器，本仓为纯 std 同步线帧，暂不引入。<RichMediaReference>["https://docs.rs/rustls-native-certs/0.8.5/rustls_native_certs/","https://lib.rs/crates/rustls-native-certs"]</RichMediaReference>
- **会话复用**：`ClientConfig` 默认持有内存会话缓存；连接池已按 `host:port` 复用 TCP/TLS 流，非缺口。

## 3. 本轮落地（P0，能力轮 +6 行）

`wrap_tls` 生产侧对齐测试夹具的显式 provider 口径：

1. `builder_with_provider(ring::default_provider().into())`：消除对进程全局默认 provider 注册顺序的隐式耦合。
2. `with_safe_default_protocol_versions()`：版本策略显式化；返回 `Result`，映射 `FrameError::Format`，**生产路径不使用 expect/unwrap**（Q1）。
3. `config.alpn_protocols = vec![b"http/1.1".to_vec()]`：通告 HTTP/1.1。
4. OnceLock 单例 `Arc<ClientConfig>` 共享、webpki 根集、SNI、无客户端认证、同步握手循环——口径不变。

### 3.1 门禁实测（双 feature）

| 口径 | fmt | build | clippy --lib | lib test |
| --- | --- | --- | --- | --- |
| 默认 feature | 净 | 绿 | 0 告警 | 1142 passed / 0 failed / 7 ignored |
| `remote-tls` | 净 | 绿 | 0 告警 | 1142 passed / 0 failed / 7 ignored |

### 3.2 五数（`docs/audit/2026-12-04-p2-17.json`，audit 直出）

| 维度 | 基线 p2-16 | p2-17 | 字段 |
| --- | --- | --- | --- |
| L | 36658 / 154 | 36612 / 154 | `L.code` / `L.files` |
| D | 2141 / 45 / 0.0012 | 2139 / 45 / 0.0012 | `D.clusters` / `D.duplicated_lines` / `D.duplication_pct` |
| R | 556/1073 = 0.5177 | 556/1074 = 0.5177 | `R.shared_pub_lines` / `R.total_impl_lines` / `R.ratio` |
| A | 0 / 2 / 1073 | 0 / 2 / 1074 | `A.cycles` / `A.cross_layer_refs` / `A.pub_items` |
| Q | 48 / 6 / 62 / 1 | 48 / 6 / 62 / 1 | `Q.prod_unwrap_expect` / `Q.prod_panic` / `Q.prod_unsafe` / `Q.error_enum_count` |

> L/R 含并行在途干扰，非本轮单轮 Δ；本轮源码 diff 为 7 插 1 删（净 +6），属能力轮预算（≤50 行/项，C5）。

## 4. 隔离清单（本轮不做，附理由与优先级）

| 发现 | 位置 | 为何不属本轮 | 优先级 |
| --- | --- | --- | --- |
| 自定义 CA 文件注入口 | `RemoteConfig`（`remote.rs:109-138`） | 当前无调用点传 CA 路径，新字段属 F8 零消费者预埋；待档案/CLI 配置族成形后同批落（U2 表驱动：CA 路径下沉 TOML） | P1 |
| 系统原生根合并 | 依赖 `rustls-native-certs` | 新三方依赖；webpki Mozilla 根集已是公网客户端推荐基线；仅内网自签/企业 CA 场景需要，随 CA 注入口同批评估 | P1 |
| 握手独立 deadline | `remote.rs:657-662` | 握手复用 socket read/write timeout（`timeout_ms`），慢握手已被超时覆盖；独立 deadline 仅在需区分握手/传输超时时再加 | P2 |
| TLS 错误细分变体 | `FrameError`（`std/error.rs:10-38`） | 现握手/证书/协议失败已分 connect / handshake 两条文案收敛于 `Format`；新增变体须配 i18n 键与消费点，留 Q2 错误出口轮统一处置 | P2 |
| 会话复用调优 | `ClientConfig.session_storage` | 默认内存缓存在位；连接池已复用流，无观测证据表明会话重建是瓶颈 | P2 |

## 5. 红队三问

1. **显式 ring provider 是否会与未来 aws-lc-rs 切换冲突？** 不会：provider 在构造点显式注入，切换仅改 `builder_with_provider` 入参与 Cargo feature，不动接线；本仓只编 ring，无双 provider panic 风险。
2. **ALPN `http/1.1` 是否会拒绝支持 h2 的公网对端？** 不会：ALPN 是协商通告，对端只支持 h2 时按其策略回退或拒绝；本客户端线帧仅实现 HTTP/1.1，通告 h2 反而会进入未实现路径。
3. **`with_safe_default_protocol_versions` 的 Result 在生产被吞吗？** 没有：`.map_err(...)?` 显式映射 `FrameError::Format` 并提前返回，未使用 expect/unwrap；clippy `--lib` 双口径 0 告警。

## 6. 失败模式自检

- 抽象膨胀：未新增 trait/泛型，R 持平（0.5177）。
- 假复用：未抽共享件；provider 构造仅 `wrap_tls` 单生产点 + 测试夹具独立构造。
- 宏折叠：无宏，D 命中 45 持平。
- 双份事实：provider/版本口径生产与测试各自构造，差异仅在测试需自签根；未把根集或 provider 常量复制第二份。
- 顺手扩张：diff 仅 `remote.rs` 的 `wrap_tls` 段，未触及装配/在途 10 文件。
- 指标漂移：五数取自 audit JSON，未手填；快照 `p2-17` 顺延未覆盖基线。
- 能力缩水：TLS 能力只增（provider 显式化、版本策略、ALPN），未删既有分支；用例数 1142 持平。

## 7. 回滚

```
git checkout -- src/std/remote.rs docs/audit/2026-12-04-p2-17.json .cargo/agent/ledger.tsv docs/refactor-log.tsv
```
