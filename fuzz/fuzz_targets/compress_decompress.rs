#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // 与 `cargo test` harness 共用 testkit 注册表：feed 把非法输入归 Err，不允许 panic。
    let _ = testkit::fuzz::feed("compress_decompress", data);
});
