// ── libloading 族通用装载器：opencl / rocm / vulkan / sycl 共用 ──────────────
//
// 四端都是「配置读 driver.toml → 按平台 dlopen → 读符号名」同一套动作；差异只在 ABI 与符号。
// 这里把「读档案 / 平台匹配 / 厂商归名 / 按名 dlopen」只写一次，各端模块只保留枚举 / 句柄 / 实测。

// 共享装载工具：各函数按 feature 组合被不同后端引用，允许部分未引用。
#![allow(dead_code)]

use super::*;
use crate::device::registry::DriverArchive;
use std::sync::OnceLock;

pub(crate) fn platform_matches(p: &str) -> bool {
    match p {
        "macos" => cfg!(target_os = "macos"),
        "linux" => cfg!(target_os = "linux"),
        "windows" => cfg!(target_os = "windows"),
        "android" => cfg!(target_os = "android"),
        _ => false,
    }
}

/// 厂商字符串 → 规范厂商名（多后端共用的归名规则）。
#[allow(dead_code)] // opencl 使用；rocm/vulkan/sycl 单独构建时可能未引用
pub(crate) fn vendor_name(v: &str) -> &'static str {
    let lv = v.to_ascii_lowercase();
    if lv.contains("intel") {
        "intel"
    } else if lv.contains("nvidia") {
        "nvidia"
    } else if lv.contains("amd") || lv.contains("advanced micro") || lv.contains("hygon") {
        "amd"
    } else if lv.contains("apple") {
        "apple"
    } else if lv.contains("arm") || lv.contains("mali") {
        "arm"
    } else {
        "unknown"
    }
}

/// 配置事实源：`driver.toml` 全表（一次读取、进程级缓存）。
static ARCHIVE: OnceLock<Option<DriverArchive>> = OnceLock::new();

fn archive() -> Option<&'static DriverArchive> {
    ARCHIVE
        .get_or_init(|| DriverArchive::load(crate::meta::archive_paths()).ok())
        .as_ref()
}

pub(crate) fn entry(name: &str) -> Option<&'static DriverEntry> {
    archive().and_then(|a| a.get(name))
}

/// 配置读 Lib：运行期 dlopen `driver.toml` 声明的当前平台库（调用方自行缓存）。
pub(crate) fn library(name: &str) -> Option<libloading::Library> {
    let e = entry(name)?;
    let branch = e
        .library
        .iter()
        .find(|l| l.platform.as_deref().is_some_and(platform_matches))?;
    // SAFETY: 配置声明的系统运行库路径，dlopen 装载系统库。
    unsafe { libloading::Library::new(&branch.path) }.ok()
}
