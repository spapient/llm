//! 执行上下文：设备绑定、框架适配与能力画像。一次 forward / 一步调度对应一个 [`Context`]。
//!
//! 命令流 / 显存池 / 阶段结果表属 P2 接线边界：骨架期不在上下文预埋休眠设施，避免保留
//! 带反向文档的死代码；真实后端接入时经 `FrameworkAdapter` 端口扩展，不在此堆字段。

use crate::api::ExecutionContext;
use crate::capability::Capability;
use crate::device::framework::{FrameworkAdapter, FrameworkRegistry};
use crate::identity::{DeviceId, Framework};
use std::sync::Arc;

/// 执行上下文集合：设备 / 框架 / 已解析适配。
#[derive(Clone)]
pub struct Context {
    device: DeviceId,
    framework: Framework,
    adapter: Option<Arc<dyn FrameworkAdapter>>,
}

impl Context {
    /// 无注册表上下文（测试桩 / 主机参考路径）：适配留空，能力查询返回 None。
    pub fn new(device: DeviceId, framework: Framework) -> Self {
        Self::with_adapter(device, framework, None)
    }

    /// 由档案解析出的适配装配上下文；适配缺失时按裸设备 / 框架绑定。
    pub fn with_adapter(
        device: DeviceId,
        framework: Framework,
        adapter: Option<Arc<dyn FrameworkAdapter>>,
    ) -> Self {
        Self {
            device,
            framework,
            adapter,
        }
    }

    /// 从运行画像装配活动上下文：按 `[active]` 段解析活动适配后绑定。
    pub fn from_profile(profile: &crate::profile::ProfileConfig) -> Self {
        let registry = FrameworkRegistry::from_archives(
            &profile.archive,
            &profile.frameworks,
            &profile.drivers,
            &profile.firmwares,
        );
        let adapter = registry.resolve(&profile.device.device, &profile.device.framework);
        Self::with_adapter(
            profile.device.device.clone(),
            profile.device.framework.clone(),
            adapter,
        )
    }

    pub fn device(&self) -> DeviceId {
        self.device.clone()
    }

    pub fn framework(&self) -> Framework {
        self.framework.clone()
    }

    /// 档案解析出的框架适配（能力画像 / 原生句柄查询入口）。
    pub fn adapter(&self) -> Option<&Arc<dyn FrameworkAdapter>> {
        self.adapter.as_ref()
    }

    /// 活动设备能力画像；未挂适配时返回 None。
    pub fn capability(&self) -> Option<Capability> {
        self.adapter
            .as_ref()
            .map(|adapter| adapter.capability(&self.device))
    }
}

impl ExecutionContext for Context {
    fn device(&self) -> DeviceId {
        self.device.clone()
    }

    /// 能力画像随上下文透传到中立接缝；缺省 `None` 的桩上下文不受影响。
    fn capability(&self) -> Option<Capability> {
        self.capability()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::ProfileConfig;

    /// 编译期守卫：`T: Send + Sync`；上下文跨线程池共享，上界放松即编译失败。
    fn assert_send_sync<T: Send + Sync>() {}

    crate::rstest!(context_is_send_sync, [] {
        assert_send_sync::<Context>();
    });

    crate::rstest!(context_binds_active_adapter_from_profile, [] {
        let profile = ProfileConfig::load_shipped()
            .expect("shipped device.toml loads and validates");
        let ctx = Context::from_profile(&profile);
        assert_eq!(ctx.framework(), Framework::native());
        let adapter = ctx.adapter().expect("active adapter bound to context");
        assert_eq!(adapter.framework().as_str(), Framework::NATIVE);
        let capability = ctx.capability().expect("host capability profile");
        assert_eq!(capability, Capability::default());
    });

    crate::rstest!(execution_context_forwards_capability, [] {
        // 中立接缝取到的画像与直连上下文一致：擦除 seam 不得把能力恒置 None。
        let profile = ProfileConfig::load_shipped().expect("archives load");
        let ctx = Context::from_profile(&profile);
        let erased: &dyn ExecutionContext = &ctx;
        assert_eq!(erased.capability(), ctx.capability());
    });

    crate::rstest!(context_new_without_adapter_leaves_capability_none, [] {
        // 无注册表上下文：设备 / 框架透传，适配留空，能力查询回 None。
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        assert_eq!(ctx.device(), DeviceId::cpu());
        assert_eq!(ctx.framework(), Framework::native());
        assert!(ctx.adapter().is_none());
        assert!(ctx.capability().is_none());
    });

    crate::rstest!(context_erased_device_matches_direct_access, [] {
        // 擦除接缝的设备标识与直连一致：能力对称已由前例覆盖，这里闭合 device 透传。
        let ctx = Context::with_adapter(DeviceId::cpu(), Framework::native(), None);
        let erased: &dyn ExecutionContext = &ctx;
        assert_eq!(erased.device(), ctx.device());
        assert!(ctx.adapter().is_none());
    });
}
