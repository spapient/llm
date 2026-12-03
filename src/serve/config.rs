//! 推理服务部署配置：监听地址、生成上限与流式开关，启动期校验不变量。
//!
//! 档案段缺失回退内置默认值；键名拼写漂移在解析期由白名单拒绝。真实部署的 TLS、
//! 鉴权与 worker 池规模为后续适配点，不在本档预留半成品槽位。

use crate::profile::Config;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{extract_or, reject_unknown, Table};

/// 服务部署档：监听主机 / 端口 / 单请求 token 上限 / 默认是否流式下发。
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub max_tokens: usize,
    pub stream: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            max_tokens: 512,
            stream: true,
        }
    }
}

impl Config for ServeConfig {
    fn validate(&self) -> Result<()> {
        if self.host.trim().is_empty() {
            return Err(FrameError::InvalidState(
                "serve host must be non-empty".into(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(FrameError::InvalidState(
                "serve max_tokens must be > 0".into(),
            ));
        }
        Ok(())
    }
}

const SERVE_KEYS: &[&str] = &["host", "port", "max_tokens", "stream"];

impl ServeConfig {
    /// 从档案表装配；白名单外键在解析期拒绝，装配后过不变量校验。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, SERVE_KEYS, "serve")?;
        let default = Self::default();
        let port = extract_or::<u32>(table, "port", default.port as u32);
        let port = u16::try_from(port)
            .map_err(|_| FrameError::InvalidState("serve port out of range".into()))?;
        let config = Self {
            host: extract_or(table, "host", default.host),
            port,
            max_tokens: extract_or(table, "max_tokens", default.max_tokens),
            stream: extract_or(table, "stream", default.stream),
        };
        config.validate()?;
        Ok(config)
    }

    /// `host:port` 监听地址串。
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::toml::parse;

    crate::rstest!(serve_config_parses_known_keys_and_defaults, [] {
        let table = parse(
            r#"
            port = 9090
            max_tokens = 256
            stream = false
            "#,
        )
        .expect("toml");
        let config = ServeConfig::from_table(&table).expect("config");
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 9090);
        assert_eq!(config.max_tokens, 256);
        assert!(!config.stream);
        assert_eq!(config.bind_addr(), "127.0.0.1:9090");
    });

    crate::rstest!(serve_config_rejects_unknown_key, [] {
        let table = parse(
            r#"
            port = 8080
            workers = 4
            "#,
        )
        .expect("toml");
        assert!(ServeConfig::from_table(&table).is_err());
    });

    crate::rstest!(serve_config_rejects_empty_host_and_zero_tokens, [] {
        let empty_host = ServeConfig {
            host: "   ".into(),
            ..Default::default()
        };
        assert!(empty_host.validate().is_err());
        let zero_tokens = ServeConfig {
            max_tokens: 0,
            ..Default::default()
        };
        assert!(zero_tokens.validate().is_err());
    });

    crate::rstest!(serve_config_rejects_port_out_of_range, [] {
        let table = parse(r#"port = 70000"#).expect("toml");
        assert!(ServeConfig::from_table(&table).is_err());
    });
}
