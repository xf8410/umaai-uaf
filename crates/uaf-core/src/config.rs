//! UAF 剧本配置段（`uaf_config.toml`）：训练员、RACE 搜索、APEX 效用与覆盖层合并
//!
//! 复用引擎 `OverlayConfig` / `parse_with_overlay`：默认层字段齐全、未知键严格报错；
//! 覆盖层同构、字段全 `Option`，缺席段沿用默认层。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use umaai::config::{OverlayConfig, parse_with_overlay};

/// 剧本配置文件名
pub const UAF_CONFIG_FILE: &str = "uaf_config.toml";

const TRAIN_INDEX_MAX: usize = 4;

/// 搜索分配方案（UAF 锁定 `race` 为生产默认）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchSchemeKind {
    /// CRN 配对显著性淘汰（生产默认）
    Race,
}

/// 训练员配置段
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainerConfig {
    /// S1/S2 占位训练顺序（S7 手写策略落地后可移除）
    pub sample_order: Vec<usize>,
    /// 是否加载 `data/distilled_apex.toml` 动作残差蒸馏头
    pub use_distilled: bool,
}

/// APEX 指数效用配置段
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApexConfig {
    /// 是否启用 APEX 指数效用排序
    pub enabled: bool,
    /// 温度参数 T（必须 > 0；Phase 4 按 UAF 分布标定）
    pub temperature: f64,
    /// 参考基准分 R_ref
    pub ref_score: f64,
}

/// 搜索配置段
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchScopeConfig {
    /// 分配方案
    pub scheme: SearchSchemeKind,
    /// 单候选最大 rollout 预算
    pub search_n: usize,
    /// 合法动作数超过此阈值时启用两阶段 CRN 粗筛
    pub coarse_threshold: usize,
    /// 两阶段粗筛每候选样本数
    pub coarse_n: usize,
    /// 两阶段粗筛保留进入精筛的候选上限
    pub coarse_keep: usize,
    /// APEX 效用配置
    pub apex: ApexConfig,
}

/// UAF 剧本总配置
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafConfig {
    /// 训练员配置
    pub trainer: TrainerConfig,
    /// 搜索配置
    pub search: SearchScopeConfig,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainerConfigOverlay {
    sample_order: Option<Vec<usize>>,
    use_distilled: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApexConfigOverlay {
    enabled: Option<bool>,
    temperature: Option<f64>,
    ref_score: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchScopeConfigOverlay {
    scheme: Option<SearchSchemeKind>,
    search_n: Option<usize>,
    coarse_threshold: Option<usize>,
    coarse_n: Option<usize>,
    coarse_keep: Option<usize>,
    apex: Option<ApexConfigOverlay>,
}

/// 覆盖层：与默认层同构、字段全 `Option`
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafConfigOverlay {
    trainer: Option<TrainerConfigOverlay>,
    search: Option<SearchScopeConfigOverlay>,
}

impl OverlayConfig for UafConfig {
    type Overlay = UafConfigOverlay;

    fn apply_overlay(&mut self, overlay: Self::Overlay) {
        if let Some(t) = overlay.trainer {
            if let Some(order) = t.sample_order {
                self.trainer.sample_order = order;
            }
            if let Some(use_distilled) = t.use_distilled {
                self.trainer.use_distilled = use_distilled;
            }
        }
        if let Some(s) = overlay.search {
            if let Some(scheme) = s.scheme {
                self.search.scheme = scheme;
            }
            if let Some(n) = s.search_n {
                self.search.search_n = n;
            }
            if let Some(th) = s.coarse_threshold {
                self.search.coarse_threshold = th;
            }
            if let Some(cn) = s.coarse_n {
                self.search.coarse_n = cn;
            }
            if let Some(ck) = s.coarse_keep {
                self.search.coarse_keep = ck;
            }
            if let Some(a) = s.apex {
                if let Some(enabled) = a.enabled {
                    self.search.apex.enabled = enabled;
                }
                if let Some(temp) = a.temperature {
                    self.search.apex.temperature = temp;
                }
                if let Some(ref_score) = a.ref_score {
                    self.search.apex.ref_score = ref_score;
                }
            }
        }
    }

    fn validate(&self) -> Result<()> {
        UafConfig::validate(self)
    }
}

impl UafConfig {
    /// 解析 TOML 文本（默认层 + 可选覆盖层）
    pub fn parse(base_toml: &str, overlay_toml: Option<&str>) -> Result<Self> {
        parse_with_overlay(base_toml, overlay_toml)
    }

    /// 载入：默认层文件 + 显式指定的覆盖层文件
    pub fn load(base: impl AsRef<Path>, overlay: Option<&Path>) -> Result<Self> {
        let base = base.as_ref();
        let base_text = std::fs::read_to_string(base)
            .with_context(|| format!("读取剧本配置失败: {}", base.display()))?;
        let overlay_text = match overlay {
            Some(path) => Some(
                std::fs::read_to_string(path)
                    .with_context(|| format!("读取剧本覆盖配置失败: {}", path.display()))?,
            ),
            None => None,
        };
        Self::parse(&base_text, overlay_text.as_deref())
            .with_context(|| format!("剧本配置来源: {}", base.display()))
    }

    /// 载入：默认层 + 约定覆盖层（`<dir>/uaf_config.toml`，存在才合并）
    pub fn load_with_overlay_file(
        base_dir: impl AsRef<Path>,
        dir: impl AsRef<Path>,
    ) -> Result<Self> {
        let overlay = dir.as_ref().join(UAF_CONFIG_FILE);
        let overlay = overlay.exists().then_some(overlay);
        Self::load(base_dir.as_ref().join(UAF_CONFIG_FILE), overlay.as_deref())
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.trainer.sample_order.is_empty(),
            "trainer.sample_order 不能为空"
        );
        for &index in &self.trainer.sample_order {
            ensure!(
                index <= TRAIN_INDEX_MAX,
                "trainer.sample_order 下标越界: {index}（应为 0-{TRAIN_INDEX_MAX}）"
            );
        }
        ensure!(self.search.coarse_n > 0, "search.coarse_n 必须 > 0");
        ensure!(self.search.coarse_keep >= 2, "search.coarse_keep 必须 >= 2");
        ensure!(
            self.search.apex.temperature.is_finite() && self.search.apex.temperature > 0.0,
            "search.apex.temperature 必须为有限正数"
        );
        ensure!(
            self.search.apex.ref_score.is_finite(),
            "search.apex.ref_score 必须为有限数"
        );
        Ok(())
    }
}

impl Default for UafConfig {
    fn default() -> Self {
        Self {
            trainer: TrainerConfig {
                sample_order: vec![0, 1, 2, 3, 4],
                use_distilled: false,
            },
            search: SearchScopeConfig {
                scheme: SearchSchemeKind::Race,
                search_n: 8192,
                coarse_threshold: 20,
                coarse_n: 48,
                coarse_keep: 14,
                apex: ApexConfig {
                    enabled: true,
                    temperature: 2500.0,
                    ref_score: 45000.0,
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing;

    #[test]
    fn load_repo_config_ok() -> Result<()> {
        let cfg = UafConfig::load(testing::data_dir().join(UAF_CONFIG_FILE), None)?;
        assert_eq!(cfg, UafConfig::default());
        Ok(())
    }

    #[test]
    fn overlay_overrides_apex_and_search() -> Result<()> {
        let base = std::fs::read_to_string(testing::data_dir().join(UAF_CONFIG_FILE))?;
        let overlay = "[search]\nsearch_n = 1024\n[search.apex]\ntemperature = 1800.0\n";
        let cfg = UafConfig::parse(&base, Some(overlay))?;
        assert_eq!(cfg.search.search_n, 1024);
        assert_eq!(cfg.search.apex.temperature, 1800.0);
        assert!(cfg.search.apex.enabled);
        Ok(())
    }

    #[test]
    fn unknown_key_rejected() {
        let base =
            std::fs::read_to_string(testing::data_dir().join(UAF_CONFIG_FILE)).expect("读取配置");
        assert!(UafConfig::parse(&base, Some("[search]\nunknown = 1\n")).is_err());
    }
}
