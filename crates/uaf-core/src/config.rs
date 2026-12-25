//! UAF 剧本配置段（`uaf_config.toml`）：训练员、RACE 搜索、APEX 效用、技能池凹函数与动态价值权重
//!
//! 复用引擎 `OverlayConfig` / `parse_with_overlay`：默认层字段齐全、未知键严格报错；
//! 覆盖层同构、字段全 `Option`，缺席段沿用默认层。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use umaai::config::{OverlayConfig, parse_with_overlay};

/// 剧本配置文件名
pub const UAF_CONFIG_FILE: &str = "uaf_config.toml";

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
    /// 是否加载 `data/distilled_apex.toml` 动作残差蒸馏头
    pub use_distilled: bool,
}

/// APEX 指数效用配置段
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApexConfig {
    /// 是否启用 APEX 指数效用排序
    pub enabled: bool,
    /// 温度参数 T（必须 > 0）
    pub temperature: f64,
    /// 参考基准分 R_ref（按 UAF 终局分分布标定）
    pub ref_score: f64,
    /// Kish 有效样本比例（ESS / N）告警下限（0.0..=1.0）
    pub min_ess_ratio: f64,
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
    /// 两阶段粗筛前的策略先验预剪上限（0 = 关闭预剪，全量进入粗筛；必保送 `policy_argmax`）
    pub coarse_prefilter: usize,
    /// 两阶段粗筛每候选样本数
    pub coarse_n: usize,
    /// 两阶段粗筛保留进入精筛的候选上限
    pub coarse_keep: usize,
    /// 中选动作独立无偏重评样本数（0 = 关闭）
    pub unbiased_eval_n: usize,
    /// APEX 效用配置
    pub apex: ApexConfig,
}

/// 技能池两段凹函数估值配置段
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillEvalConfig {
    /// 是否启用技能池两段凹函数估值（关闭时回退线性 `uma.calc_score()`）
    pub enabled: bool,
    /// 缺失 `cardSkillPool.json` 时的技能池总技能数先验回退
    pub pool_skill_count: f64,
    /// 缺失 `cardSkillPool.json` 时的技能池未打折基础总消耗先验回退（PT）
    pub pool_base_cost: f64,
    /// 继承新增技能数先验
    pub inherit_skill_count: f64,
    /// 每次继承期望新增白因子折扣等级（两次继承合计 ×2，与 `inherit_skill_count` 分子分母对齐）
    pub inherit_hint_per_wave: f64,
    /// 第三年继承后固定尾部新增技能数估计
    pub post_inherit_fixed_tail: f64,
    /// 缺失卡技能数去重系数
    pub fallback_card_dedup_ratio: f64,
    /// 未知技能默认未打折基础消耗（PT）
    pub fallback_base_cost: f64,
    /// 拐点占有效容量上限的比例 `C_knee / C_max`
    pub knee_ratio: f64,
    /// 低 PT 有效区基础斜率
    pub k_hi: f64,
    /// 高 PT 递减区基础斜率
    pub k_lo: f64,
    /// 超过 `C_max` 后的溢出护栏斜率
    pub tail_slope: f64,
    /// 有效区 PT 偏好倍率（绝不放大溢出区）
    pub pt_favor_rate: f64,
}

/// 手写启发式动态价值权重缩放配置段（支持按卡组覆写与自动化扫参）
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueWeightsConfig {
    /// 五维属性价值倍率
    pub status_scale: f64,
    /// 技能点边际价值倍率
    pub pt_scale: f64,
    /// 竞技等级成长基础倍率
    pub level_scale: f64,
    /// 运动会胜线缺口追赶倍率
    pub competition_urgency_scale: f64,
    /// 50 级 Buff 跨档推进倍率
    pub buff_tier_scale: f64,
    /// 羁绊 / 凉花 / 理事长 / 记者社交价值倍率
    pub social_scale: f64,
    /// 红点 Hint 价值倍率
    pub hint_scale: f64,
    /// 体力消耗成本倍率
    pub vital_cost_scale: f64,
    /// 训练失败惩罚倍率
    pub fail_penalty_scale: f64,
    /// 相谈机会成本倍率
    pub xiangtan_cost_scale: f64,
    /// 凉花出行全 15 项等级红利倍率
    pub ryoka_outgoing_scale: f64,
}

/// UAF 剧本总配置
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafConfig {
    /// 训练员配置
    pub trainer: TrainerConfig,
    /// 搜索配置
    pub search: SearchScopeConfig,
    /// 技能池凹函数估值配置
    pub skill_eval: SkillEvalConfig,
    /// 启发式动态价值权重配置
    pub value: ValueWeightsConfig,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainerConfigOverlay {
    use_distilled: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApexConfigOverlay {
    enabled: Option<bool>,
    temperature: Option<f64>,
    ref_score: Option<f64>,
    min_ess_ratio: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchScopeConfigOverlay {
    scheme: Option<SearchSchemeKind>,
    search_n: Option<usize>,
    coarse_threshold: Option<usize>,
    coarse_prefilter: Option<usize>,
    coarse_n: Option<usize>,
    coarse_keep: Option<usize>,
    unbiased_eval_n: Option<usize>,
    apex: Option<ApexConfigOverlay>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillEvalConfigOverlay {
    enabled: Option<bool>,
    pool_skill_count: Option<f64>,
    pool_base_cost: Option<f64>,
    inherit_skill_count: Option<f64>,
    inherit_hint_per_wave: Option<f64>,
    post_inherit_fixed_tail: Option<f64>,
    fallback_card_dedup_ratio: Option<f64>,
    fallback_base_cost: Option<f64>,
    knee_ratio: Option<f64>,
    k_hi: Option<f64>,
    k_lo: Option<f64>,
    tail_slope: Option<f64>,
    pt_favor_rate: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueWeightsConfigOverlay {
    status_scale: Option<f64>,
    pt_scale: Option<f64>,
    level_scale: Option<f64>,
    competition_urgency_scale: Option<f64>,
    buff_tier_scale: Option<f64>,
    social_scale: Option<f64>,
    hint_scale: Option<f64>,
    vital_cost_scale: Option<f64>,
    fail_penalty_scale: Option<f64>,
    xiangtan_cost_scale: Option<f64>,
    ryoka_outgoing_scale: Option<f64>,
}

/// 覆盖层：与默认层同构、字段全 `Option`
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafConfigOverlay {
    trainer: Option<TrainerConfigOverlay>,
    search: Option<SearchScopeConfigOverlay>,
    skill_eval: Option<SkillEvalConfigOverlay>,
    value: Option<ValueWeightsConfigOverlay>,
}

impl OverlayConfig for UafConfig {
    type Overlay = UafConfigOverlay;

    fn apply_overlay(&mut self, overlay: Self::Overlay) {
        if let Some(t) = overlay.trainer
            && let Some(use_distilled) = t.use_distilled
        {
            self.trainer.use_distilled = use_distilled;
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
            if let Some(pf) = s.coarse_prefilter {
                self.search.coarse_prefilter = pf;
            }
            if let Some(cn) = s.coarse_n {
                self.search.coarse_n = cn;
            }
            if let Some(ck) = s.coarse_keep {
                self.search.coarse_keep = ck;
            }
            if let Some(ue) = s.unbiased_eval_n {
                self.search.unbiased_eval_n = ue;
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
                if let Some(min_ess) = a.min_ess_ratio {
                    self.search.apex.min_ess_ratio = min_ess;
                }
            }
        }
        if let Some(se) = overlay.skill_eval {
            if let Some(v) = se.enabled {
                self.skill_eval.enabled = v;
            }
            if let Some(v) = se.pool_skill_count {
                self.skill_eval.pool_skill_count = v;
            }
            if let Some(v) = se.pool_base_cost {
                self.skill_eval.pool_base_cost = v;
            }
            if let Some(v) = se.inherit_skill_count {
                self.skill_eval.inherit_skill_count = v;
            }
            if let Some(v) = se.inherit_hint_per_wave {
                self.skill_eval.inherit_hint_per_wave = v;
            }
            if let Some(v) = se.post_inherit_fixed_tail {
                self.skill_eval.post_inherit_fixed_tail = v;
            }
            if let Some(v) = se.fallback_card_dedup_ratio {
                self.skill_eval.fallback_card_dedup_ratio = v;
            }
            if let Some(v) = se.fallback_base_cost {
                self.skill_eval.fallback_base_cost = v;
            }
            if let Some(v) = se.knee_ratio {
                self.skill_eval.knee_ratio = v;
            }
            if let Some(v) = se.k_hi {
                self.skill_eval.k_hi = v;
            }
            if let Some(v) = se.k_lo {
                self.skill_eval.k_lo = v;
            }
            if let Some(v) = se.tail_slope {
                self.skill_eval.tail_slope = v;
            }
            if let Some(v) = se.pt_favor_rate {
                self.skill_eval.pt_favor_rate = v;
            }
        }
        if let Some(w) = overlay.value {
            if let Some(v) = w.status_scale {
                self.value.status_scale = v;
            }
            if let Some(v) = w.pt_scale {
                self.value.pt_scale = v;
            }
            if let Some(v) = w.level_scale {
                self.value.level_scale = v;
            }
            if let Some(v) = w.competition_urgency_scale {
                self.value.competition_urgency_scale = v;
            }
            if let Some(v) = w.buff_tier_scale {
                self.value.buff_tier_scale = v;
            }
            if let Some(v) = w.social_scale {
                self.value.social_scale = v;
            }
            if let Some(v) = w.hint_scale {
                self.value.hint_scale = v;
            }
            if let Some(v) = w.vital_cost_scale {
                self.value.vital_cost_scale = v;
            }
            if let Some(v) = w.fail_penalty_scale {
                self.value.fail_penalty_scale = v;
            }
            if let Some(v) = w.xiangtan_cost_scale {
                self.value.xiangtan_cost_scale = v;
            }
            if let Some(v) = w.ryoka_outgoing_scale {
                self.value.ryoka_outgoing_scale = v;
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
        ensure!(
            self.search.apex.min_ess_ratio.is_finite()
                && self.search.apex.min_ess_ratio > 0.0
                && self.search.apex.min_ess_ratio <= 1.0,
            "search.apex.min_ess_ratio 必须在 (0, 1] 内"
        );
        let se = &self.skill_eval;
        ensure!(
            se.pool_skill_count.is_finite() && se.pool_skill_count > 0.0,
            "skill_eval.pool_skill_count 必须 > 0"
        );
        ensure!(
            se.pool_base_cost.is_finite() && se.pool_base_cost > 0.0,
            "skill_eval.pool_base_cost 必须 > 0"
        );
        ensure!(
            se.inherit_hint_per_wave.is_finite() && se.inherit_hint_per_wave >= 0.0,
            "skill_eval.inherit_hint_per_wave 必须为有限非负数"
        );
        ensure!(
            se.knee_ratio.is_finite() && se.knee_ratio > 0.0 && se.knee_ratio < 1.0,
            "skill_eval.knee_ratio 必须在 (0, 1) 内"
        );
        ensure!(
            se.k_hi.is_finite() && se.k_hi >= 0.0 && se.k_lo.is_finite() && se.k_lo >= 0.0,
            "skill_eval.k_hi/k_lo 必须非负"
        );
        ensure!(
            se.tail_slope.is_finite()
                && se.tail_slope >= 0.0
                && se.pt_favor_rate.is_finite()
                && se.pt_favor_rate > 0.0,
            "skill_eval.tail_slope 必须非负且 pt_favor_rate > 0"
        );
        let w = &self.value;
        for (name, val) in [
            ("status_scale", w.status_scale),
            ("pt_scale", w.pt_scale),
            ("level_scale", w.level_scale),
            ("competition_urgency_scale", w.competition_urgency_scale),
            ("buff_tier_scale", w.buff_tier_scale),
            ("social_scale", w.social_scale),
            ("hint_scale", w.hint_scale),
            ("vital_cost_scale", w.vital_cost_scale),
            ("fail_penalty_scale", w.fail_penalty_scale),
            ("xiangtan_cost_scale", w.xiangtan_cost_scale),
            ("ryoka_outgoing_scale", w.ryoka_outgoing_scale),
        ] {
            ensure!(
                val.is_finite() && val >= 0.0,
                "value.{name} 必须为有限非负数"
            );
        }
        Ok(())
    }
}

impl Default for SkillEvalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pool_skill_count: 75.0,
            pool_base_cost: 12500.0,
            inherit_skill_count: 15.0,
            inherit_hint_per_wave: 12.0,
            post_inherit_fixed_tail: 7.0,
            fallback_card_dedup_ratio: 0.85,
            fallback_base_cost: 165.0,
            knee_ratio: 0.33,
            k_hi: 1.77,
            k_lo: 1.28,
            tail_slope: 0.10,
            pt_favor_rate: 1.0,
        }
    }
}

impl Default for ValueWeightsConfig {
    fn default() -> Self {
        Self {
            status_scale: 0.32,
            pt_scale: 0.50,
            level_scale: 1.00,
            competition_urgency_scale: 0.44,
            buff_tier_scale: 0.35,
            social_scale: 1.04,
            hint_scale: 1.00,
            vital_cost_scale: 1.20,
            fail_penalty_scale: 1.92,
            xiangtan_cost_scale: 1.70,
            ryoka_outgoing_scale: 0.20,
        }
    }
}

impl Default for UafConfig {
    fn default() -> Self {
        Self {
            trainer: TrainerConfig {
                use_distilled: true,
            },
            search: SearchScopeConfig {
                scheme: SearchSchemeKind::Race,
                search_n: 8192,
                coarse_threshold: 10,
                coarse_prefilter: 16,
                coarse_n: 24,
                coarse_keep: 6,
                unbiased_eval_n: 0,
                apex: ApexConfig {
                    enabled: true,
                    temperature: 1500.0,
                    ref_score: 38500.0,
                    min_ess_ratio: 0.15,
                },
            },
            skill_eval: SkillEvalConfig::default(),
            value: ValueWeightsConfig::default(),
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
    fn overlay_overrides_apex_skill_eval_and_value() -> Result<()> {
        let base = std::fs::read_to_string(testing::data_dir().join(UAF_CONFIG_FILE))?;
        let overlay = "[search]\nsearch_n = 1024\n[search.apex]\ntemperature = 1800.0\n[skill_eval]\npt_favor_rate = 1.15\n[value]\nlevel_scale = 1.25\n";
        let cfg = UafConfig::parse(&base, Some(overlay))?;
        assert_eq!(cfg.search.search_n, 1024);
        assert_eq!(cfg.search.apex.temperature, 1800.0);
        assert_eq!(cfg.skill_eval.pt_favor_rate, 1.15);
        assert_eq!(cfg.value.level_scale, 1.25);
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
