//! UAF 终局 PT 与技能池两段凹函数估值模块（支持 `cardSkillPool.json` 离线卡组先验与在线 `skillHints` 快照）
//!
//! UAF 存在黄 Buff 全员红点（高频 Hint）与五届运动会大量 PT 奖励，后期极易出现技能池饱和或 PT 边际收益递减。
//! 本模块对齐 `umaai-matsuri` 架构：
//! - **离线模式**：由 `data/cardSkillPool.json` 按 `(uma_id, deck)` 去重构造先验 [`DeckPoolPrior`]；
//!   缺失 `cardSkillPool.json` 时自动回退到 `uaf_config.toml` 的静态先验 `pool_skill_count` / `pool_base_cost`。
//! - **在线模式**：由真机帧 `skillHints` 构造实测快照 [`OnlineSkillSnapshot`]，按剩余回合推进尾部估计。
//! - **两段凹函数 + 溢出护栏**：`P <= C_knee` 斜率 `k_hi * mult`，`C_knee < P <= C_max` 斜率 `k_lo * mult`，
//!   `P > C_max` 溢出段按 `tail_slope` 计入独立分量，绝不吃 `pt_favor_rate` 放大。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use umaai_core::UmaFlags;
use umasim::game::{Game, Uma};

use crate::config::SkillEvalConfig;
use crate::game::UafGame;

/// 静态技能池文件名（放在宿主注入的数据根下，存在即自动载入）
pub const CARD_SKILL_POOL_FILE: &str = "cardSkillPool.json";

/// UAF 剧本 ID（查询 `scenarioFixedSkills` 用）
const UAF_SCENARIO_ID: u32 = 7;
/// 支持的技能池资产 schema 版本
const EXPECTED_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SkillEntry {
    base_cost: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct SupportCardSkillSet {
    hint_skills: Vec<u32>,
    event_skills: Vec<u32>,
}

/// 静态技能池资产（反序列化自 `data/cardSkillPool.json`）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CardSkillPool {
    schema_version: u32,
    skills: BTreeMap<u32, SkillEntry>,
    support_cards: BTreeMap<u32, SupportCardSkillSet>,
    uma_fixed_skills: BTreeMap<u32, Vec<u32>>,
    scenario_fixed_skills: BTreeMap<u32, Vec<u32>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawCardSkillPool {
    schema_version: u32,
    #[serde(default)]
    skills: BTreeMap<String, RawSkillEntry>,
    #[serde(default)]
    support_cards: BTreeMap<String, RawSupportCardSkillSet>,
    #[serde(default)]
    uma_fixed_skills: BTreeMap<String, Vec<u32>>,
    #[serde(default)]
    scenario_fixed_skills: BTreeMap<String, Vec<u32>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSkillEntry {
    base_cost: i32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSupportCardSkillSet {
    #[serde(default)]
    hint_skills: Vec<u32>,
    #[serde(default)]
    event_skills: Vec<u32>,
}

/// 离线卡组技能池先验（建局时算一次，rollout 零分配拷贝）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeckPoolPrior {
    /// 编成内去重技能总数估计
    pub n_deck: f64,
    /// 技能池平均未打折基础消耗（PT）
    pub avg_base_cost: f64,
}

/// 在线帧实测技能池快照（还原时由帧 `skillHints` 算一次，rollout 零分配拷贝）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineSkillSnapshot {
    /// 观测到该快照的回合（0 基）
    pub observed_turn: i32,
    /// 帧内观测到的技能条目数
    pub observed_n: f64,
    /// 帧内观测到的技能基础消耗总和（PT）
    pub observed_base_cost_sum: f64,
    /// 帧内观测到的技能折扣等级总和
    pub observed_hints: f64,
    /// 观测帧时刻 `uma.total_hints` 基线（后续 rollout 增量据此推算）
    pub baseline_total_hints: i32,
}

#[inline]
fn normalize_card_id(id: u32) -> u32 {
    if id >= 100_000 { id / 10 } else { id }
}

fn parse_u32_map<Raw, V>(
    section: &str,
    raw: BTreeMap<String, Raw>,
    mut convert: impl FnMut(Raw) -> V,
) -> Result<BTreeMap<u32, V>> {
    let mut out = BTreeMap::new();
    for (key, value) in raw {
        let id = key
            .parse::<u32>()
            .with_context(|| format!("cardSkillPool.{section} 键无法解析为 u32: {key:?}"))?;
        out.insert(id, convert(value));
    }
    Ok(out)
}

impl CardSkillPool {
    /// 构造空技能池（未加载 `cardSkillPool.json` 时使用）
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// 从指定路径读取并解析 `cardSkillPool.json`
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("读取技能池资产失败: {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("技能池资产来源: {}", path.display()))
    }

    /// 解析 `cardSkillPool.json` 文本并校验 schema 版本
    pub fn parse(text: &str) -> Result<Self> {
        let raw: RawCardSkillPool =
            serde_json::from_str(text).context("解析 cardSkillPool.json 失败")?;
        ensure!(
            raw.schema_version == EXPECTED_SCHEMA_VERSION,
            "cardSkillPool.json schemaVersion 应为 {EXPECTED_SCHEMA_VERSION}，实际 {}",
            raw.schema_version
        );
        let skills = parse_u32_map("skills", raw.skills, |s| SkillEntry {
            base_cost: s.base_cost,
        })?;
        let support_cards =
            parse_u32_map("supportCards", raw.support_cards, |c| SupportCardSkillSet {
                hint_skills: c.hint_skills,
                event_skills: c.event_skills,
            })?;
        let uma_fixed_skills = parse_u32_map("umaFixedSkills", raw.uma_fixed_skills, |v| v)?;
        let scenario_fixed_skills =
            parse_u32_map("scenarioFixedSkills", raw.scenario_fixed_skills, |v| v)?;
        Ok(Self {
            schema_version: raw.schema_version,
            skills,
            support_cards,
            uma_fixed_skills,
            scenario_fixed_skills,
        })
    }

    /// 技能池是否为空
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// 查询单张支援卡的灵感技能池条目数（自动将 6 位 ID 归一至 5 位基础卡 ID）
    #[must_use]
    pub fn card_hint_skill_count(&self, card_id: u32) -> Option<i32> {
        let card = self.support_cards.get(&normalize_card_id(card_id))?;
        i32::try_from(card.hint_skills.len()).ok()
    }

    /// 按育成马娘与编成支援卡构造离线技能池先验 [`DeckPoolPrior`]
    #[must_use]
    pub fn build_deck_prior(
        &self,
        uma_id: u32,
        card_ids: &[u32],
        params: &SkillEvalConfig,
    ) -> Option<DeckPoolPrior> {
        if self.is_empty() {
            return None;
        }
        let mut known_skills = BTreeSet::new();
        if let Some(uma_skills) = self.uma_fixed_skills.get(&uma_id) {
            known_skills.extend(uma_skills.iter().copied());
        }
        if let Some(scen_skills) = self.scenario_fixed_skills.get(&UAF_SCENARIO_ID) {
            known_skills.extend(scen_skills.iter().copied());
        }
        let mut fallback_n = 0.0_f64;
        for &raw_id in card_ids {
            let card_id = normalize_card_id(raw_id);
            if let Some(card) = self.support_cards.get(&card_id) {
                known_skills.extend(card.hint_skills.iter().copied());
                known_skills.extend(card.event_skills.iter().copied());
            } else {
                // 缺失卡按每卡约 10 技能 × 去重系数兜底
                fallback_n += 10.0 * params.fallback_card_dedup_ratio;
            }
        }
        let known_cost_sum: f64 = known_skills
            .iter()
            .map(|sid| {
                self.skills
                    .get(sid)
                    .map_or(params.fallback_base_cost, |s| f64::from(s.base_cost))
            })
            .sum();
        let n_deck = known_skills.len() as f64 + fallback_n;
        if n_deck <= 0.0 {
            return None;
        }
        let avg_base_cost = (known_cost_sum + fallback_n * params.fallback_base_cost) / n_deck;
        Some(DeckPoolPrior {
            n_deck,
            avg_base_cost,
        })
    }

    /// 由在线帧 `skillHints` 构造实测技能池快照 [`OnlineSkillSnapshot`]
    #[must_use]
    pub fn snapshot_from_hints(
        &self,
        turn: i32,
        skill_hints: &BTreeMap<u32, i32>,
        baseline_total_hints: i32,
        fallback_base_cost: f64,
    ) -> OnlineSkillSnapshot {
        let observed_n = skill_hints.len() as f64;
        let mut observed_hints = 0.0_f64;
        let mut observed_base_cost_sum = 0.0_f64;
        for (&skill_id, &level) in skill_hints {
            observed_hints += f64::from(level.max(0));
            observed_base_cost_sum += self
                .skills
                .get(&skill_id)
                .map_or(fallback_base_cost, |s| f64::from(s.base_cost));
        }
        OnlineSkillSnapshot {
            observed_turn: turn,
            observed_n,
            observed_base_cost_sum,
            observed_hints,
            baseline_total_hints,
        }
    }
}

/// 推算终局技能池规模与总折扣等级：返回 `(n_end, total_base_cost, total_hints_est)`
#[must_use]
pub fn resolve_terminal_pool(
    prior: Option<DeckPoolPrior>,
    snapshot: Option<OnlineSkillSnapshot>,
    current_total_hints: i32,
    params: &SkillEvalConfig,
) -> (f64, f64, f64) {
    let effective_prior = prior.unwrap_or(DeckPoolPrior {
        n_deck: (params.pool_skill_count - params.inherit_skill_count).max(1.0),
        avg_base_cost: params.pool_base_cost / params.pool_skill_count.max(1.0),
    });
    let Some(snap) = snapshot else {
        if let Some(p) = prior {
            let n_end = (p.n_deck + params.inherit_skill_count).max(1.0);
            return (
                n_end,
                n_end * p.avg_base_cost,
                f64::from(current_total_hints.max(0)),
            );
        }
        return (
            params.pool_skill_count.max(1.0),
            params.pool_base_cost.max(1.0),
            f64::from(current_total_hints.max(0)),
        );
    };
    let delta_h = f64::from((current_total_hints - snap.baseline_total_hints).max(0));
    let total_hints_est = snap.observed_hints + delta_h;
    if snap.observed_turn >= 54 {
        let rem_turns = f64::from((77 - snap.observed_turn).clamp(0, 23));
        let tail = params.post_inherit_fixed_tail * rem_turns / 23.0;
        let n_end = (snap.observed_n + tail).max(1.0);
        let total_base_cost = snap.observed_base_cost_sum + tail * effective_prior.avg_base_cost;
        (n_end, total_base_cost, total_hints_est)
    } else {
        let prior_end = effective_prior.n_deck + params.inherit_skill_count;
        let inherit_rem = if snap.observed_turn < 30 { 1.0 } else { 0.4 };
        let rem_est = params.post_inherit_fixed_tail + params.inherit_skill_count * inherit_rem;
        let n_end = (snap.observed_n + rem_est).max(prior_end).max(1.0);
        let extra_n = (n_end - snap.observed_n).max(0.0);
        let total_base_cost = snap.observed_base_cost_sum + extra_n * effective_prior.avg_base_cost;
        (n_end, total_base_cost, total_hints_est)
    }
}

/// 读取马娘状态里的「切」折扣率：切者 `0.10`、小切 `0.04`、无 `0.0`（切者优先于小切）
#[must_use]
pub fn qie_discount_of(flags: &UmaFlags) -> f64 {
    if flags.qiezhe {
        0.10
    } else if flags.xiaoqie {
        0.04
    } else {
        0.0
    }
}

#[inline]
fn pool_curve_params(
    n_end: f64,
    total_base_cost: f64,
    total_hints: f64,
    qie_discount: f64,
    cfg: &SkillEvalConfig,
) -> (f64, f64, f64) {
    let n = n_end.max(1.0);
    let h_bar = (total_hints / n).clamp(0.0, 5.0);
    let q = qie_discount.clamp(0.0, 0.50);
    let f0 = 1.0 / (1.0 - q);
    let f5 = 1.0 / (0.60 - q);
    let mult = f0 + (f5 - f0) * (h_bar / 5.0);
    let c_max = (total_base_cost / mult).max(0.0);
    let c_knee = cfg.knee_ratio * c_max;
    (mult, c_max, c_knee)
}

/// 计算纯技能点两段凹函数估值分量 `(effective_score, overflow_score)`
#[must_use]
pub fn eval_skill_score_parts(
    pure_pt: f64,
    n_end: f64,
    total_base_cost: f64,
    total_hints: f64,
    qie_discount: f64,
    cfg: &SkillEvalConfig,
) -> (f64, f64) {
    let p = pure_pt.max(0.0);
    let (mult, c_max, c_knee) =
        pool_curve_params(n_end, total_base_cost, total_hints, qie_discount, cfg);
    let m1 = cfg.k_hi * mult;
    let m2 = cfg.k_lo * mult;
    if p <= c_knee {
        (p * m1, 0.0)
    } else if p <= c_max {
        (c_knee * m1 + (p - c_knee) * m2, 0.0)
    } else {
        (
            c_knee * m1 + (c_max - c_knee) * m2,
            (p - c_max) * cfg.tail_slope,
        )
    }
}

/// 当前局面的技能点边际价值（自动使用动态卡组先验 / 在线 `skillHints` 快照）
#[must_use]
pub fn marginal_pt_weight_for_game(game: &UafGame, cfg: &SkillEvalConfig) -> f64 {
    let uma = game.uma();
    if !cfg.enabled {
        return if uma.flags.qiezhe { 2.2 } else { 2.0 };
    }
    let (n_end, total_base_cost, total_hints) = resolve_terminal_pool(
        game.uaf.skill_pool_prior,
        game.uaf.online_skill_snapshot,
        uma.total_hints,
        cfg,
    );
    let q = qie_discount_of(&uma.flags);
    let (mult, c_max, c_knee) = pool_curve_params(n_end, total_base_cost, total_hints, q, cfg);
    let p = f64::from(uma.skill_pt.max(0));
    if p <= c_knee {
        cfg.k_hi * mult * cfg.pt_favor_rate
    } else if p <= c_max {
        cfg.k_lo * mult * cfg.pt_favor_rate
    } else {
        cfg.tail_slope
    }
}

/// 兼容接口：仅基于 `Uma` 与静态配置计算技能点边际价值
#[must_use]
pub fn marginal_pt_weight(uma: &Uma, cfg: &SkillEvalConfig) -> f64 {
    if !cfg.enabled {
        return if uma.flags.qiezhe { 2.2 } else { 2.0 };
    }
    let q = qie_discount_of(&uma.flags);
    let (mult, c_max, c_knee) = pool_curve_params(
        cfg.pool_skill_count,
        cfg.pool_base_cost,
        f64::from(uma.total_hints.max(0)),
        q,
        cfg,
    );
    let p = f64::from(uma.skill_pt.max(0));
    if p <= c_knee {
        cfg.k_hi * mult * cfg.pt_favor_rate
    } else if p <= c_max {
        cfg.k_lo * mult * cfg.pt_favor_rate
    } else {
        cfg.tail_slope
    }
}

/// 计算当前局面纯真实技能点在动态技能池两段凹模型下的 `(effective_score, overflow_score)`
#[must_use]
pub fn eval_game_skill_parts(game: &UafGame, cfg: &SkillEvalConfig) -> (f64, f64) {
    let uma = game.uma();
    let pure_pt = f64::from(uma.skill_pt.max(0));
    let (n_end, total_base_cost, total_hints) = resolve_terminal_pool(
        game.uaf.skill_pool_prior,
        game.uaf.online_skill_snapshot,
        uma.total_hints,
        cfg,
    );
    let q = qie_discount_of(&uma.flags);
    eval_skill_score_parts(pure_pt, n_end, total_base_cost, total_hints, q, cfg)
}

/// 计算终局综合评分：`skill_eval.enabled == true` 时按动态技能池两段凹函数替换线性 PT 项
pub fn terminal_score(game: &UafGame, cfg: &SkillEvalConfig) -> Result<f64> {
    let parts = game.uma().score_parts()?;
    if !cfg.enabled {
        return Ok(f64::from(parts.total()));
    }
    let five_sum: i32 = parts.five_status.iter().sum();
    let (eff, ov) = eval_game_skill_parts(game, cfg);
    Ok(f64::from(five_sum + parts.skill) + eff * cfg.pt_favor_rate + ov)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qie_discount_priority_and_values() {
        assert_eq!(qie_discount_of(&UmaFlags::default()), 0.0);
        assert_eq!(
            qie_discount_of(&UmaFlags {
                xiaoqie: true,
                ..Default::default()
            }),
            0.04
        );
        assert_eq!(
            qie_discount_of(&UmaFlags {
                qiezhe: true,
                xiaoqie: true,
                ..Default::default()
            }),
            0.10
        );
    }

    #[test]
    fn concave_curve_bends_down_and_guards_overflow() {
        let cfg = SkillEvalConfig {
            pt_favor_rate: 3.0,
            ..SkillEvalConfig::default()
        };
        let (eff_lo, ov_lo) = eval_skill_score_parts(2_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);
        let (eff_mid, ov_mid) = eval_skill_score_parts(8_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);
        let (eff_hi, ov_hi) = eval_skill_score_parts(15_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);
        let (eff_hi2, ov_hi2) = eval_skill_score_parts(16_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);

        assert_eq!(ov_lo, 0.0);
        assert_eq!(ov_mid, 0.0);
        assert!(eff_mid > eff_lo);
        assert_eq!(eff_hi, eff_hi2, "超过 C_max 后有效区得分饱和");
        let ov_slope = ((eff_hi2 * cfg.pt_favor_rate + ov_hi2)
            - (eff_hi * cfg.pt_favor_rate + ov_hi))
            / 1000.0;
        assert!(
            (ov_slope - cfg.tail_slope).abs() < 1e-9,
            "溢出区边际斜率不应被 pt_favor_rate 放大"
        );
    }

    #[test]
    fn dynamic_card_skill_pool_and_online_snapshot() -> Result<()> {
        let json = r#"{
            "schemaVersion": 1,
            "skills": {
                "1": { "groupId": 1, "rarity": 1, "baseCost": 160, "gradeValue": 217 },
                "2": { "groupId": 2, "rarity": 1, "baseCost": 200, "gradeValue": 217 },
                "3": { "groupId": 3, "rarity": 2, "baseCost": 340, "gradeValue": 508 }
            },
            "supportCards": {
                "30001": { "hintSkills": [1, 2], "eventSkills": [3] }
            },
            "umaFixedSkills": { "100101": [1] },
            "scenarioFixedSkills": { "7": [2] }
        }"#;
        let pool = CardSkillPool::parse(json)?;
        let cfg = SkillEvalConfig::default();
        let prior = pool
            .build_deck_prior(100101, &[300014], &cfg)
            .expect("应构造有效先验");
        assert!((prior.n_deck - 3.0).abs() < 1e-9);
        assert!((prior.avg_base_cost - (160.0 + 200.0 + 340.0) / 3.0).abs() < 1e-9);

        let mut hints = BTreeMap::new();
        hints.insert(1, 3);
        hints.insert(3, 2);
        let snap = pool.snapshot_from_hints(60, &hints, 5, cfg.fallback_base_cost);
        let (n_end, cost, total_h) = resolve_terminal_pool(Some(prior), Some(snap), 8, &cfg);
        assert!(n_end > 2.0);
        assert!(cost > 500.0);
        assert!((total_h - 8.0).abs() < 1e-9);
        Ok(())
    }
}
