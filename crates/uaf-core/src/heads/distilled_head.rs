//! UAF 单头纯栈动作残差蒸馏头（Distilled v4 范式，对齐 `umaai-matsuri` 物理特征）
//!
//! 叠加在手写启发式基线分 `hand_base_score` 之上的非线性动作级残差：
//! `final_score(a) = hand_base_score(a) + clamp(mlp_residual(state, cand_a, group_a), ±1500)`。
//! 局面全局特征（27 维）在单次决策内预计算一次 `h_state`，逐候选仅做 21 维乘加与动作组查表，
//! 严格 0 堆分配、常驻 L1d 缓存（总参数 `(27 + 21 + 10 + 2) × 32 + 1 = 1,921`，约 7.5 KB）。

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use umasim::game::{Game, PersonType};

use crate::config::SkillEvalConfig;
use crate::game::train::{SingleTrainPreview, TurnTrainingBase};
use crate::game::{Action, Color, RyokaKind, TrainingPreview, UafGame, UafState, Xiangtan};
use crate::skill_eval;
use crate::value::{
    TurnEvalContext, marginal_status_weight, next_competition_info, turns_until_xiangtan_reset,
};

/// APEX 冲顶蒸馏权重文件名（与 `uaf_config.toml` 同目录；缺失时安全回退 0 残差）
pub const DISTILLED_APEX_FILE: &str = "distilled_apex.toml";
/// 蒸馏权重格式版本号
pub const DISTILLED_VERSION: u32 = 4;
/// UAF 局面全局特征维度（每决策点计算 1 次）
pub const DISTILLED_STATE_DIM: usize = 27;
/// UAF 单候选动作特征维度（逐候选计算）
pub const DISTILLED_CAND_DIM: usize = 21;
/// 动作组数：`0..5` 无相谈训练、`5` 单色相谈训练、`6` 全转相谈训练、`7` 休息、`8` 出行、`9` 比赛
pub const DISTILLED_GROUPS: usize = 10;
/// 隐藏层宽度
pub const DISTILLED_HIDDEN_DIM: usize = 32;
/// 残差安全限幅（分）
pub const DISTILLED_RESIDUAL_CLAMP: f64 = 1500.0;

/// 纯栈上 `f32` MLP 动作残差头（推理零堆分配）
#[derive(Debug, Clone, PartialEq)]
pub struct DistilledPolicy {
    w_state_t: [[f32; DISTILLED_HIDDEN_DIM]; DISTILLED_STATE_DIM],
    w_cand_t: [[f32; DISTILLED_HIDDEN_DIM]; DISTILLED_CAND_DIM],
    group_bias: [[f32; DISTILLED_HIDDEN_DIM]; DISTILLED_GROUPS],
    b1: [f32; DISTILLED_HIDDEN_DIM],
    w2: [f32; DISTILLED_HIDDEN_DIM],
    b2: f32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDistilledPolicy {
    version: u32,
    hidden: usize,
    w_state: Vec<Vec<f32>>,
    w_cand: Vec<Vec<f32>>,
    group_bias: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

fn parse_matrix<const R: usize, const C: usize>(
    raw: &[Vec<f32>],
    name: &str,
) -> Result<[[f32; C]; R]> {
    ensure!(
        raw.len() == R,
        "[distilled] {name} 行数应为 {R}，实得 {}",
        raw.len()
    );
    let mut out = [[0.0_f32; C]; R];
    for (r, (dst_row, src_row)) in out.iter_mut().zip(raw.iter()).enumerate() {
        ensure!(
            src_row.len() == C,
            "[distilled] {name}[{r}] 列数应为 {C}，实得 {}",
            src_row.len()
        );
        dst_row.copy_from_slice(src_row);
    }
    Ok(out)
}

fn parse_vec<const N: usize>(raw: &[f32], name: &str) -> Result<[f32; N]> {
    ensure!(
        raw.len() == N,
        "[distilled] {name} 长度应为 {N}，实得 {}",
        raw.len()
    );
    let mut out = [0.0_f32; N];
    out.copy_from_slice(raw);
    Ok(out)
}

fn transpose_matrix<const R: usize, const C: usize>(src: &[[f32; C]; R]) -> [[f32; R]; C] {
    let mut dst = [[0.0_f32; R]; C];
    for (r, row) in src.iter().enumerate() {
        for (dst_row, &v) in dst.iter_mut().zip(row.iter()) {
            dst_row[r] = v;
        }
    }
    dst
}

impl DistilledPolicy {
    /// 构造全零权重（单元测试与默认回退用）
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            w_state_t: [[0.0; DISTILLED_HIDDEN_DIM]; DISTILLED_STATE_DIM],
            w_cand_t: [[0.0; DISTILLED_HIDDEN_DIM]; DISTILLED_CAND_DIM],
            group_bias: [[0.0; DISTILLED_HIDDEN_DIM]; DISTILLED_GROUPS],
            b1: [0.0; DISTILLED_HIDDEN_DIM],
            w2: [0.0; DISTILLED_HIDDEN_DIM],
            b2: 0.0,
        }
    }

    /// 从 TOML 文本解析并严格校验维度
    pub fn parse_toml(text: &str) -> Result<Self> {
        let raw: RawDistilledPolicy =
            toml::from_str(text).context("解析 distilled_apex.toml 失败")?;
        ensure!(
            raw.version == DISTILLED_VERSION,
            "[distilled] 版本应为 {DISTILLED_VERSION}，实得 {}",
            raw.version
        );
        ensure!(
            raw.hidden == DISTILLED_HIDDEN_DIM,
            "[distilled] hidden 应为 {DISTILLED_HIDDEN_DIM}，实得 {}",
            raw.hidden
        );
        let w_state =
            parse_matrix::<DISTILLED_HIDDEN_DIM, DISTILLED_STATE_DIM>(&raw.w_state, "w_state")?;
        let w_cand =
            parse_matrix::<DISTILLED_HIDDEN_DIM, DISTILLED_CAND_DIM>(&raw.w_cand, "w_cand")?;
        let group_bias =
            parse_matrix::<DISTILLED_GROUPS, DISTILLED_HIDDEN_DIM>(&raw.group_bias, "group_bias")?;
        let b1 = parse_vec::<DISTILLED_HIDDEN_DIM>(&raw.b1, "b1")?;
        let w2 = parse_vec::<DISTILLED_HIDDEN_DIM>(&raw.w2, "w2")?;
        Ok(Self {
            w_state_t: transpose_matrix(&w_state),
            w_cand_t: transpose_matrix(&w_cand),
            group_bias,
            b1,
            w2,
            b2: raw.b2,
        })
    }

    /// 从指定 TOML 文件路径加载并校验蒸馏权重
    pub fn load_file(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("读取蒸馏权重失败: {}", path.display()))?;
        let policy =
            Self::parse_toml(&text).with_context(|| format!("蒸馏权重来源: {}", path.display()))?;
        Ok(Arc::new(policy))
    }

    /// 从数据目录可选加载 `distilled_apex.toml`（文件不存在时返回 `Ok(None)`）
    pub fn load_optional(data_dir: impl AsRef<Path>) -> Result<Option<Arc<Self>>> {
        let path = data_dir.as_ref().join(DISTILLED_APEX_FILE);
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(Self::load_file(&path)?))
    }

    /// 状态通路是否退化（w_state 全零）：fork 严格加载防假接入用
    #[must_use]
    pub fn state_path_is_dead(&self) -> bool {
        self.w_state_t.iter().flatten().all(|&w| w == 0.0)
    }

    /// 预计算局面隐藏层贡献 `h_state = b1 + W_state * state`（每决策点调用 1 次）
    #[inline]
    #[must_use]
    pub fn precompute_state(
        &self,
        state: &[f32; DISTILLED_STATE_DIM],
    ) -> [f32; DISTILLED_HIDDEN_DIM] {
        let mut h = self.b1;
        for (i, &x) in state.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let col = &self.w_state_t[i];
            for (hj, &w) in h.iter_mut().zip(col.iter()) {
                *hj += w * x;
            }
        }
        h
    }

    /// 计算单个候选动作的限幅残差 `clamp(W2 · ReLU(h_state + group_bias[g] + W_cand * cand) + b2, ±1500)`
    #[inline]
    #[must_use]
    pub fn score_candidate(
        &self,
        h_state: &[f32; DISTILLED_HIDDEN_DIM],
        cand: &[f32; DISTILLED_CAND_DIM],
        group: usize,
    ) -> f64 {
        let mut h = *h_state;
        if let Some(gb) = self.group_bias.get(group) {
            for (hj, &g) in h.iter_mut().zip(gb.iter()) {
                *hj += g;
            }
        }
        for (i, &x) in cand.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let col = &self.w_cand_t[i];
            for (hj, &w) in h.iter_mut().zip(col.iter()) {
                *hj += w * x;
            }
        }
        let mut out = self.b2;
        for (&hj, &w) in h.iter().zip(self.w2.iter()) {
            if hj > 0.0 {
                out += hj * w;
            }
        }
        f64::from(out).clamp(-DISTILLED_RESIDUAL_CLAMP, DISTILLED_RESIDUAL_CLAMP)
    }
}

/// 动作映射为蒸馏动作组下标（`0..DISTILLED_GROUPS`）
#[inline]
#[must_use]
pub const fn action_group(action: Action) -> usize {
    match action {
        Action::Train {
            train,
            xiangtan: Xiangtan::None,
        } => train as usize,
        Action::Train { xiangtan, .. } => {
            if xiangtan.cost() == 1 {
                5
            } else {
                6
            }
        }
        Action::Rest | Action::Clinic => 7,
        Action::Outgoing => 8,
        Action::Race => 9,
    }
}

/// 提取 27 维 UAF 局面全局特征（纯栈数组，无堆分配；含技能池折扣密度、边际 PT 斜率与切者状态）
#[must_use]
pub fn extract_state_features(game: &UafGame) -> [f32; DISTILLED_STATE_DIM] {
    let mut f = [0.0_f32; DISTILLED_STATE_DIM];
    let turn = game.turn();
    let uma = game.uma();

    f[0] = (turn.clamp(0, 77) as f32) / 77.0;
    f[1] = (uma.vital.max(0) as f32) / (uma.max_vital.max(1) as f32);
    f[2] = ((uma.motivation - 1).clamp(0, 4) as f32) / 4.0;
    for i in 0..5 {
        f[3 + i] = (uma.five_status[i].max(0) as f32) / (uma.five_status_limit[i].max(1) as f32);
    }
    f[8] = (uma.skill_pt.max(0) as f32) / 3000.0;

    for (c_idx, color) in Color::ALL.iter().enumerate() {
        let total = game.uaf.color_level_total(*color);
        f[9 + c_idx] = f32::from(total) / 500.0;
        f[12 + c_idx] = f32::from(total % 50) / 50.0;
        f[15 + c_idx] = f32::from(game.uaf.buff_num[c_idx]) / 6.0;
    }

    f[18] = f32::from(game.uaf.xiangtan_remain) / 3.0;
    f[19] = if game.uaf.last_turn_not_train {
        1.0
    } else {
        0.0
    };
    f[20] = if UafState::is_xiahesu(turn) { 1.0 } else { 0.0 };
    f[21] = f32::from(game.uaf.ryoka.stage) / 2.0;
    f[22] = f32::from(game.uaf.ryoka.outgoing_used) / 5.0;
    f[23] = match next_competition_info(game) {
        Some((_, turns_left, _)) => (1.0 - (turns_left.clamp(0, 12) as f32) / 12.0).clamp(0.0, 1.0),
        None => 0.0,
    };

    // 技能池全局折扣与边际 PT 价值感知（消除技能池/切者物理盲区）
    let se_cfg = SkillEvalConfig::default();
    let (n_end, _, total_hints_est) = skill_eval::resolve_terminal_pool(
        game.uaf.skill_pool_prior,
        game.uaf.online_skill_snapshot,
        uma.total_hints,
        &se_cfg,
    );
    let h_bar = (total_hints_est / n_end.max(1.0)).clamp(0.0, 5.0);
    let pt_w = skill_eval::marginal_pt_weight_for_game(game, &se_cfg);
    let qie = skill_eval::qie_discount_of(&uma.flags);
    f[24] = (h_bar / 5.0) as f32;
    f[25] = (pt_w / 3.0) as f32;
    f[26] = (qie / 0.10) as f32;
    f
}

/// 提取 21 维单候选动作特征（纯栈数组，无堆分配；含五维溢顶浪费、真实属性边际分与非训练回体/溢出感知）
#[must_use]
pub fn extract_cand_features(
    game: &UafGame,
    action: Action,
    colors: [Color; 5],
    preview: Option<&TrainingPreview>,
    hand_score: f64,
    best_hand_score: f64,
) -> [f32; DISTILLED_CAND_DIM] {
    let mut f = [0.0_f32; DISTILLED_CAND_DIM];
    let uma = game.uma();
    let turn = game.turn();
    let max_vital = uma.max_vital.max(1);
    f[17] = ((hand_score - best_hand_score) / 1000.0).clamp(-3.0, 3.0) as f32;

    let Action::Train { train, xiangtan } = action else {
        let (raw_vital_delta, exp_mot) = match action {
            Action::Rest => {
                if UafState::is_xiahesu(turn) {
                    (40, 1.0_f32)
                } else {
                    (51, 0.0_f32)
                }
            }
            Action::Outgoing => {
                if game.uaf.can_ryoka_outgoing() {
                    f[15] = 1.0;
                    let base_v = match game.uaf.ryoka.outgoing_used {
                        0 => 35,
                        1 => 30,
                        2 => {
                            let vh = uma.max_vital - uma.vital;
                            let sh = uma.five_status_limit[0] - uma.five_status[0];
                            if vh < 25 && sh >= 35 { 0 } else { 50 }
                        }
                        3 => 30,
                        _ => 39,
                    };
                    (
                        (f64::from(base_v) * game.uaf.ryoka.vital_bonus).floor() as i32,
                        1.0_f32,
                    )
                } else {
                    (5, 1.5_f32)
                }
            }
            Action::Race => (-15, 0.1_f32),
            Action::Clinic => {
                f[14] = -1.0;
                (20, 0.0_f32)
            }
            Action::Train { .. } => (0, 0.0_f32),
        };
        let post_vital = (uma.vital + raw_vital_delta).clamp(0, max_vital);
        let eff_vital_delta = post_vital - uma.vital;
        let vital_waste = (uma.vital + raw_vital_delta - max_vital).max(0);
        let mot_headroom = (5 - uma.motivation).max(0) as f32;
        f[6] = (eff_vital_delta as f32) / 50.0;
        f[18] = (vital_waste as f32) / 50.0;
        f[19] = exp_mot.min(mot_headroom) / 2.0;
        f[20] = (post_vital as f32) / (max_vital as f32);
        return f;
    };

    let Some(preview) = preview else {
        return f;
    };
    let t = usize::from(train);
    let val = preview.train_value[t];
    let mut cap_waste = 0i32;
    let mut weighted_stat = 0.0_f64;
    for i in 0..5 {
        let cur = uma.five_status[i];
        let limit = uma.five_status_limit[i];
        let gain = val[i].max(0);
        let eff_gain = (cur + gain).min(limit) - cur;
        cap_waste += (gain - eff_gain).max(0);
        if eff_gain > 0 {
            weighted_stat += f64::from(eff_gain) * marginal_status_weight(turn, cur, limit);
        }
        f[i] = (eff_gain as f32) / 100.0;
    }
    f[5] = (val[5] as f32) / 100.0;
    f[6] = (preview.vital_change[t] as f32) / 50.0;
    f[7] = (preview.fail_rate[t] as f32) / 100.0;
    f[8] = f32::from(preview.shining_num[t]) / 4.0;
    f[18] = (cap_waste as f32) / 100.0;
    f[19] = (weighted_stat / 500.0) as f32;
    f[20] = ((uma.vital + preview.vital_change[t]).clamp(0, max_vital) as f32) / (max_vital as f32);

    let sel_color = colors[t];
    let c = sel_color.as_index();
    let comp = next_competition_info(game);
    let mut same_count = 0u32;
    let mut lv_gain_sum = 0u16;
    let mut gap_closed_count = 0u32;
    for (i, &color) in colors.iter().enumerate() {
        if color != sel_color {
            continue;
        }
        same_count += 1;
        let cur = game.uaf.training_level[c][i];
        let g = preview.level_gain[i].max(0) as u8;
        let next = cur.saturating_add(g).min(100);
        lv_gain_sum += u16::from(next.saturating_sub(cur));
        if let Some((_, _, req)) = comp
            && cur < req
            && next > cur
        {
            gap_closed_count += 1;
        }
    }
    f[9] = (same_count as f32) / 5.0;
    f[10] = f32::from(lv_gain_sum) / 40.0;
    f[11] = (gap_closed_count as f32) / 5.0;

    let old_total = game.uaf.color_level_total(sel_color);
    let tiers_crossed = (old_total + lv_gain_sum) / 50 - old_total / 50;
    f[12] = f32::from(tiers_crossed);
    f[13] = f32::from(xiangtan.cost()) / 2.0;
    // 候选交互特征：相谈消耗 × 距下次重置剩余回合比例（区分“临近重置白嫖相谈”与“远期透支相谈”）
    f[14] = f[13] * ((turns_until_xiangtan_reset(game).clamp(0, 12) as f32) / 12.0);

    let mut ryoka_priority = 0.0_f32;
    let mut hint_flag = 0.0_f32;
    if let Some(heads) = game.base.distribution.get(t) {
        for &pid in heads {
            let Ok(idx) = usize::try_from(pid) else {
                continue;
            };
            let Some(p) = game.persons.get(idx) else {
                continue;
            };
            if p.person_type == PersonType::ScenarioCard
                && (game.uaf.ryoka.stage == 0
                    || (game.uaf.ryoka.kind == RyokaKind::Ssr && p.friendship < 60))
            {
                ryoka_priority = 1.0;
            }
            if p.person_type == PersonType::Card && p.is_hint {
                hint_flag = if game.uaf.buff_num[2] > 0 { 2.0 } else { 1.0 };
            }
        }
    }
    f[15] = ryoka_priority;
    f[16] = hint_flag;
    f
}

/// 复用 [`TurnTrainingBase`] / [`SingleTrainPreview`] / [`TurnEvalContext`] 的零重复候选特征提取
///
/// 返回的 `f[17]`（相对手写基线分差）置 0，待外层单趟扫描获得 `best_hand_score` 后回填；其余 20 维与
/// [`extract_cand_features`] 逐位一致。
#[inline]
#[must_use]
pub(crate) fn extract_cand_features_fast(
    game: &UafGame,
    action: Action,
    colors: [Color; 5],
    train_base: Option<&TurnTrainingBase>,
    single: Option<&SingleTrainPreview>,
    ctx: &TurnEvalContext,
) -> [f32; DISTILLED_CAND_DIM] {
    let mut f = [0.0_f32; DISTILLED_CAND_DIM];
    let uma = game.uma();
    let turn = ctx.turn;
    let max_vital = uma.max_vital.max(1);

    let Action::Train { train, xiangtan } = action else {
        let (raw_vital_delta, exp_mot) = match action {
            Action::Rest => {
                if UafState::is_xiahesu(turn) {
                    (40, 1.0_f32)
                } else {
                    (51, 0.0_f32)
                }
            }
            Action::Outgoing => {
                if game.uaf.can_ryoka_outgoing() {
                    f[15] = 1.0;
                    let base_v = match game.uaf.ryoka.outgoing_used {
                        0 => 35,
                        1 => 30,
                        2 => {
                            let vh = uma.max_vital - uma.vital;
                            let sh = uma.five_status_limit[0] - uma.five_status[0];
                            if vh < 25 && sh >= 35 { 0 } else { 50 }
                        }
                        3 => 30,
                        _ => 39,
                    };
                    (
                        (f64::from(base_v) * game.uaf.ryoka.vital_bonus).floor() as i32,
                        1.0_f32,
                    )
                } else {
                    (5, 1.5_f32)
                }
            }
            Action::Race => (-15, 0.1_f32),
            Action::Clinic => {
                f[14] = -1.0;
                (20, 0.0_f32)
            }
            Action::Train { .. } => (0, 0.0_f32),
        };
        let post_vital = (uma.vital + raw_vital_delta).clamp(0, max_vital);
        let eff_vital_delta = post_vital - uma.vital;
        let vital_waste = (uma.vital + raw_vital_delta - max_vital).max(0);
        let mot_headroom = (5 - uma.motivation).max(0) as f32;
        f[6] = (eff_vital_delta as f32) / 50.0;
        f[18] = (vital_waste as f32) / 50.0;
        f[19] = exp_mot.min(mot_headroom) / 2.0;
        f[20] = (post_vital as f32) / (max_vital as f32);
        return f;
    };

    let (Some(base), Some(single)) = (train_base, single) else {
        return f;
    };
    let t = usize::from(train);
    let val = single.train_value;
    let mut cap_waste = 0i32;
    let mut weighted_stat = 0.0_f64;
    for i in 0..5 {
        let cur = uma.five_status[i];
        let limit = uma.five_status_limit[i];
        let gain = val[i].max(0);
        let eff_gain = (cur + gain).min(limit) - cur;
        cap_waste += (gain - eff_gain).max(0);
        if eff_gain > 0 {
            weighted_stat += f64::from(eff_gain) * ctx.raw_stat_weights[i];
        }
        f[i] = (eff_gain as f32) / 100.0;
    }
    f[5] = (val[5] as f32) / 100.0;
    f[6] = (single.vital_change as f32) / 50.0;
    f[7] = (base.fail_rate[t] as f32) / 100.0;
    f[8] = f32::from(base.shining_num[t]) / 4.0;
    f[18] = (cap_waste as f32) / 100.0;
    f[19] = (weighted_stat / 500.0) as f32;
    f[20] = ((uma.vital + single.vital_change).clamp(0, max_vital) as f32) / (max_vital as f32);

    let sel_color = colors[t];
    let c = sel_color.as_index();
    let mut same_count = 0u32;
    let mut lv_gain_sum = 0u16;
    let mut gap_closed_count = 0u32;
    for (i, &col) in colors.iter().enumerate() {
        if col != sel_color {
            continue;
        }
        same_count += 1;
        let cur = game.uaf.training_level[c][i];
        let g = base.level_gain[i].max(0) as u8;
        let next = cur.saturating_add(g).min(100);
        lv_gain_sum += u16::from(next.saturating_sub(cur));
        if let Some((_, _, req)) = ctx.comp
            && cur < req
            && next > cur
        {
            gap_closed_count += 1;
        }
    }
    f[9] = (same_count as f32) / 5.0;
    f[10] = f32::from(lv_gain_sum) / 40.0;
    f[11] = (gap_closed_count as f32) / 5.0;

    let old_total = ctx.color_level_totals[c];
    let tiers_crossed = (old_total + lv_gain_sum) / 50 - old_total / 50;
    f[12] = f32::from(tiers_crossed);
    f[13] = f32::from(xiangtan.cost()) / 2.0;
    f[14] = f[13] * ((ctx.until_reset.clamp(0, 12) as f32) / 12.0);
    f[15] = ctx.ryoka_priority[t];
    f[16] = ctx.hint_flag[t];
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_policy_produces_zero_residual_and_clamps() {
        let mut policy = DistilledPolicy::zeros();
        let state = [0.5_f32; DISTILLED_STATE_DIM];
        let cand = [0.25_f32; DISTILLED_CAND_DIM];
        let h = policy.precompute_state(&state);
        assert_eq!(policy.score_candidate(&h, &cand, 0), 0.0);

        policy.b2 = 9999.0;
        assert_eq!(
            policy.score_candidate(&h, &cand, 0),
            DISTILLED_RESIDUAL_CLAMP
        );
        policy.b2 = -9999.0;
        assert_eq!(
            policy.score_candidate(&h, &cand, 0),
            -DISTILLED_RESIDUAL_CLAMP
        );
    }

    #[test]
    fn parse_toml_roundtrip_and_dimension_guard() -> Result<()> {
        let w_state_row = format!("[{}]", vec!["0.0"; DISTILLED_STATE_DIM].join(", "));
        let w_state = format!("[{}]", vec![w_state_row; DISTILLED_HIDDEN_DIM].join(", "));
        let w_cand_row = format!("[{}]", vec!["0.0"; DISTILLED_CAND_DIM].join(", "));
        let w_cand = format!("[{}]", vec![w_cand_row; DISTILLED_HIDDEN_DIM].join(", "));
        let gb_row = format!("[{}]", vec!["0.0"; DISTILLED_HIDDEN_DIM].join(", "));
        let gb = format!("[{}]", vec![gb_row; DISTILLED_GROUPS].join(", "));
        let b1 = format!("[{}]", vec!["0.0"; DISTILLED_HIDDEN_DIM].join(", "));
        let w2 = format!("[{}]", vec!["0.0"; DISTILLED_HIDDEN_DIM].join(", "));

        let toml_text = format!(
            "version = {DISTILLED_VERSION}\nhidden = {DISTILLED_HIDDEN_DIM}\nw_state = {w_state}\nw_cand = {w_cand}\ngroup_bias = {gb}\nb1 = {b1}\nw2 = {w2}\nb2 = 12.5\n"
        );
        let parsed = DistilledPolicy::parse_toml(&toml_text)?;
        let h = parsed.precompute_state(&[0.0; DISTILLED_STATE_DIM]);
        assert!((parsed.score_candidate(&h, &[0.0; DISTILLED_CAND_DIM], 0) - 12.5).abs() < 1e-6);

        let bad_ver = toml_text.replacen("version = 4", "version = 3", 1);
        assert!(DistilledPolicy::parse_toml(&bad_ver).is_err());
        Ok(())
    }
}
