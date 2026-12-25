//! UAF 局面与动作启发式估值层（手写训练员与 Rollout 策略共用，零堆分配，支持动态权重与技能池凹函数）

use umaai_core::gamedata::EventChoice;
use umaai_core::score::status_point;
use umasim::game::{Game, PersonType};

use crate::config::{SkillEvalConfig, UafConfig, ValueWeightsConfig};
use crate::game::train::{SingleTrainPreview, TurnTrainingBase};
use crate::game::{Action, Color, RyokaKind, TrainingPreview, UafGame, UafState, Xiangtan};
use crate::skill_eval;

/// 单决策点动作无关预计算上下文（纯栈、零堆分配，供估值层与蒸馏特征提取单趟共享）
#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnEvalContext {
    pub(crate) turn: i32,
    pub(crate) raw_stat_weights: [f64; 5],
    pub(crate) avg_stat_weight: f64,
    pub(crate) pt_w: f64,
    pub(crate) comp: Option<(usize, i32, u8)>,
    pub(crate) until_reset: i32,
    pub(crate) xt_unit_cost: f64,
    pub(crate) color_level_totals: [u16; 3],
    pub(crate) social_score: [f64; 5],
    pub(crate) ryoka_priority: [f32; 5],
    pub(crate) hint_flag: [f32; 5],
    pub(crate) small_fail_pen: f64,
}

impl TurnEvalContext {
    /// 按当前局面与配置预计算一次决策点上下文
    #[must_use]
    pub(crate) fn new(game: &UafGame, config: &UafConfig) -> Self {
        let turn = game.turn();
        let uma = game.uma();
        let weights = &config.value;
        let mut raw_stat_weights = [0.0f64; 5];
        let mut stat_sum = 0.0;
        for (i, slot) in raw_stat_weights.iter_mut().enumerate() {
            let w = marginal_status_weight(turn, uma.five_status[i], uma.five_status_limit[i]);
            *slot = w;
            stat_sum += w;
        }
        let avg_stat_weight = stat_sum / 5.0;
        let pt_w =
            skill_eval::marginal_pt_weight_for_game(game, &config.skill_eval) * weights.pt_scale;
        let comp = next_competition_info(game);
        let until_reset = turns_until_xiangtan_reset(game);
        let xt_unit_cost = if until_reset <= 1 {
            5.0
        } else if until_reset <= 3 {
            28.0
        } else if until_reset <= 6 {
            65.0
        } else {
            105.0
        };
        let color_level_totals = [
            game.uaf.color_level_total(Color::Blue),
            game.uaf.color_level_total(Color::Red),
            game.uaf.color_level_total(Color::Yellow),
        ];

        let early_factor = if turn < 24 {
            1.4
        } else if turn < 48 {
            0.8
        } else {
            0.25
        };
        let yellow_buff = game.uaf.buff_num[2] > 0;
        let hint_mul = if yellow_buff { 2.0 } else { 1.0 };
        let hint_flag_val = if yellow_buff { 2.0_f32 } else { 1.0_f32 };

        let mut social_score = [0.0f64; 5];
        let mut ryoka_priority = [0.0f32; 5];
        let mut hint_flag = [0.0f32; 5];
        for train in 0..5 {
            let mut s = 0.0;
            let mut has_hint = false;
            if let Some(heads) = game.base.distribution.get(train) {
                for &pid in heads {
                    let Ok(idx) = usize::try_from(pid) else {
                        continue;
                    };
                    let Some(person) = game.persons.get(idx) else {
                        continue;
                    };
                    match person.person_type {
                        PersonType::Card => {
                            if person.friendship < 80 {
                                let need = (80 - person.friendship).min(7);
                                s += f64::from(need) * 6.5 * early_factor * weights.social_scale;
                            }
                            if person.is_hint {
                                has_hint = true;
                            }
                        }
                        PersonType::ScenarioCard => {
                            if game.uaf.ryoka.stage == 0 {
                                s += 240.0 * weights.social_scale;
                                ryoka_priority[train] = 1.0;
                            } else if game.uaf.ryoka.kind == RyokaKind::Ssr
                                && person.friendship < 60
                            {
                                s += 55.0 * early_factor * weights.social_scale;
                                ryoka_priority[train] = 1.0;
                            } else {
                                s += 25.0 * weights.social_scale;
                            }
                        }
                        PersonType::Yayoi if turn < 53 && person.friendship < 60 => {
                            s += 18.0 * weights.social_scale;
                        }
                        PersonType::Reporter if person.friendship < 80 => {
                            s += 8.0 * weights.social_scale;
                        }
                        _ => {}
                    }
                }
            }
            if has_hint {
                s += 42.0 * hint_mul * weights.hint_scale;
                hint_flag[train] = hint_flag_val;
            }
            social_score[train] = s;
        }
        let small_fail_pen = 180.0 + if uma.motivation > 1 { 65.0 } else { 0.0 };

        Self {
            turn,
            raw_stat_weights,
            avg_stat_weight,
            pt_w,
            comp,
            until_reset,
            xt_unit_cost,
            color_level_totals,
            social_score,
            ryoka_priority,
            hint_flag,
            small_fail_pen,
        }
    }
}

/// 估算下一届尚未结算的运动会信息：`(届数 0..5, 剩余回合数, 单项胜线等级)`
#[must_use]
pub fn next_competition_info(game: &UafGame) -> Option<(usize, i32, u8)> {
    let turn = game.turn();
    for (idx, &comp_turn) in game.data.competition_turns.iter().enumerate() {
        if turn <= comp_turn {
            let req = game.data.competition_level_req[idx] as u8;
            return Some((idx, comp_turn - turn, req));
        }
    }
    None
}

/// 估算距离下一次相谈重置（出道战 11 或各届运动会）的剩余回合数
#[must_use]
pub fn turns_until_xiangtan_reset(game: &UafGame) -> i32 {
    let turn = game.turn();
    if turn <= 11 {
        return 11 - turn;
    }
    for &comp_turn in &game.data.competition_turns {
        if turn <= comp_turn {
            return comp_turn - turn;
        }
    }
    (77 - turn).max(0)
}

/// 单个属性的边际价值系数（基于引擎 `status_point` 真实增量斜率，含低段托底与上限衰减）
///
/// `cur` 与 `limit` 均采用未减半原始坐标：1200 前斜率陡升至 ~6.8，过 1200 折半回落至 ~4.0，
/// 1600–2200 再次爬升至 ~5.0–7.5。对低段属性以 `3.0` 托底（约对应 600 属性斜率），
/// 避免前期因局部斜率低而忽视基础训练；跨度取 `20` 点（近上限时回退末段 `20` 点）消除 1200+ 奇偶阶梯抖动。
#[must_use]
pub fn marginal_status_weight(turn: i32, cur: i32, limit: i32) -> f64 {
    let cur = cur.max(0);
    let headroom = (limit - cur).max(0);
    if headroom == 0 {
        return 0.05;
    }
    let (lo, hi) = if headroom >= 20 {
        (cur, cur + 20)
    } else {
        ((limit - 20).max(0), limit.max(1))
    };
    let span = (hi - lo).max(1);
    let local_slope = f64::from(status_point(hi) - status_point(lo)) / f64::from(span);
    let base = local_slope.max(3.0);
    let cap_factor = if headroom < 30 {
        f64::from(headroom) / 30.0
    } else {
        1.0
    };
    // 后期属性直接兑现终局分，略高于前期
    let turn_factor = 0.85 + 0.30 * (f64::from(turn.clamp(0, 77)) / 77.0);
    base * cap_factor * turn_factor
}

/// 当前五维属性边际价值的算术均值（供随机属性事件/外出/比赛估值统一量纲）
#[must_use]
fn avg_marginal_status_weight(turn: i32, status: &[i32; 5], limit: &[i32; 5]) -> f64 {
    let mut sum = 0.0;
    for i in 0..5 {
        sum += marginal_status_weight(turn, status[i], limit[i]);
    }
    sum / 5.0
}

/// 体力边际价值（低体力段抬升，夏合宿前夕加权保体力）
#[must_use]
pub fn marginal_vital_value(turn: i32, vital: i32, max_vital: i32) -> f64 {
    let ratio = f64::from(vital.clamp(0, max_vital.max(1))) / f64::from(max_vital.max(1));
    let mut w = if ratio < 0.35 {
        7.5
    } else if ratio < 0.55 {
        5.0
    } else if ratio < 0.80 {
        3.2
    } else {
        1.6
    };
    // 夏合宿前 2 回合保体力价值更高
    if (34..=35).contains(&turn) || (58..=59).contains(&turn) {
        w *= 1.35;
    }
    // 临近终局体力折旧
    if turn >= 70 {
        w *= 0.35;
    }
    w
}

/// 评估单个竞技等级增量对运动会胜线与 50 级 Buff 阈值的综合价值
#[must_use]
fn evaluate_level_gains(
    game: &UafGame,
    colors: [Color; 5],
    sel_color: Color,
    preview: &TrainingPreview,
    weights: &ValueWeightsConfig,
) -> f64 {
    let c = sel_color.as_index();
    let comp = next_competition_info(game);
    let mut score = 0.0;
    let mut added_total: u16 = 0;

    for (i, &color) in colors.iter().enumerate() {
        if color != sel_color {
            continue;
        }
        let cur_lv = game.uaf.training_level[c][i];
        let gain = preview.level_gain[i].max(0) as u8;
        let next_lv = cur_lv.saturating_add(gain).min(100);
        let eff_gain = u16::from(next_lv.saturating_sub(cur_lv));
        if eff_gain == 0 {
            continue;
        }
        added_total += eff_gain;

        // 基础成长分（第 5 届运动会 turn=71 结束后，竞技等级不再产生终局奖励）
        let base_per_lv = if game.turn() <= 71 { 7.5 } else { 0.0 };
        score += f64::from(eff_gain) * base_per_lv * weights.level_scale;

        // 下一届运动会胜线缺口追赶
        if let Some((_, turns_left, req)) = comp
            && cur_lv < req
        {
            let gap_closed = u16::from(next_lv.min(req).saturating_sub(cur_lv));
            let urgency = if turns_left <= 4 {
                3.2
            } else if turns_left <= 8 {
                2.0
            } else {
                1.25
            };
            score += f64::from(gap_closed) * 14.0 * urgency * weights.competition_urgency_scale;
            if next_lv >= req {
                score += 45.0 * urgency * weights.competition_urgency_scale;
            }
        }
    }

    // 50 级 Buff 档位推进与跨档奖励（红/蓝/黄各档价值略有侧重）
    if added_total > 0 && game.turn() < 72 {
        let old_total = game.uaf.color_level_total(sel_color);
        let new_total = old_total + added_total;
        let old_tier = old_total / 50;
        let new_tier = new_total / 50;
        let buff_weight = match sel_color {
            Color::Blue => 110.0,
            Color::Red => 125.0,
            Color::Yellow => 85.0,
        };
        if new_tier > old_tier {
            score += f64::from(new_tier - old_tier) * buff_weight * weights.buff_tier_scale;
        }
        // 越接近 50 档越有推进价值
        score += f64::from(added_total) * 1.2 * weights.buff_tier_scale;
    }

    score
}

/// 评估训练动作（默认配置包装）
#[must_use]
pub fn evaluate_training_action(
    game: &UafGame,
    train: usize,
    xiangtan: Xiangtan,
    colors: [Color; 5],
    preview: &TrainingPreview,
) -> f64 {
    evaluate_training_action_with_config(
        game,
        train,
        xiangtan,
        colors,
        preview,
        &ValueWeightsConfig::default(),
        &SkillEvalConfig::default(),
    )
}

/// 评估训练动作（使用动态权重配置与技能池凹函数边际 PT 价值）
#[must_use]
pub fn evaluate_training_action_with_config(
    game: &UafGame,
    train: usize,
    xiangtan: Xiangtan,
    colors: [Color; 5],
    preview: &TrainingPreview,
    weights: &ValueWeightsConfig,
    skill_cfg: &SkillEvalConfig,
) -> f64 {
    let turn = game.turn();
    let uma = game.uma();
    let val = preview.train_value[train];
    let fail_p = (f64::from(preview.fail_rate[train]) / 100.0).clamp(0.0, 1.0);
    let succ_p = 1.0 - fail_p;

    // 1. 属性与 PT 收益（PT 走技能池凹函数边际斜率）
    let mut stat_score = 0.0;
    for (i, &v) in val.iter().enumerate().take(5) {
        if v > 0 {
            stat_score += f64::from(v)
                * marginal_status_weight(turn, uma.five_status[i], uma.five_status_limit[i])
                * weights.status_scale;
        }
    }
    let pt_w = skill_eval::marginal_pt_weight_for_game(game, skill_cfg) * weights.pt_scale;
    stat_score += f64::from(val[5]) * pt_w;

    // 2. 竞技等级与 Buff 推进
    let level_score = evaluate_level_gains(game, colors, colors[train], preview, weights);

    // 3. 羁绊、凉花点击与 Hint
    let mut social_score = 0.0;
    let mut has_hint = false;
    if let Some(heads) = game.base.distribution.get(train) {
        let early_factor = if turn < 24 {
            1.4
        } else if turn < 48 {
            0.8
        } else {
            0.25
        };
        for &pid in heads {
            let Ok(idx) = usize::try_from(pid) else {
                continue;
            };
            let Some(person) = game.persons.get(idx) else {
                continue;
            };
            match person.person_type {
                PersonType::Card => {
                    if person.friendship < 80 {
                        let need = (80 - person.friendship).min(7);
                        social_score += f64::from(need) * 6.5 * early_factor * weights.social_scale;
                    }
                    if person.is_hint {
                        has_hint = true;
                    }
                }
                PersonType::ScenarioCard => {
                    if game.uaf.ryoka.stage == 0 {
                        social_score += 240.0 * weights.social_scale;
                    } else if game.uaf.ryoka.kind == RyokaKind::Ssr && person.friendship < 60 {
                        social_score += 55.0 * early_factor * weights.social_scale;
                    } else {
                        social_score += 25.0 * weights.social_scale;
                    }
                }
                PersonType::Yayoi if turn < 53 && person.friendship < 60 => {
                    social_score += 18.0 * weights.social_scale;
                }
                PersonType::Reporter if person.friendship < 80 => {
                    social_score += 8.0 * weights.social_scale;
                }
                _ => {}
            }
        }
    }
    if has_hint {
        let hint_mul = if game.uaf.buff_num[2] > 0 { 2.0 } else { 1.0 };
        social_score += 42.0 * hint_mul * weights.hint_scale;
    }

    // 4. 体力消耗（按消耗后区间估边际成本）
    let vital_delta = preview.vital_change[train];
    let vital_cost = f64::from(-vital_delta)
        * marginal_vital_value(turn, uma.vital + vital_delta / 2, uma.max_vital)
        * weights.vital_cost_scale;

    // 5. 失败惩罚（小失败 + 失败率 >= 20% 时的大失败风险）
    let small_fail_pen = 180.0 + if uma.motivation > 1 { 65.0 } else { 0.0 };
    let big_fail_p = if preview.fail_rate[train] >= 20 {
        fail_p
    } else {
        0.0
    };
    let fail_pen = fail_p * (small_fail_pen + big_fail_p * 320.0) * weights.fail_penalty_scale;

    // 6. 相谈机会成本（越临近重置越便宜）
    let xt_cost_num = xiangtan.cost();
    let xt_penalty = if xt_cost_num == 0 {
        0.0
    } else {
        let until_reset = turns_until_xiangtan_reset(game);
        let unit_cost = if until_reset <= 1 {
            5.0
        } else if until_reset <= 3 {
            28.0
        } else if until_reset <= 6 {
            65.0
        } else {
            105.0
        };
        f64::from(xt_cost_num) * unit_cost * weights.xiangtan_cost_scale
    };

    succ_p * (stat_score + level_score + social_score - vital_cost) - fail_pen - xt_penalty
}

/// 评估非训练动作（默认配置包装）
#[must_use]
pub fn evaluate_non_train_action(game: &UafGame, action: Action) -> f64 {
    evaluate_non_train_action_with_config(
        game,
        action,
        &ValueWeightsConfig::default(),
        &SkillEvalConfig::default(),
    )
}

/// 评估非训练动作（休息 / 出行 / 比赛，使用动态权重与技能池凹函数边际 PT 价值）
#[must_use]
pub fn evaluate_non_train_action_with_config(
    game: &UafGame,
    action: Action,
    weights: &ValueWeightsConfig,
    skill_cfg: &SkillEvalConfig,
) -> f64 {
    let turn = game.turn();
    let uma = game.uma();
    let pt_w = skill_eval::marginal_pt_weight_for_game(game, skill_cfg) * weights.pt_scale;
    // 非训练动作自带下回合训练等级 +3 的蓄力红利
    let charge_bonus = if turn < 71 {
        38.0 * weights.level_scale
    } else {
        0.0
    };
    let mot_value = |gain: i32| -> f64 {
        let eff = (uma.motivation + gain).min(5) - uma.motivation;
        if eff <= 0 {
            0.0
        } else {
            let per = if turn < 60 { 85.0 } else { 45.0 };
            f64::from(eff) * per
        }
    };
    let vital_gain_value = |gain: i32| -> f64 {
        let eff = (uma.vital + gain).min(uma.max_vital) - uma.vital;
        if eff <= 0 {
            -40.0
        } else {
            f64::from(eff)
                * marginal_vital_value(turn, uma.vital + eff / 2, uma.max_vital)
                * weights.vital_cost_scale
        }
    };

    match action {
        Action::Rest => {
            if UafState::is_xiahesu(turn) {
                vital_gain_value(40) + mot_value(1) + charge_bonus
            } else {
                // 期望回复 0.25*70 + 0.57*50 + 0.18*30 = 51.4
                vital_gain_value(51) + charge_bonus
            }
        }
        Action::Outgoing => {
            if game.uaf.can_ryoka_outgoing() {
                let stage = game.uaf.ryoka.outgoing_used;
                let (base_vital, base_stat, hint_lv, mot) = match stage {
                    0 => (35, 15, 0, 1),
                    1 => (30, 20, 0, 1),
                    2 => {
                        let vital_headroom = uma.max_vital - uma.vital;
                        let spd_headroom = uma.five_status_limit[0] - uma.five_status[0];
                        if vital_headroom < 25 && spd_headroom >= 35 {
                            (0, 45, 0, 1)
                        } else {
                            (50, 0, 0, 1)
                        }
                    }
                    3 => (30, 25, 0, 1),
                    _ => (39, 26, 1, 1),
                };
                let vital_g = (f64::from(base_vital) * game.uaf.ryoka.vital_bonus).floor() as i32;
                let stat_g = (f64::from(base_stat) * game.uaf.ryoka.status_bonus).floor() as i32;
                // 全 15 项竞技等级 +1 在第 5 届运动会前价值极高，71 回合后清零
                let all_15_lv_bonus = if turn <= 71 {
                    15.0 * 11.0 * weights.ryoka_outgoing_scale
                } else {
                    0.0
                };
                let hint_bonus = f64::from(hint_lv) * 35.0 * weights.hint_scale;
                let stat_w = if stage == 2 && base_vital == 0 {
                    marginal_status_weight(turn, uma.five_status[0], uma.five_status_limit[0])
                } else {
                    avg_marginal_status_weight(turn, &uma.five_status, &uma.five_status_limit)
                };
                vital_gain_value(vital_g)
                    + mot_value(mot)
                    + f64::from(stat_g) * stat_w * weights.status_scale
                    + hint_bonus
                    + all_15_lv_bonus
                    + charge_bonus
            } else {
                vital_gain_value(5) + mot_value(2) * 0.5 + mot_value(1) * 0.5 + charge_bonus - 25.0
            }
        }
        Action::Race => {
            let mul = 1.0 + 0.01 * f64::from(uma.race_bonus);
            let (stat_total, pt) = if let Some(grade) = game.base.race_grade() {
                let (rand_stat, basic_pt) = match grade {
                    1 => (10.0, 45.0),
                    2 | 3 => (8.0, 35.0),
                    _ => (5.0, 30.0),
                };
                ((rand_stat * mul).floor(), (basic_pt * mul).floor())
            } else {
                ((2.0 * mul).floor() * 5.0, (35.0 * mul).floor())
            };
            let vital_cost = 15.0
                * marginal_vital_value(turn, (uma.vital - 8).max(0), uma.max_vital)
                * weights.vital_cost_scale;
            let stat_w = avg_marginal_status_weight(turn, &uma.five_status, &uma.five_status_limit);
            stat_total * stat_w * weights.status_scale + pt * pt_w + mot_value(1) * 0.1 - vital_cost
                + charge_bonus
                - 45.0
        }
        Action::Clinic => {
            if !game.is_ill() {
                return f64::NEG_INFINITY;
            }
            let remaining = f64::from((77 - turn).clamp(1, 77));
            // 保健室：+20 体力 + 80% 治愈异常（越早治愈避免后续训练失败/失眠惩罚收益越大）
            let cure_bonus = 0.80 * (160.0 + remaining * 4.5);
            vital_gain_value(20) + cure_bonus + charge_bonus
        }
        Action::Train { .. } => f64::NEG_INFINITY,
    }
}

/// 复用 [`TurnTrainingBase`] 与 [`TurnEvalContext`] 的零重复训练动作估值（与 `evaluate_training_action_with_config` 逐位一致）
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_training_action_fast(
    game: &UafGame,
    train: usize,
    xiangtan: Xiangtan,
    colors: [Color; 5],
    train_base: &TurnTrainingBase,
    single: &SingleTrainPreview,
    ctx: &TurnEvalContext,
    weights: &ValueWeightsConfig,
) -> f64 {
    let turn = ctx.turn;
    let uma = game.uma();
    let val = single.train_value;
    let fail_rate = train_base.fail_rate[train];
    let fail_p = (f64::from(fail_rate) / 100.0).clamp(0.0, 1.0);
    let succ_p = 1.0 - fail_p;

    // 1. 属性与 PT 收益
    let mut stat_score = 0.0;
    for (i, &v) in val.iter().enumerate().take(5) {
        if v > 0 {
            stat_score += f64::from(v) * ctx.raw_stat_weights[i] * weights.status_scale;
        }
    }
    stat_score += f64::from(val[5]) * ctx.pt_w;

    // 2. 竞技等级与 Buff 推进
    let sel_color = colors[train];
    let c = sel_color.as_index();
    let mut level_score = 0.0;
    let mut added_total: u16 = 0;
    let base_per_lv = if turn <= 71 { 7.5 } else { 0.0 };
    for (i, &col) in colors.iter().enumerate() {
        if col != sel_color {
            continue;
        }
        let cur_lv = game.uaf.training_level[c][i];
        let gain = train_base.level_gain[i].max(0) as u8;
        let next_lv = cur_lv.saturating_add(gain).min(100);
        let eff_gain = u16::from(next_lv.saturating_sub(cur_lv));
        if eff_gain == 0 {
            continue;
        }
        added_total += eff_gain;
        level_score += f64::from(eff_gain) * base_per_lv * weights.level_scale;

        if let Some((_, turns_left, req)) = ctx.comp
            && cur_lv < req
        {
            let gap_closed = u16::from(next_lv.min(req).saturating_sub(cur_lv));
            let urgency = if turns_left <= 4 {
                3.2
            } else if turns_left <= 8 {
                2.0
            } else {
                1.25
            };
            level_score +=
                f64::from(gap_closed) * 14.0 * urgency * weights.competition_urgency_scale;
            if next_lv >= req {
                level_score += 45.0 * urgency * weights.competition_urgency_scale;
            }
        }
    }
    if added_total > 0 && turn < 72 {
        let old_total = ctx.color_level_totals[c];
        let new_total = old_total + added_total;
        let old_tier = old_total / 50;
        let new_tier = new_total / 50;
        let buff_weight = match sel_color {
            Color::Blue => 110.0,
            Color::Red => 125.0,
            Color::Yellow => 85.0,
        };
        if new_tier > old_tier {
            level_score += f64::from(new_tier - old_tier) * buff_weight * weights.buff_tier_scale;
        }
        level_score += f64::from(added_total) * 1.2 * weights.buff_tier_scale;
    }

    // 3. 羁绊、凉花点击与 Hint（复用预计算槽分）
    let social_score = ctx.social_score[train];

    // 4. 体力消耗
    let vital_delta = single.vital_change;
    let vital_cost = f64::from(-vital_delta)
        * marginal_vital_value(turn, uma.vital + vital_delta / 2, uma.max_vital)
        * weights.vital_cost_scale;

    // 5. 失败惩罚
    let big_fail_p = if fail_rate >= 20 { fail_p } else { 0.0 };
    let fail_pen = fail_p * (ctx.small_fail_pen + big_fail_p * 320.0) * weights.fail_penalty_scale;

    // 6. 相谈机会成本
    let xt_cost_num = xiangtan.cost();
    let xt_penalty = if xt_cost_num == 0 {
        0.0
    } else {
        f64::from(xt_cost_num) * ctx.xt_unit_cost * weights.xiangtan_cost_scale
    };

    succ_p * (stat_score + level_score + social_score - vital_cost) - fail_pen - xt_penalty
}

/// 复用 [`TurnEvalContext`] 的非训练动作估值（与 `evaluate_non_train_action_with_config` 逐位一致）
#[inline]
#[must_use]
pub(crate) fn evaluate_non_train_action_fast(
    game: &UafGame,
    action: Action,
    ctx: &TurnEvalContext,
    weights: &ValueWeightsConfig,
) -> f64 {
    let turn = ctx.turn;
    let uma = game.uma();
    let pt_w = ctx.pt_w;
    let charge_bonus = if turn < 71 {
        38.0 * weights.level_scale
    } else {
        0.0
    };
    let mot_value = |gain: i32| -> f64 {
        let eff = (uma.motivation + gain).min(5) - uma.motivation;
        if eff <= 0 {
            0.0
        } else {
            let per = if turn < 60 { 85.0 } else { 45.0 };
            f64::from(eff) * per
        }
    };
    let vital_gain_value = |gain: i32| -> f64 {
        let eff = (uma.vital + gain).min(uma.max_vital) - uma.vital;
        if eff <= 0 {
            -40.0
        } else {
            f64::from(eff)
                * marginal_vital_value(turn, uma.vital + eff / 2, uma.max_vital)
                * weights.vital_cost_scale
        }
    };

    match action {
        Action::Rest => {
            if UafState::is_xiahesu(turn) {
                vital_gain_value(40) + mot_value(1) + charge_bonus
            } else {
                vital_gain_value(51) + charge_bonus
            }
        }
        Action::Outgoing => {
            if game.uaf.can_ryoka_outgoing() {
                let stage = game.uaf.ryoka.outgoing_used;
                let (base_vital, base_stat, hint_lv, mot) = match stage {
                    0 => (35, 15, 0, 1),
                    1 => (30, 20, 0, 1),
                    2 => {
                        let vital_headroom = uma.max_vital - uma.vital;
                        let spd_headroom = uma.five_status_limit[0] - uma.five_status[0];
                        if vital_headroom < 25 && spd_headroom >= 35 {
                            (0, 45, 0, 1)
                        } else {
                            (50, 0, 0, 1)
                        }
                    }
                    3 => (30, 25, 0, 1),
                    _ => (39, 26, 1, 1),
                };
                let vital_g = (f64::from(base_vital) * game.uaf.ryoka.vital_bonus).floor() as i32;
                let stat_g = (f64::from(base_stat) * game.uaf.ryoka.status_bonus).floor() as i32;
                let all_15_lv_bonus = if turn <= 71 {
                    15.0 * 11.0 * weights.ryoka_outgoing_scale
                } else {
                    0.0
                };
                let hint_bonus = f64::from(hint_lv) * 35.0 * weights.hint_scale;
                let stat_w = if stage == 2 && base_vital == 0 {
                    ctx.raw_stat_weights[0]
                } else {
                    ctx.avg_stat_weight
                };
                vital_gain_value(vital_g)
                    + mot_value(mot)
                    + f64::from(stat_g) * stat_w * weights.status_scale
                    + hint_bonus
                    + all_15_lv_bonus
                    + charge_bonus
            } else {
                vital_gain_value(5) + mot_value(2) * 0.5 + mot_value(1) * 0.5 + charge_bonus - 25.0
            }
        }
        Action::Race => {
            let mul = 1.0 + 0.01 * f64::from(uma.race_bonus);
            let (stat_total, pt) = if let Some(grade) = game.base.race_grade() {
                let (rand_stat, basic_pt) = match grade {
                    1 => (10.0, 45.0),
                    2 | 3 => (8.0, 35.0),
                    _ => (5.0, 30.0),
                };
                ((rand_stat * mul).floor(), (basic_pt * mul).floor())
            } else {
                ((2.0 * mul).floor() * 5.0, (35.0 * mul).floor())
            };
            let vital_cost = 15.0
                * marginal_vital_value(turn, (uma.vital - 8).max(0), uma.max_vital)
                * weights.vital_cost_scale;
            stat_total * ctx.avg_stat_weight * weights.status_scale + pt * pt_w + mot_value(1) * 0.1
                - vital_cost
                + charge_bonus
                - 45.0
        }
        Action::Clinic => {
            if !game.is_ill() {
                return f64::NEG_INFINITY;
            }
            let remaining = f64::from((77 - turn).clamp(1, 77));
            let cure_bonus = 0.80 * (160.0 + remaining * 4.5);
            vital_gain_value(20) + cure_bonus + charge_bonus
        }
        Action::Train { .. } => f64::NEG_INFINITY,
    }
}

/// 批量为当前合法动作列表打分（默认配置包装）
#[must_use]
pub fn score_actions(game: &UafGame, actions: &[Action]) -> Vec<f64> {
    score_actions_with_config(game, actions, &UafConfig::default())
}

/// 批量为当前合法动作列表打分（使用 `UafConfig` 中的动态权重与技能池凹函数配置；单次预计算 Pass 1）
#[must_use]
pub fn score_actions_with_config(
    game: &UafGame,
    actions: &[Action],
    config: &UafConfig,
) -> Vec<f64> {
    if actions.is_empty() {
        return Vec::new();
    }
    let ctx = TurnEvalContext::new(game, config);
    let mut train_base: Option<TurnTrainingBase> = None;
    let mut cached_colors: [Option<([Color; 5], [usize; 3])>; 10] = [None; 10];
    let mut scores = Vec::with_capacity(actions.len());

    for &action in actions {
        let s = match action {
            Action::Train { train, xiangtan } => {
                let base = train_base.get_or_insert_with(|| game.build_turn_training_base());
                let xt_idx = xiangtan as usize;
                let (colors, counts) = *cached_colors[xt_idx].get_or_insert_with(|| {
                    let c = xiangtan.apply_to_colors(game.uaf.training_color);
                    let mut cnt = [0usize; 3];
                    for col in c {
                        cnt[col.as_index()] += 1;
                    }
                    (c, cnt)
                });
                let t = usize::from(train);
                let single = game.preview_single_train(base, t, colors, counts);
                evaluate_training_action_fast(
                    game,
                    t,
                    xiangtan,
                    colors,
                    base,
                    &single,
                    &ctx,
                    &config.value,
                )
            }
            other => evaluate_non_train_action_fast(game, other, &ctx, &config.value),
        };
        scores.push(s);
    }
    scores
}

/// 评估单个事件选项（可能含多概率分支）的期望启发式价值
#[must_use]
pub fn evaluate_event_choice_group(
    game: &UafGame,
    outcomes: &[EventChoice],
    config: &UafConfig,
) -> f64 {
    if outcomes.is_empty() {
        return f64::NEG_INFINITY;
    }
    let uma = &game.base.uma;
    let turn = game.turn();
    let weights = &config.value;
    let pt_w = skill_eval::marginal_pt_weight_for_game(game, &config.skill_eval) * weights.pt_scale;
    let mot_per = if turn < 60 { 85.0 } else { 45.0 };
    let remaining = f64::from((77 - turn).clamp(1, 77));

    let total_prob: f64 = outcomes.iter().map(|c| f64::from(c.prob.max(0))).sum();
    let mut expected = 0.0;

    for c in outcomes {
        let w = if total_prob > 0.0 {
            f64::from(c.prob.max(0)) / total_prob
        } else {
            1.0 / outcomes.len() as f64
        };
        let mut score = 0.0;

        // 5 维属性增量
        for i in 0..5 {
            let delta = c.value.status_pt[i];
            if delta != 0 {
                let cur = uma.five_status[i];
                let limit = uma.five_status_limit[i];
                let eff = (cur + delta).clamp(0, limit) - cur;
                score += f64::from(eff)
                    * marginal_status_weight(turn, cur, limit)
                    * weights.status_scale;
            }
        }

        // 技能 PT
        if c.value.status_pt[5] != 0 {
            score += f64::from(c.value.status_pt[5]) * pt_w;
        }

        // 体力变化
        let dv = c.value.vital;
        if dv > 0 {
            let eff = (uma.vital + dv).min(uma.max_vital) - uma.vital;
            if eff > 0 {
                score += f64::from(eff)
                    * marginal_vital_value(turn, uma.vital + eff / 2, uma.max_vital)
                    * weights.vital_cost_scale;
            }
        } else if dv < 0 {
            let loss = uma.vital - (uma.vital + dv).max(0);
            if loss > 0 {
                score -= f64::from(loss)
                    * marginal_vital_value(turn, (uma.vital - loss / 2).max(0), uma.max_vital)
                    * weights.vital_cost_scale;
            }
        }

        // 干劲变化
        let dm = c.value.motivation;
        if dm > 0 {
            let eff = (uma.motivation + dm).min(5) - uma.motivation;
            if eff > 0 {
                score += f64::from(eff) * mot_per;
            }
        } else if dm < 0 {
            let loss = uma.motivation - (uma.motivation + dm).max(1);
            if loss > 0 {
                score -= f64::from(loss) * mot_per * 1.15;
            }
        }

        // Hint 等级
        if c.value.hint_level > 0 {
            score += f64::from(c.value.hint_level) * 35.0 * weights.hint_scale;
        }

        // 正负状态标记变化
        if let Some(flags) = &c.add_flags {
            if flags.qiezhe && !uma.flags.qiezhe {
                score += 220.0 + remaining * 5.0;
            }
            if flags.aijiao && !uma.flags.aijiao {
                score += f64::from((45 - turn).max(0)) * 8.0;
            }
            if flags.good_trainer && !uma.flags.good_trainer {
                score += 80.0 + remaining * 1.5;
            }
            if (flags.bad_trainer && !uma.flags.bad_trainer)
                || (!flags.ill.is_empty() && uma.flags.ill.is_empty())
            {
                score -= 180.0 + remaining * 3.5;
            }
        }
        if let Some(flags) = &c.remove_flags
            && ((flags.bad_trainer && uma.flags.bad_trainer)
                || (!flags.ill.is_empty() && !uma.flags.ill.is_empty()))
        {
            score += 180.0 + remaining * 3.5;
        }

        expected += w * score;
    }
    expected
}

/// 根据期望启发式价值选择最优事件选项索引
#[must_use]
pub fn select_best_event_choice(
    game: &UafGame,
    choices: &[Vec<EventChoice>],
    config: &UafConfig,
) -> usize {
    if choices.len() <= 1 {
        return 0;
    }
    let mut best_idx = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (idx, group) in choices.iter().enumerate() {
        let s = evaluate_event_choice_group(game, group, config);
        if s > best_score {
            best_score = s;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use umaai_core::gamedata::ActionValue;

    use super::*;
    use crate::game::{Stage, UafState};
    use crate::{UafData, testing};

    fn make_test_game(turn: i32, vital: i32) -> UafGame {
        let data = Arc::new(UafData::load(testing::data_dir()).expect("加载 UafData 失败"));
        let mut game = UafGame {
            base: Default::default(),
            persons: vec![],
            stage: Stage::Train,
            uaf: UafState::default(),
            strategy: None,
            data,
        };
        game.base.turn = turn;
        game.base.uma.vital = vital;
        game.base.uma.max_vital = 100;
        game.base.uma.motivation = 3;
        game.base.uma.five_status = [300; 5];
        game.base.uma.five_status_limit = game.data.basic_five_status_limit;
        game
    }

    #[test]
    fn select_best_event_choice_prefers_higher_value_option() {
        let game = make_test_game(20, 60);
        let low = vec![EventChoice {
            result: 0,
            prob: 100,
            value: ActionValue {
                status_pt: [5, 0, 0, 0, 0, 0],
                ..Default::default()
            },
            ..Default::default()
        }];
        let high = vec![EventChoice {
            result: 0,
            prob: 100,
            value: ActionValue {
                status_pt: [20, 10, 0, 0, 0, 40],
                vital: 20,
                motivation: 1,
                ..Default::default()
            },
            ..Default::default()
        }];
        let best = select_best_event_choice(&game, &[low, high], &UafConfig::default());
        assert_eq!(best, 1);
    }

    #[test]
    fn clinic_valuation_active_only_when_ill() {
        let mut game = make_test_game(20, 70);
        let cfg = UafConfig::default();
        assert_eq!(
            evaluate_non_train_action_with_config(
                &game,
                Action::Clinic,
                &cfg.value,
                &cfg.skill_eval
            ),
            f64::NEG_INFINITY
        );
        game.base.uma.flags.bad_trainer = true;
        let score = evaluate_non_train_action_with_config(
            &game,
            Action::Clinic,
            &cfg.value,
            &cfg.skill_eval,
        );
        assert!(score > 300.0, "生病时治病估值应显著为正: {score}");
    }

    #[test]
    fn marginal_status_weight_follows_real_1200_halving_curve() {
        let w_low = marginal_status_weight(40, 200, 2200);
        let w_pre1200 = marginal_status_weight(40, 1150, 2200);
        let w_post1200 = marginal_status_weight(40, 1220, 2200);
        let w_high = marginal_status_weight(40, 2000, 2200);
        let w_capped = marginal_status_weight(40, 2200, 2200);

        assert!(w_pre1200 > w_low, "1150 冲线斜率应高于低段托底");
        assert!(
            w_pre1200 > w_post1200,
            "1200 折半后刚过线斜率({w_post1200:.2})应低于 1200 前陡坡({w_pre1200:.2})"
        );
        assert!(
            w_high > w_post1200,
            "2000 高段斜率({w_high:.2})应高于 1220 刚过线斜率({w_post1200:.2})"
        );
        assert!((w_capped - 0.05).abs() < 1e-9, "满上限应衰减为极小值");
    }
}
