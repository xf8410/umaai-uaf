//! UAF 训练数值预览、连击/红蓝黄 Buff、失败率与训练动作结算

use anyhow::{Result, ensure};
use rand::Rng;
use umasim::game::{Game, PersonType};

use super::distribute::RYOKA_CHARA_ID;
use super::event::cached_event_data;
use super::{Color, UafGame, UafState, Xiangtan};

/// 1..=5 同色连击基础体力消耗表（3 连击与 4 连击同为 17，5 连击为 18）
const LINK_VITAL_COST: [i32; 6] = [15, 15, 16, 17, 17, 18];
/// 灵感效率折算系数（对齐 `umaai-matsuri`：`0.92`，抵消单技能满 Lv5 重复抽中损耗）
pub(crate) const HINT_EFFICIENCY: f64 = 0.92;

/// 当回合与三色配置无关的训练预计算底座（每决策点计算 1 次，供全部相谈候选共用，零堆分配）
#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnTrainingBase {
    pub(crate) uaf_training_bonus: i32,
    pub(crate) uaf_mul: f64,
    pub(crate) card_mul: [f64; 5],
    pub(crate) bonuses: [[i32; 6]; 5],
    pub(crate) wiz_vital_bonuses: [i32; 5],
    pub(crate) vital_cost_muls: [f64; 5],
    pub(crate) fail_rate: [i32; 5],
    pub(crate) level_gain: [i32; 5],
    pub(crate) shining_num: [u8; 5],
    pub(crate) uma_mul: [f64; 6],
    pub(crate) is_xiahesu: bool,
    pub(crate) training_locked: bool,
}

/// 单个训练位在指定三色配置下的收益与体力预览（纯栈轻量结果，供打分与特征提取单趟复用）
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SingleTrainPreview {
    pub(crate) train_value: [i32; 6],
    pub(crate) train_value_lower: [i32; 6],
    pub(crate) vital_change: i32,
}

/// 当回合 5 项训练的只读预览快照（供决策、估值、CLI 面板与结算共用）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrainingPreview {
    /// 最终训练收益 `[速, 耐, 力, 根, 智, PT]`（下层与上层各 100 封顶，下层溢出并入上层，五维 1200+ 偶数对齐）
    pub train_value: [[i32; 6]; 5],
    /// 下层训练收益 `[速, 耐, 力, 根, 智, PT]`（100 封顶，五维 1200+ 偶数对齐）
    pub train_value_lower: [[i32; 6]; 5],
    /// 体力变化（UAF 训练不回体力，恒为 `<= 0`）
    pub vital_change: [i32; 5],
    /// 失败率（`0..=100`）
    pub fail_rate: [i32; 5],
    /// 各训练位成功时的竞技等级增量
    pub level_gain: [i32; 5],
    /// 各训练位彩圈人数
    pub shining_num: [u8; 5],
    /// 当前三色累计胜场提供的剧本训练加成总和（%）
    pub uaf_training_bonus: i32,
}

impl UafGame {
    /// 理事长 / 记者 / 编成外凉花按当前羁绊档位给的陪同奖励数值（`<40/60/80/80+` 对应 `2/3/4/5`）
    #[inline]
    fn npc_friendship_bonus(friendship: i32) -> i32 {
        if friendship < 40 {
            2
        } else if friendship < 60 {
            3
        } else if friendship < 80 {
            4
        } else {
            5
        }
    }

    /// 按 1200 以上不减半偶数口径折算单次正向属性增量（PT `idx == 5` 保持原值）
    fn calculate_real_status_gain(&self, idx: usize, value: i32) -> i32 {
        if idx >= 5 || value <= 0 {
            return value.max(0);
        }
        let cur = self.base.uma.five_status[idx];
        let new_val = cur + value;
        if new_val <= 1200 {
            return value;
        }
        if value == 1 {
            return 2;
        }
        (new_val / 2) * 2 - cur
    }

    /// 增减单个属性（1200 以上不减半坐标：正向直接累加并偶数对齐；负向扣减在 1200 以上按不减半 2 倍扣减）
    pub(crate) fn add_uaf_status(&mut self, idx: usize, delta: i32) {
        if idx >= 5 || delta == 0 {
            return;
        }
        let cur = self.base.uma.five_status[idx];
        let limit = self.base.uma.five_status_limit[idx];
        let mut next = if delta > 0 {
            (cur + delta).min(limit)
        } else {
            // 游戏内 1200 以上扣属性不折半，对应不减半坐标按每 1 点显示值扣 2 点
            let drop = -delta;
            if cur > 1200 {
                let above = (cur - 1200) / 2;
                if drop <= above {
                    cur - drop * 2
                } else {
                    (1200 - (drop - above)).max(1)
                }
            } else {
                (cur - drop).max(1)
            }
        };
        if next > 1200 {
            next = (next / 2) * 2;
        }
        self.base.uma.five_status[idx] = next;
    }

    /// 全五维增减同一数值
    pub(crate) fn add_all_uaf_status(&mut self, delta: i32) {
        for i in 0..5 {
            self.add_uaf_status(i, delta);
        }
    }

    /// 增减体力并夹取到 `[0, max_vital]`
    pub(crate) fn add_vital(&mut self, delta: i32) {
        self.base.uma.vital = (self.base.uma.vital + delta).clamp(0, self.base.uma.max_vital);
    }

    /// 凉花事件体力回复（乘以回复加成倍率后向下取整）
    pub(crate) fn add_vital_friend(&mut self, base: i32) {
        let gain = (f64::from(base) * self.uaf.ryoka.vital_bonus).floor() as i32;
        self.add_vital(gain);
    }

    /// 凉花事件属性/PT 加成（`idx == 5` 为 PT，其余为五维）
    pub(crate) fn add_status_friend(&mut self, idx: usize, base: i32) {
        let gain = (f64::from(base) * self.uaf.ryoka.status_bonus).floor() as i32;
        if idx == 5 {
            self.base.uma.skill_pt += gain;
        } else {
            self.add_uaf_status(idx, gain);
        }
    }

    /// 增加指定人头羁绊（正向增量且有爱娇时对卡组支援卡额外 +2，封顶 100），并同步检查凉花固有
    pub(crate) fn add_jiban(&mut self, pid: usize, delta: i32) {
        let extra = if delta > 0 && self.base.uma.flags.aijiao && pid < self.base.deck.len() {
            2
        } else {
            0
        };
        let total = delta + extra;
        if let Some(p) = self.persons.get_mut(pid) {
            p.friendship = (p.friendship + total).clamp(0, 100);
            let next_fb = p.friendship;
            if let Some(card) = self.base.deck.get_mut(pid) {
                card.friendship = next_fb;
            }
        }
        self.check_ryoka_guyou();
    }

    /// 计算当前三色累计胜场提供的 UAF 剧本训练加成总和（%）
    #[must_use]
    pub fn uaf_training_bonus(&self) -> i32 {
        let finished = UafState::competition_finished_num(self.base.turn);
        let mut total = 0;
        for c in Color::ALL {
            let (wins, _) = self.uaf.color_win_stats(c, finished);
            total += self.data.win_num_training_bonus[usize::from(wins).min(25)];
        }
        total
    }

    /// 统计当回合 5 项训练与颜色无关的卡片乘子、彩圈、等级增量与失败率（每决策点调用 1 次）
    #[must_use]
    pub(crate) fn build_turn_training_base(&self) -> TurnTrainingBase {
        let uaf_training_bonus = self.uaf_training_bonus();
        let uaf_mul = 1.0 + 0.01 * f64::from(uaf_training_bonus);
        let is_xiahesu = UafState::is_xiahesu(self.base.turn);
        let training_locked = self.uaf.locked_training.is_some();
        let fail_bias = if self.base.uma.flags.good_trainer {
            -2
        } else if self.base.uma.flags.bad_trainer {
            2
        } else {
            0
        };
        let x0 = f64::from(self.data.fail_rate_basic) * 0.1;
        let dif = (x0 - f64::from(self.base.uma.vital)).max(0.0);
        let fail_base = (0.025 * dif * dif + 1.25 * dif).clamp(0.0, 99.0);
        let not_train_bonus = if self.uaf.last_turn_not_train { 3 } else { 0 };
        let mot_diff = f64::from(self.base.uma.motivation - 3);

        let mut card_mul = [1.0f64; 5];
        let mut bonuses = [[0i32; 6]; 5];
        let mut wiz_vital_bonuses = [0i32; 5];
        let mut vital_cost_muls = [1.0f64; 5];
        let mut fail_rate = [0i32; 5];
        let mut level_gain = [0i32; 5];
        let mut shining_num = [0u8; 5];

        for train in 0..5 {
            let heads = self
                .base
                .distribution
                .get(train)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut support_card_num = 0usize;
            let mut level_card_num = 0usize;
            let mut sh = 0u8;
            let mut link_num = 0i32;
            let mut xunlian = 0i32;
            let mut ganjing = 0i32;
            let mut youqing_mul = 1.0f64;
            let mut fail_rate_mul = 1.0f64;
            let mut vital_cost_mul = 1.0f64;

            for &pid in heads {
                let Ok(idx) = usize::try_from(pid) else {
                    continue;
                };
                let Some(person) = self.persons.get(idx) else {
                    continue;
                };

                if self.data.is_link_chara(person.chara_id) {
                    link_num += 1;
                }

                if let Some(card) = self.base.deck.get(idx) {
                    support_card_num += 1;
                    level_card_num += 1;
                    let eff = card.calc_training_effect(self, train as i32);
                    xunlian += eff.xunlian;
                    ganjing += eff.ganjing;
                    for (slot, &b) in bonuses[train].iter_mut().zip(&eff.bonus) {
                        *slot += b;
                    }
                    // 引擎未实现的 uniqueEffectType = 16（如 [力]目白高峰：按加速度技能数叠属性 Bonus）
                    // 在剧本侧按 cardDB uniqueEffectParam 数据驱动渐进补算，不修改 umaai_next
                    if card.data.unique_effect_type == 16 {
                        let p = &card.data.unique_effect_param;
                        if p.len() >= 5 {
                            let cap = p[4].max(0);
                            let stacks = if self.base.turn < 12 {
                                0
                            } else if self.base.turn < 18 {
                                1
                            } else if self.base.turn < 24 {
                                2
                            } else {
                                cap
                            }
                            .min(cap);
                            let gain = stacks * p[3].max(0);
                            if gain > 0 {
                                match p[2] {
                                    3..=7 => bonuses[train][(p[2] - 3) as usize] += gain,
                                    30 => bonuses[train][5] += gain,
                                    _ => {}
                                }
                            }
                        }
                    }
                    fail_rate_mul *= 1.0 - 0.01 * f64::from(eff.fail_rate_drop);
                    vital_cost_mul *= 1.0 - 0.01 * f64::from(eff.vital_cost_drop);

                    if self.is_shining_at(idx, train) {
                        sh += 1;
                        youqing_mul *= 1.0 + 0.01 * f64::from(eff.youqing);
                        if train == 4 {
                            wiz_vital_bonuses[train] += eff.wiz_vital_bonus;
                        }
                    }
                } else if person.person_type == PersonType::Npc && person.chara_id == RYOKA_CHARA_ID
                {
                    // 编成外凉花（非卡凉花）计入参加サポカ数（查 card_num_level_bonus），不计入支援卡人数 5% 倍率
                    level_card_num += 1;
                }
            }

            let mot_factor = 1.0 + 0.1 * mot_diff * (1.0 + 0.01 * f64::from(ganjing));
            card_mul[train] = (1.0 + 0.05 * support_card_num as f64)
                * (1.0 + 0.01 * f64::from(xunlian))
                * mot_factor
                * youqing_mul;
            vital_cost_muls[train] = vital_cost_mul;
            shining_num[train] = sh;

            let base_gain = 3 + self.data.card_num_level_bonus[level_card_num.min(5)];
            let shining_scaled = if sh > 0 { base_gain * 2 } else { base_gain };
            level_gain[train] = shining_scaled + link_num + not_train_bonus;

            let f = fail_base * fail_rate_mul;
            fail_rate[train] = (f.round() as i32 + fail_bias).clamp(0, 100);
        }

        let mut uma_mul = [1.0f64; 6];
        for (slot, &bonus) in uma_mul
            .iter_mut()
            .take(5)
            .zip(&self.base.uma.five_status_bonus)
        {
            *slot = 1.0 + 0.01 * f64::from(bonus);
        }

        TurnTrainingBase {
            uaf_training_bonus,
            uaf_mul,
            card_mul,
            bonuses,
            wiz_vital_bonuses,
            vital_cost_muls,
            fail_rate,
            level_gain,
            shining_num,
            uma_mul,
            is_xiahesu,
            training_locked,
        }
    }

    /// 基于已预计算的 [`TurnTrainingBase`] 计算单个训练位在指定颜色与色数下的收益与体力变化
    #[inline]
    #[must_use]
    pub(crate) fn preview_single_train(
        &self,
        base: &TurnTrainingBase,
        train: usize,
        colors: [Color; 5],
        color_counts: [usize; 3],
    ) -> SingleTrainPreview {
        let color = colors[train].as_index();
        // 存在训练限制时不触发同色 Link 训练（强制单训口径 color_num = 1）
        let color_num = if base.training_locked {
            1
        } else {
            color_counts[color].min(5)
        };
        let level = if base.is_xiahesu {
            4
        } else {
            UafState::convert_training_level(self.uaf.training_level[color][train])
        };
        let basic = self.data.training_basic_value[color][train][level];
        let card_mul = base.card_mul[train];

        // 同色连击附加基础值：副属性 floor((link_lv + 1) / 2)（夏合宿全设施强制 Lv5 → 3），连击 SP 为 color_num
        let mut link_add = [0i32; 6];
        if color_num >= 2 {
            for (i, slot) in link_add.iter_mut().enumerate().take(5) {
                if i != train && colors[i].as_index() == color {
                    *slot = if base.is_xiahesu {
                        3
                    } else {
                        let splevel = self.uaf.training_level[color][i];
                        if splevel < 30 {
                            1
                        } else if splevel < 50 {
                            2
                        } else {
                            3
                        }
                    };
                }
            }
            link_add[5] = color_num as i32;
        }

        let link_bonus_table = if base.is_xiahesu {
            &self.data.link_num_bonus_xiahesu
        } else {
            &self.data.link_num_bonus
        };
        let link_mul = if color_num >= 2 {
            1.0 + 0.01 * f64::from(link_bonus_table[color_num])
        } else {
            1.0
        };
        let red_mul = if self.uaf.buff_num[1] > 0 {
            1.0 + 0.01 * f64::from(self.data.red_buff_bonus[color_num])
        } else {
            1.0
        };
        let blue_buff = self.uaf.buff_num[0] > 0;
        let bonus_row = &base.bonuses[train];

        let mut lower = [0i32; 6];
        let mut val = [0i32; 6];
        for i in 0..6 {
            // 先计算未截断下层值与含连击的合计基础值；0 起步连击副属性不吃支援卡 bonus 与成长率
            let (lower_raw_capped, raw_f) = if basic[i] > 0 {
                let uma_mul = base.uma_mul[i];
                let base_lower = basic[i] + bonus_row[i];
                let lower_f = f64::from(base_lower) * card_mul * uma_mul;
                let lower_capped = (lower_f.floor() as i32).clamp(0, 100);
                let total_base_f = f64::from(base_lower + link_add[i]) * card_mul * uma_mul;
                (lower_capped, total_base_f)
            } else if link_add[i] > 0 {
                (0, f64::from(link_add[i]) * card_mul)
            } else {
                (0, 0.0)
            };

            // 连击倍率、大会胜场加成与红 Buff 统一浮点连乘，之后叠加蓝 Buff
            let mut fval = raw_f * base.uaf_mul;
            if i == train {
                fval *= link_mul * red_mul;
            }
            if blue_buff {
                if i < 5 {
                    fval += f64::from(base.level_gain[i] / 2 + 1);
                } else {
                    fval += 20.0;
                }
            }

            // 下层独立 100 封顶（1200+ 偶数对齐），下层溢出自动并入上层，上层再独立 100 封顶
            let lower_real = self.calculate_real_status_gain(i, lower_raw_capped);
            let upper = (fval.floor() as i32 - lower_real).clamp(0, 100);
            let tot = lower_real + upper;
            lower[i] = lower_real;
            val[i] = self.calculate_real_status_gain(i, tot);
        }

        // 体力消耗（UAF 训练不回体力；1..=5 连击基础消耗分别为 15/16/17/17/18）
        let vital_cost_basic = (LINK_VITAL_COST[color_num] - base.wiz_vital_bonuses[train]).max(0);
        let raw_vital_change =
            -((f64::from(vital_cost_basic) * base.vital_cost_muls[train]).floor() as i32);
        let vital_change = raw_vital_change.clamp(
            -self.base.uma.vital,
            self.base.uma.max_vital - self.base.uma.vital,
        );

        SingleTrainPreview {
            train_value: val,
            train_value_lower: lower,
            vital_change,
        }
    }

    /// 在指定 5 槽颜色配置下预览全部 5 项训练的收益、体力、失败率与等级增量（纯只读，无突变）
    #[must_use]
    pub fn preview_training_with_colors(&self, colors: [Color; 5]) -> TrainingPreview {
        let base = self.build_turn_training_base();
        let mut color_counts = [0usize; 3];
        for c in colors {
            color_counts[c.as_index()] += 1;
        }
        let mut preview = TrainingPreview {
            uaf_training_bonus: base.uaf_training_bonus,
            fail_rate: base.fail_rate,
            level_gain: base.level_gain,
            shining_num: base.shining_num,
            ..TrainingPreview::default()
        };
        for train in 0..5 {
            let single = self.preview_single_train(&base, train, colors, color_counts);
            preview.train_value[train] = single.train_value;
            preview.train_value_lower[train] = single.train_value_lower;
            preview.vital_change[train] = single.vital_change;
        }
        preview
    }

    /// 预览当前盘面 5 项训练
    #[must_use]
    pub fn preview_training(&self) -> TrainingPreview {
        self.preview_training_with_colors(self.uaf.training_color)
    }

    /// 执行训练动作（含相谈、失败率判定、收益/等级/羁绊/Hint/凉花点击与 Buff 递减）
    pub(crate) fn execute_train(
        &mut self,
        train: usize,
        xiangtan: Xiangtan,
        rng: &mut impl Rng,
    ) -> Result<()> {
        ensure!(train < 5, "训练下标越界: {train}");
        self.uaf.apply_xiangtan(xiangtan)?;

        let base = self.build_turn_training_base();
        let fail_rate = base.fail_rate[train];
        let failed = fail_rate > 0 && rng.random_range(0..100) < fail_rate;

        if failed {
            let big_fail = fail_rate >= 20 && rng.random_range(0..100) < fail_rate;
            if big_fail {
                self.add_uaf_status(train, -10);
                self.add_all_uaf_status(-4);
                self.base.uma.add_motivation(-3);
                self.add_vital(10);
                self.base.uma.flags.bad_trainer = true;
                self.base.uma.flags.ill.insert(umaai_core::Ill::BAD_TRAINER);
            } else {
                self.add_uaf_status(train, -5);
                self.base.uma.add_motivation(-1);
            }
        } else {
            let colors = self.uaf.training_color;
            let mut color_counts = [0usize; 3];
            for c in colors {
                color_counts[c.as_index()] += 1;
            }
            let single = self.preview_single_train(&base, train, colors, color_counts);
            let val = single.train_value;
            for (i, &delta) in val.iter().enumerate().take(5) {
                self.add_uaf_status(i, delta);
            }
            self.base.uma.skill_pt += val[5];
            self.add_vital(single.vital_change);

            // 同色所有训练位同步提升竞技等级（封顶 100；存在训练限制时禁 Link，仅提升当前训练位）
            let sel_color = colors[train].as_index();
            if self.uaf.locked_training.is_some() {
                let next = (i32::from(self.uaf.training_level[sel_color][train])
                    + base.level_gain[train])
                    .min(100);
                self.uaf.training_level[sel_color][train] = next as u8;
            } else {
                for (i, color) in colors.iter().enumerate() {
                    if color.as_index() == sel_color {
                        let next = (i32::from(self.uaf.training_level[sel_color][i])
                            + base.level_gain[i])
                            .min(100);
                        self.uaf.training_level[sel_color][i] = next as u8;
                    }
                }
            }

            // 人头羁绊、凉花点击与 Hint 结算（纯栈缓冲，零 Vec 分配）
            let mut heads_buf = [0i32; 8];
            let mut heads_len = 0usize;
            if let Some(heads) = self.base.distribution.get(train) {
                for &pid in heads.iter().take(heads_buf.len()) {
                    heads_buf[heads_len] = pid;
                    heads_len += 1;
                }
            }
            let mut hint_candidates = [0usize; 8];
            let mut hint_len = 0usize;
            let mut clicked_ryoka = false;

            for &pid in &heads_buf[..heads_len] {
                let Ok(idx) = usize::try_from(pid) else {
                    continue;
                };
                let Some(person) = self.persons.get(idx) else {
                    continue;
                };
                let person_type = person.person_type;
                let friendship = person.friendship;
                let is_hint = person.is_hint;
                let chara_id = person.chara_id;
                match person_type {
                    PersonType::Card => {
                        if (is_hint || self.uaf.buff_num[2] > 0) && hint_len < hint_candidates.len()
                        {
                            hint_candidates[hint_len] = idx;
                            hint_len += 1;
                        }
                        self.add_jiban(idx, 7);
                    }
                    PersonType::ScenarioCard => {
                        self.add_jiban(idx, 4);
                        if self.uaf.ryoka.person_index == Some(idx) {
                            clicked_ryoka = true;
                        }
                    }
                    PersonType::Yayoi => {
                        let g = Self::npc_friendship_bonus(friendship);
                        self.base.uma.skill_pt += g;
                        self.add_jiban(idx, 7);
                    }
                    PersonType::Reporter => {
                        let g = Self::npc_friendship_bonus(friendship);
                        self.add_uaf_status(train, g);
                        self.add_jiban(idx, 9);
                    }
                    PersonType::Npc => {
                        if chara_id == RYOKA_CHARA_ID {
                            let g = Self::npc_friendship_bonus(friendship);
                            self.base.uma.skill_pt += g;
                            self.add_jiban(idx, 7);
                        } else {
                            self.add_jiban(idx, 4);
                        }
                    }
                    PersonType::TeamCard | PersonType::OtherFriend => {
                        self.add_jiban(idx, 4);
                    }
                }
            }

            if clicked_ryoka {
                self.handle_ryoka_click(rng);
            }

            if hint_len > 0 {
                let pick = hint_candidates[rng.random_range(0..hint_len)];
                self.add_jiban(pick, 5);
                let ev_cache = cached_event_data();
                let attr_prob = ev_cache.map_or(0.25, |c| c.hint_attr);
                let default_max_hint = ev_cache.map_or(60, |c| c.max_hint_per_card);
                // 黄 Buff 生效时从同一名参加卡独立抽 2 次，可出现「技能 Hint + 属性 Hint」混合结果
                let draws = if self.uaf.buff_num[2] > 0 { 2 } else { 1 };
                for _ in 0..draws {
                    let (lv, count_bonus, room, card_type) =
                        self.base.deck.get(pick).map_or((1, 0, 60, train), |c| {
                            let eff = c.calc_threshold_effect(&self.base.deck);
                            let max_per_card = self
                                .data
                                .skill_pool()
                                .card_hint_skill_count(c.card_id)
                                .filter(|&n| n > 0)
                                .map_or(default_max_hint, |n| 5 * n);
                            (
                                (1 + c.card_value().hint_level).min(5),
                                eff.hint_count_bonus.max(0),
                                (max_per_card - c.total_hints).max(0),
                                usize::try_from(c.card_type).unwrap_or(train).min(4),
                            )
                        });
                    if rng.random_bool(attr_prob) || room == 0 {
                        // 真实属性 Hint：查 constants.json 的 hint_event_value[card_type]（纯属性，不混入虚拟 PT）
                        let hv = ev_cache.map_or([0; 6], |c| c.hint_event_value[card_type]);
                        for (i, &v) in hv.iter().enumerate().take(5) {
                            if v != 0 {
                                self.add_uaf_status(i, v);
                            }
                        }
                        if hv[5] != 0 {
                            self.base.uma.skill_pt += hv[5];
                        }
                    } else {
                        // 技能 Hint：只计入 total_hints（与真实 skill_pt 严格分离）
                        // 对齐 umaai-matsuri：单卡桶按名义等级累计，总账按 hint_efficiency=0.92 确定性进位折算
                        let total_lv = lv * (1 + count_bonus);
                        let applied_nominal = total_lv.min(room);
                        if applied_nominal > 0 {
                            if let Some(card) = self.base.deck.get_mut(pick) {
                                card.total_hints += applied_nominal;
                            }
                            let scaled = f64::from(applied_nominal) * HINT_EFFICIENCY
                                + f64::from(self.uaf.hint_carry);
                            let eff = scaled.floor().max(0.0) as i32;
                            self.uaf.hint_carry = (scaled - f64::from(eff)) as f32;
                            self.base.uma.total_hints += eff;
                        }
                    }
                }
            }
            self.base.train_level_count[train] += 1;

            // 非合宿训练成功后的「追加训练（加练）」系统事件（对齐 constants.json extra_train = 0.15）
            if self.base.turn < 72
                && !base.is_xiahesu
                && let Some(ev_cache) = cached_event_data()
                && ev_cache.extra_train > 0.0
                && rng.random_bool(ev_cache.extra_train)
            {
                let has_fat = self.base.uma.flags.ill.contains(umaai_core::Ill::FAT);
                let pre_xiahesu = matches!(self.base.turn, 34 | 35 | 58 | 59);
                if has_fat || (self.base.uma.vital >= 55 && !pre_xiahesu) {
                    // 上选项：主属性 +5、理事长羁绊 +5、体力 -5，且定点治愈变胖
                    self.add_uaf_status(train, 5);
                    self.add_vital(-5);
                    if has_fat {
                        self.base.uma.flags.ill.remove(umaai_core::Ill::FAT);
                    }
                    if let Some(yayoi_idx) = self
                        .persons
                        .iter()
                        .position(|p| p.person_type == PersonType::Yayoi)
                    {
                        self.add_jiban(yayoi_idx, 5);
                    }
                } else {
                    // 下选项：休整回体 +5
                    self.add_vital(5);
                }
            }
        }

        // 训练动作后（无论成败）消耗所有生效中的三色 Buff 各 1 回合
        for b in &mut self.uaf.buff_num {
            if *b > 0 {
                *b -= 1;
            }
        }
        self.base.last_train = Some(train);
        self.uaf.last_turn_not_train = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use umasim::game::base::BasePerson;

    use super::*;
    use crate::game::Stage;
    use crate::{UafData, testing};

    fn make_clean_game() -> UafGame {
        let data = Arc::new(UafData::load(testing::data_dir()).expect("加载 UafData 失败"));
        let mut game = UafGame {
            base: Default::default(),
            persons: Vec::new(),
            stage: Stage::Train,
            uaf: UafState::default(),
            strategy: None,
            data,
        };
        game.base.turn = 10;
        game.base.uma.vital = 100;
        game.base.uma.max_vital = 100;
        game.base.uma.motivation = 5; // 绝好调 (+20%)
        game.base.uma.five_status_bonus = [20, 20, 20, 20, 20];
        game.base.distribution = vec![Vec::new(); 5];
        game
    }

    #[test]
    fn link_vital_cost_matches_spec_for_4_and_5_links() {
        let game = make_clean_game();
        let p3 = game.preview_training_with_colors([
            Color::Blue,
            Color::Blue,
            Color::Blue,
            Color::Red,
            Color::Yellow,
        ]);
        let p4 = game.preview_training_with_colors([
            Color::Blue,
            Color::Blue,
            Color::Blue,
            Color::Blue,
            Color::Yellow,
        ]);
        let p5 = game.preview_training_with_colors([Color::Blue; 5]);
        assert_eq!(p3.vital_change[0], -17);
        assert_eq!(
            p4.vital_change[0], -17,
            "4 连击基础体力消耗应与 3 连击同为 17"
        );
        assert_eq!(p5.vital_change[0], -18, "5 连击基础体力消耗应为 18");
    }

    #[test]
    fn non_card_ryoka_counts_for_level_bonus_without_5pct_card_mul() {
        let mut game = make_clean_game();
        game.base.uma.motivation = 3; // 普通 (1.0)
        game.base.uma.five_status_bonus = [0; 5];
        game.add_person(BasePerson {
            person_index: 0,
            person_type: PersonType::Npc,
            train_type: -1,
            chara_id: RYOKA_CHARA_ID,
            friendship: 0,
            is_hint: false,
            card_id: None,
        });
        game.base.distribution[0].push(0);
        let p = game.preview_training_with_colors([
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Red,
            Color::Yellow,
        ]);
        // 基础 3 + card_num_level_bonus[1] (=1) + link_num (=1) = 5
        assert_eq!(
            p.level_gain[0], 5,
            "非卡凉花应同时计入参加サポカ数(+1)与 Link(+1)"
        );
        // 青速 Lv1 基础速 12；不计 +5% 人头倍率仍为 12（若误计 +5% 在高基础时会放大）
        game.uaf.training_level[0][0] = 50; // Lv5 基础速 16，但 16 * 1.05 = 16.8 -> 16，改设绝好调 1.2: 16*1.2=19.2(19) vs 16*1.2*1.05=20.16(20)
        game.base.uma.motivation = 5;
        let p_hi = game.preview_training_with_colors([
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Red,
            Color::Yellow,
        ]);
        assert_eq!(
            p_hi.train_value[0][0], 19,
            "非卡凉花不应提供支援卡 +5% 人数训练倍率"
        );
    }

    #[test]
    fn status_over_1200_uses_unhalved_coords_and_even_alignment() {
        let mut game = make_clean_game();
        game.base.uma.five_status_limit = [2200, 1800, 1800, 1800, 1400];
        game.base.uma.five_status[0] = 1200;
        // 1200 以上正向直接累加不翻倍，奇数向下取偶
        game.add_uaf_status(0, 51);
        assert_eq!(game.base.uma.five_status[0], 1250);
        // 1200 以上负向扣减按不减半 2 倍扣（显示 1225 扣 10 显示点 -> 显示 1215 = 内部 1230）
        game.add_uaf_status(0, -10);
        assert_eq!(game.base.uma.five_status[0], 1230);
        // 跨 1200 负向扣减：显示 1202（内部 1204）扣 10 -> 显示 1192（内部 1192）
        game.base.uma.five_status[0] = 1204;
        game.add_uaf_status(0, -10);
        assert_eq!(game.base.uma.five_status[0], 1192);
    }

    #[test]
    fn lower_overflow_spills_to_upper_and_upper_caps_at_100() {
        let mut game = make_clean_game();
        game.base.turn = 72; // 5 届全胜
        game.uaf.win_history = [[[true; 5]; 3]; 5]; // +51% 大会加成
        game.uaf.training_level = [[100; 5]; 3]; // 全 Lv5
        game.uaf.buff_num[1] = 2; // 红 Buff（5 连 +60%）
        game.uaf.buff_num[0] = 2; // 蓝 Buff
        game.base.uma.five_status_bonus = [30, 0, 0, 0, 0];
        // 造一个下层即超 100 且总计超 200 的场景：借 5 连全黄速（基础 18）+ 满大会 + 红 Buff + 50 训效效果通过高倍测试
        // 无卡时基础速 18 * 1.2(绝好调) * 1.3(成长率) = 28.08 -> 下层 28
        // 合计 28.08 * 1.3(5连) * 1.51(大会) * 1.6(红Buff) + 2(蓝Buff) = 90.2 -> 下层 28 + 上层 62 = 90
        let p_mid = game.preview_training_with_colors([Color::Yellow; 5]);
        assert_eq!(p_mid.train_value_lower[0][0], 28);
        assert!(p_mid.train_value[0][0] > 85);

        // 验证极端倍率下：下层封顶 100，上层封顶 100，总值可达 200（不被旧 100 截断）
        game.base.uma.five_status_bonus = [500, 0, 0, 0, 0]; // 放大下层至 18 * 1.2 * 6.0 = 129.6 -> 下层溢出 29.6
        game.uaf.win_history = [[[false; 5]; 3]; 5];
        game.uaf.buff_num = [0; 3];
        let p_spill = game.preview_training_with_colors([
            Color::Yellow,
            Color::Blue,
            Color::Red,
            Color::Blue,
            Color::Red,
        ]);
        assert_eq!(p_spill.train_value_lower[0][0], 100, "下层应独立封顶 100");
        assert_eq!(p_spill.train_value[0][0], 129, "下层溢出 29 应并入上层");

        // 再叠 5 连 + 满大会 + 红 Buff 使上层超 100 -> 上层封顶 100，总计 200
        game.uaf.win_history = [[[true; 5]; 3]; 5];
        game.uaf.buff_num[1] = 2;
        let p_cap = game.preview_training_with_colors([Color::Yellow; 5]);
        assert_eq!(p_cap.train_value_lower[0][0], 100);
        assert_eq!(
            p_cap.train_value[0][0], 200,
            "上下层各 100 封顶，总值上限应为 200"
        );
    }

    #[test]
    fn link_substat_from_zero_scales_with_card_mul_without_uma_bonus() {
        let mut game = make_clean_game();
        // 5 蓝连击，训练 0（速度）在蓝表 Lv1 下耐力(idx=1)基础值为 0，因连击获得 +1
        // 绝好调 mot_factor = 1.2，若 ignoreBaseBonus=true，则 1 * 1.2 = 1.2 -> floor = 1
        // 把耐力等级推到 50 级 -> link_add = 3，3 * 1.2 = 3.6 -> floor = 3（若误乘 1.2 成长率会变成 4.32 -> 4）
        game.uaf.training_level[0][1] = 50;
        let p = game.preview_training_with_colors([Color::Blue; 5]);
        assert_eq!(
            p.train_value[0][1], 3,
            "0 起步连击副属性应吃 card_mul 但不吃马娘成长率"
        );
    }

    #[test]
    fn xiahesu_forces_lv5_link_substat_add() {
        let mut game = make_clean_game();
        game.base.turn = 36; // 经典年夏合宿
        game.uaf.training_level[0][1] = 10; // 低竞技等级在夏合宿仍按 Lv5 折算 link_add = 3
        let p = game.preview_training_with_colors([Color::Blue; 5]);
        // 耐力在蓝速 Lv5 基础值为 0，夏合宿 link_add = 3，乘绝好调 1.2 -> floor(3.6) = 3
        assert_eq!(
            p.train_value[0][1], 3,
            "夏合宿期间连击副属性基础值应按设施 Lv5 取 3"
        );
    }
}
