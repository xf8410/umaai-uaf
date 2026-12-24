//! UAF 训练数值预览、连击/红蓝黄 Buff、失败率与训练动作结算

use anyhow::{Result, ensure};
use rand::Rng;
use umasim::game::PersonType;

use super::distribute::RYOKA_CHARA_ID;
use super::{Color, UafGame, UafState, Xiangtan};

/// 1..=5 同色连击基础体力消耗表（3 连击与 4 连击同为 17，5 连击为 18）
const LINK_VITAL_COST: [i32; 6] = [15, 15, 16, 17, 17, 18];

/// 当回合 5 项训练的只读预览快照（供决策、估值、CLI 面板与结算共用）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrainingPreview {
    /// 最终训练收益 `[速, 耐, 力, 根, 智, PT]`（已含连击、胜场加成、红/蓝 Buff 与 100 封顶）
    pub train_value: [[i32; 6]; 5],
    /// 下层训练收益 `[速, 耐, 力, 根, 智, PT]`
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
    /// 增减单个属性（处理 1200 以上翻倍与上下限夹取）
    pub(crate) fn add_uaf_status(&mut self, idx: usize, delta: i32) {
        if idx >= 5 || delta == 0 {
            return;
        }
        let cur = self.base.uma.five_status[idx];
        let limit = self.base.uma.five_status_limit[idx];
        let next = if delta > 0 {
            let real = if cur >= 1200 {
                delta * 2
            } else if cur + delta > 1200 {
                (1200 - cur) + (cur + delta - 1200) * 2
            } else {
                delta
            };
            (cur + real).min(limit)
        } else {
            let real = if cur > 1200 { delta * 2 } else { delta };
            (cur + real).max(1)
        };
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

    /// 增加指定人头羁绊（爱娇对卡组支援卡额外 +2，封顶 100），并同步检查凉花固有
    pub(crate) fn add_jiban(&mut self, pid: usize, delta: i32) {
        let extra = if self.base.uma.flags.aijiao && pid < self.base.deck.len() {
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

    /// 在指定 5 槽颜色配置下预览全部 5 项训练的收益、体力、失败率与等级增量（纯只读，无突变）
    #[must_use]
    pub fn preview_training_with_colors(&self, colors: [Color; 5]) -> TrainingPreview {
        let mut preview = TrainingPreview {
            uaf_training_bonus: self.uaf_training_bonus(),
            ..TrainingPreview::default()
        };

        let mut color_counts = [0usize; 3];
        for c in colors {
            color_counts[c.as_index()] += 1;
        }

        // 第一遍：统计各训练位人头、彩圈、Link 数、等级增量与卡片乘子参数
        let mut card_nums = [0usize; 5];
        let mut xunlians = [0i32; 5];
        let mut ganjings = [0i32; 5];
        let mut youqing_muls = [1.0f64; 5];
        let mut bonuses = [[0i32; 6]; 5];
        let mut wiz_vital_bonuses = [0i32; 5];
        let mut fail_rate_muls = [1.0f64; 5];
        let mut vital_cost_muls = [1.0f64; 5];

        for train in 0..5 {
            let heads = self
                .base
                .distribution
                .get(train)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut card_num = 0usize;
            let mut shining_num = 0u8;
            let mut link_num = 0i32;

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
                    card_num += 1;
                    let eff = card.calc_threshold_effect(&self.base.deck);
                    xunlians[train] += eff.xunlian;
                    ganjings[train] += eff.ganjing;
                    for (slot, &b) in bonuses[train].iter_mut().zip(&eff.bonus) {
                        *slot += b;
                    }
                    fail_rate_muls[train] *= 1.0 - 0.01 * f64::from(eff.fail_rate_drop);
                    vital_cost_muls[train] *= 1.0 - 0.01 * f64::from(eff.vital_cost_drop);

                    let is_shining = person.person_type == PersonType::Card
                        && person.train_type == train as i32
                        && person.friendship >= 80;
                    if is_shining {
                        shining_num += 1;
                        youqing_muls[train] *= 1.0 + 0.01 * f64::from(eff.youqing);
                        if train == 4 {
                            wiz_vital_bonuses[train] += eff.wiz_vital_bonus;
                        }
                    }
                } else if person.person_type == PersonType::Npc && person.chara_id == RYOKA_CHARA_ID
                {
                    // 编成外凉花（非卡凉花）计入参加サポカ数，影响 card_num_level_bonus 查表与人头倍率
                    card_num += 1;
                }
            }

            card_nums[train] = card_num;
            preview.shining_num[train] = shining_num;

            let base_gain = 3 + self.data.card_num_level_bonus[card_num.min(5)];
            let shining_scaled = if shining_num > 0 {
                base_gain * 2
            } else {
                base_gain
            };
            let not_train_bonus = if self.uaf.last_turn_not_train { 3 } else { 0 };
            preview.level_gain[train] = shining_scaled + link_num + not_train_bonus;
        }

        let is_xiahesu = UafState::is_xiahesu(self.base.turn);
        let link_bonus_table = if is_xiahesu {
            &self.data.link_num_bonus_xiahesu
        } else {
            &self.data.link_num_bonus
        };
        let uaf_mul = 1.0 + 0.01 * f64::from(preview.uaf_training_bonus);
        let fail_bias = if self.base.uma.flags.good_trainer {
            -2
        } else if self.base.uma.flags.bad_trainer {
            2
        } else {
            0
        };
        let x0 = f64::from(self.data.fail_rate_basic) * 0.1;

        // 第二遍：计算 5 项训练的上下层收益、体力变化与失败率
        for train in 0..5 {
            let color = colors[train].as_index();
            let color_num = color_counts[color].min(5);
            let level = if is_xiahesu {
                4
            } else {
                UafState::convert_training_level(self.uaf.training_level[color][train])
            };
            let basic = self.data.training_basic_value[color][train][level];

            let mot_factor = 1.0
                + 0.1
                    * f64::from(self.base.uma.motivation - 3)
                    * (1.0 + 0.01 * f64::from(ganjings[train]));
            let card_mul = (1.0 + 0.05 * card_nums[train] as f64)
                * (1.0 + 0.01 * f64::from(xunlians[train]))
                * mot_factor
                * youqing_muls[train];

            // 同色连击附加基础值：副属性 floor((link_lv + 1) / 2)（夏合宿全设施强制 Lv5 → 3），连击 SP 为 color_num - 1
            let mut link_add = [0i32; 6];
            if color_num >= 2 {
                for (i, slot) in link_add.iter_mut().enumerate().take(5) {
                    if i != train && colors[i].as_index() == color {
                        *slot = if is_xiahesu {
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
                link_add[5] = (color_num - 1) as i32;
            }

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

            let mut lower = [0i32; 6];
            let mut val = [0i32; 6];
            for i in 0..6 {
                // 先将连击基础值并入基础值再乘 card_mul；若原基础值为 0（因连击从 0 变正），不吃支援卡 bonus 与成长率
                let raw_f = if basic[i] > 0 {
                    let uma_mul = if i < 5 {
                        1.0 + 0.01 * f64::from(self.base.uma.five_status_bonus[i])
                    } else {
                        1.0
                    };
                    let base_lower = basic[i] + bonuses[train][i];
                    lower[i] = (f64::from(base_lower) * card_mul * uma_mul)
                        .floor()
                        .clamp(0.0, 100.0) as i32;
                    f64::from(base_lower + link_add[i]) * card_mul * uma_mul
                } else if link_add[i] > 0 {
                    f64::from(link_add[i]) * card_mul
                } else {
                    0.0
                };

                // 连击倍率、大会胜场加成与红 Buff 统一浮点连乘，之后叠加蓝 Buff 再一次性截断取整
                let mut fval = raw_f * uaf_mul;
                if i == train {
                    fval *= link_mul * red_mul;
                }
                if self.uaf.buff_num[0] > 0 {
                    if i < 5 {
                        fval += f64::from(preview.level_gain[i] / 2 + 1);
                    } else {
                        fval += 20.0;
                    }
                }
                val[i] = fval.floor().clamp(0.0, 100.0) as i32;
            }
            preview.train_value_lower[train] = lower;
            preview.train_value[train] = val;

            // 体力消耗（UAF 训练不回体力；1..=5 连击基础消耗分别为 15/16/17/17/18）
            let vital_cost_basic = (LINK_VITAL_COST[color_num] - wiz_vital_bonuses[train]).max(0);
            let raw_vital_change =
                -((f64::from(vital_cost_basic) * vital_cost_muls[train]).floor() as i32);
            preview.vital_change[train] = raw_vital_change.clamp(
                -self.base.uma.vital,
                self.base.uma.max_vital - self.base.uma.vital,
            );

            // 失败率二次公式
            let dif = (x0 - f64::from(self.base.uma.vital)).max(0.0);
            let f = (0.025 * dif * dif + 1.25 * dif).clamp(0.0, 99.0) * fail_rate_muls[train];
            preview.fail_rate[train] = (f.round() as i32 + fail_bias).clamp(0, 100);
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

        let preview = self.preview_training();
        let fail_rate = preview.fail_rate[train];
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
            let val = preview.train_value[train];
            for (i, &delta) in val.iter().enumerate().take(5) {
                self.add_uaf_status(i, delta);
            }
            self.base.uma.skill_pt += val[5];
            self.add_vital(preview.vital_change[train]);

            // 同色所有训练位同步提升竞技等级（封顶 100）
            let sel_color = self.uaf.training_color[train].as_index();
            for i in 0..5 {
                if self.uaf.training_color[i].as_index() == sel_color {
                    let next = (i32::from(self.uaf.training_level[sel_color][i])
                        + preview.level_gain[i])
                        .min(100);
                    self.uaf.training_level[sel_color][i] = next as u8;
                }
            }

            // 人头羁绊、凉花点击与 Hint 结算
            let heads = self
                .base
                .distribution
                .get(train)
                .cloned()
                .unwrap_or_default();
            let mut hint_candidates = Vec::new();
            let mut clicked_ryoka = false;

            for pid in heads {
                let Ok(idx) = usize::try_from(pid) else {
                    continue;
                };
                let Some(person) = self.persons.get(idx) else {
                    continue;
                };
                match person.person_type {
                    PersonType::Card => {
                        if person.is_hint {
                            hint_candidates.push(idx);
                        }
                        self.add_jiban(idx, 7);
                    }
                    PersonType::ScenarioCard => {
                        self.add_jiban(idx, 4);
                        if self.uaf.ryoka.person_index == Some(idx) {
                            clicked_ryoka = true;
                        }
                    }
                    PersonType::TeamCard
                    | PersonType::OtherFriend
                    | PersonType::Yayoi
                    | PersonType::Reporter
                    | PersonType::Npc => {
                        self.add_jiban(idx, 4);
                    }
                }
            }

            if clicked_ryoka {
                self.handle_ryoka_click(rng);
            }

            if !hint_candidates.is_empty() {
                let pick = hint_candidates[rng.random_range(0..hint_candidates.len())];
                self.add_jiban(pick, 5);
                // 黄 Buff 生效时从同一名参加卡独立抽 2 次，可出现「技能 Hint + 属性」混合结果
                let draws = if self.uaf.buff_num[2] > 0 { 2 } else { 1 };
                for _ in 0..draws {
                    if rng.random_range(0..2) == 0 {
                        // 技能 Hint
                        let lv = self
                            .base
                            .deck
                            .get(pick)
                            .map_or(1, |c| c.card_value().hint_level.max(1));
                        self.base.uma.total_hints += lv;
                    } else {
                        // 属性 Hint
                        let hb = self
                            .base
                            .deck
                            .get(pick)
                            .map_or([0; 6], |c| c.card_value().hint_bonus);
                        if hb.iter().all(|&v| v == 0) {
                            self.add_uaf_status(train, 6);
                            self.base.uma.skill_pt += 5;
                        } else {
                            for (i, &v) in hb.iter().enumerate().take(5) {
                                self.add_uaf_status(i, v);
                            }
                            self.base.uma.skill_pt += hb[5];
                        }
                    }
                }
            }
        }

        // 训练动作后（无论成败）消耗所有生效中的三色 Buff 各 1 回合
        for b in &mut self.uaf.buff_num {
            if *b > 0 {
                *b -= 1;
            }
        }
        self.base.train_level_count[train] += 1;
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
    fn non_card_ryoka_counts_for_both_link_and_card_num_level_bonus() {
        let mut game = make_clean_game();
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
