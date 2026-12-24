//! UAF 凉花事件、固定赛程/继承/抽奖/终局事件与回合末随机事件

use anyhow::{Result, ensure};
use rand::Rng;
use umasim::game::PersonType;

use super::{RyokaKind, UafGame};

/// 模拟支援卡随机事件的基础属性/PT 强度（对齐旧 `UmaAi/Game.cpp`）
const SUPPORT_EVENT_STRENGTH: i32 = 20;
/// 模拟支援卡随机事件每回合触发概率（对齐 `GameConstants::EventProb`）
const SUPPORT_EVENT_PROB: f64 = 0.25;

impl UafGame {
    /// 点击凉花支援卡后的事件结算（对齐 `Game.cpp:772-799`）
    pub(crate) fn handle_ryoka_click(&mut self, rng: &mut impl Rng) {
        let Some(pid) = self.uaf.ryoka.person_index else {
            return;
        };
        if self.uaf.ryoka.stage == 0 {
            self.uaf.ryoka.stage = 1;
            self.base.uma.max_vital = (self.base.uma.max_vital + 4).min(120);
            self.add_status_friend(0, 5);
            self.add_status_friend(4, 5);
            self.add_jiban(pid, 10);
            self.base.uma.add_motivation(1);
        } else {
            // 40% 概率触发小事件，60% 不触发
            if rng.random_range(0..5) < 3 {
                return;
            }
            self.add_jiban(pid, 5);
            self.add_vital_friend(7);
            if rng.random_range(0..10) == 0 {
                self.base.uma.add_motivation(1);
            }
        }
    }

    /// 凉花出行解锁事件（对齐 `Game.cpp:762-771`）
    pub(crate) fn handle_ryoka_unlock(&mut self) {
        let Some(pid) = self.uaf.ryoka.person_index else {
            return;
        };
        self.base.uma.max_vital = (self.base.uma.max_vital + 4).min(120);
        self.add_vital_friend(20);
        self.base.uma.add_motivation(1);
        self.add_jiban(pid, 5);
        self.uaf.ryoka.stage = 2;
    }

    /// 凉花 5 段出行结算（对齐 `Game.cpp:698-761`）
    pub(crate) fn handle_ryoka_outgoing(&mut self, rng: &mut impl Rng) -> Result<()> {
        ensure!(
            self.uaf.ryoka.kind != RyokaKind::None
                && self.uaf.ryoka.stage >= 2
                && self.uaf.ryoka.outgoing_used < 5,
            "凉花出行未解锁或已用尽"
        );
        let Some(pid) = self.uaf.ryoka.person_index else {
            return Ok(());
        };

        match self.uaf.ryoka.outgoing_used {
            0 => {
                self.add_vital_friend(35);
                self.base.uma.add_motivation(1);
                self.add_status_friend(0, 15);
                self.add_jiban(pid, 5);
            }
            1 => {
                self.add_vital_friend(30);
                self.base.uma.add_motivation(1);
                self.add_status_friend(0, 10);
                self.add_status_friend(4, 10);
                self.add_jiban(pid, 5);
            }
            2 => {
                // 第 3 段双选项均给干劲 +1：上选项「回 50 体力」vs 下选项「+45 基础速度（满破 +54 速）」
                let vital_headroom = self.base.uma.max_vital - self.base.uma.vital;
                let spd_headroom =
                    self.base.uma.five_status_limit[0] - self.base.uma.five_status[0];
                if vital_headroom < 25 && spd_headroom >= 35 {
                    self.add_status_friend(0, 45);
                } else {
                    self.add_vital_friend(50);
                }
                self.base.uma.add_motivation(1);
                self.add_jiban(pid, 7);
            }
            3 => {
                self.add_vital_friend(30);
                self.base.uma.add_motivation(1);
                self.add_status_friend(0, 25);
                self.add_jiban(pid, 5);
            }
            4 => {
                // 第 5 段：75% 大成功 / 25% 成功
                if rng.random_range(0..4) != 0 {
                    self.add_vital_friend(40);
                    self.base.uma.add_motivation(1);
                    self.add_status_friend(0, 30);
                    self.add_jiban(pid, 5);
                    self.base.uma.skill_pt += 72;
                } else {
                    self.add_vital_friend(35);
                    self.add_status_friend(0, 15);
                    self.add_jiban(pid, 5);
                    self.base.uma.skill_pt += 40;
                }
            }
            other => anyhow::bail!("未知凉花出行段数: {other}"),
        }

        // 每次凉花出行：全 15 项竞技等级 +1（封顶 100）
        for color in &mut self.uaf.training_level {
            for lv in color {
                *lv = (*lv).saturating_add(1).min(100);
            }
        }
        self.uaf.ryoka.outgoing_used += 1;
        Ok(())
    }

    /// 凉花固定事件（`turn = 23` 年末与 `turn = 77` 终局，对齐 `Game.cpp:801-835`）
    pub(crate) fn handle_ryoka_fixed_event(&mut self) {
        if self.uaf.ryoka.kind == RyokaKind::None || self.uaf.ryoka.stage < 2 {
            return;
        }
        match self.base.turn {
            23 => {
                self.base.uma.max_vital = (self.base.uma.max_vital + 4).min(120);
                self.add_vital_friend(10);
                self.base.uma.add_motivation(1);
                self.add_status_friend(0, 10);
                if let Some(pid) = self.uaf.ryoka.person_index {
                    self.add_jiban(pid, 7);
                }
                self.base.uma.skill_pt += 40;
            }
            77 => {
                if self.uaf.ryoka.outgoing_used >= 5 {
                    self.add_status_friend(0, 30);
                    self.add_status_friend(4, 30);
                    self.add_status_friend(5, 45);
                } else {
                    self.add_status_friend(0, 25);
                    self.add_status_friend(4, 25);
                    self.add_status_friend(5, 35);
                }
            }
            _ => {}
        }
    }

    /// 发放比赛属性与 PT 奖励（按 `1 + 0.01 * race_bonus` 向下取整）
    pub(crate) fn run_race_reward(&mut self, basic_status: i32, basic_pt: i32) {
        let mul = 1.0 + 0.01 * f64::from(self.base.uma.race_bonus);
        let stat = (f64::from(basic_status) * mul).floor() as i32;
        let pt = (f64::from(basic_pt) * mul).floor() as i32;
        self.add_all_uaf_status(stat);
        self.base.uma.skill_pt += pt;
    }

    /// 继承结算（`turn = 29` 与 `turn = 53`，对齐 `Game.cpp:1270-1288`）
    fn run_inherit(&mut self, rng: &mut impl Rng) {
        let blue = self.base.inherit.blue_count;
        let extra = self.base.inherit.extra_count;
        let factor = f64::from(rng.random_range(0..65536u32)) / 65536.0 * 2.0;

        for (i, &b) in blue.iter().enumerate().take(5) {
            self.add_uaf_status(i, b * 6);
            self.add_uaf_status(i, (factor * f64::from(extra[i])).floor() as i32);
        }
        self.base.uma.skill_pt += ((0.5 + 0.5 * factor) * f64::from(extra[5])).floor() as i32;

        for (i, &b) in blue.iter().enumerate().take(5) {
            self.base.uma.five_status_limit[i] += b * 2;
            self.base.uma.five_status_limit[i] += rng.random_range(0..8);
        }
    }

    /// 回合末固定事件管线（对齐 `Game.cpp:1236-1492`）
    pub(crate) fn check_fixed_events(&mut self, rng: &mut impl Rng) -> Result<()> {
        self.check_new_buff_after_level_gain();

        if self.base.uma.is_race_turn(self.base.turn) {
            if self.base.turn < 72 {
                self.run_race_reward(3, 45);
                if let Some(yayoi_idx) = self
                    .persons
                    .iter()
                    .position(|p| p.person_type == PersonType::Yayoi)
                {
                    self.add_jiban(yayoi_idx, 4);
                }
            }
            self.uaf.last_turn_not_train = true;
        }

        match self.base.turn {
            11 => {
                // 出道战后相谈重置为 3
                self.uaf.xiangtan_remain = 3;
            }
            23 => {
                self.run_competition(0)?;
                let vital_space = self.base.uma.max_vital - self.base.uma.vital;
                self.handle_ryoka_fixed_event();
                if vital_space >= 20 {
                    self.add_vital(20);
                } else {
                    self.add_all_uaf_status(5);
                }
            }
            29 => {
                self.run_inherit(rng);
            }
            35 => {
                self.run_competition(1)?;
            }
            47 => {
                self.run_competition(2)?;
                if self.base.uma.max_vital - self.base.uma.vital >= 30 {
                    self.add_vital(30);
                } else {
                    self.add_all_uaf_status(8);
                }
            }
            48 => {
                // 福引抽奖
                let rd = rng.random_range(0..100);
                if rd < 16 {
                    self.add_vital(30);
                    self.add_all_uaf_status(10);
                    self.base.uma.add_motivation(2);
                } else if rd < 43 {
                    self.add_vital(20);
                    self.add_all_uaf_status(5);
                    self.base.uma.add_motivation(1);
                } else if rd < 89 {
                    self.add_vital(20);
                } else {
                    self.base.uma.add_motivation(-1);
                }
            }
            49 | 70 => {
                self.base.uma.skill_score += 170;
            }
            53 => {
                self.run_inherit(rng);
                let yayoi_fb = self
                    .persons
                    .iter()
                    .find(|p| p.person_type == PersonType::Yayoi)
                    .map_or(0, |p| p.friendship);
                if yayoi_fb >= 60 {
                    self.base.uma.skill_score += 170;
                    self.base.uma.add_motivation(1);
                } else {
                    self.add_vital(-5);
                    self.base.uma.skill_pt += 25;
                }
            }
            59 => {
                self.run_competition(3)?;
            }
            65 => {
                self.base.uma.add_motivation(1);
                self.base.uma.skill_pt += 5;
                // S9 后固定剧本 Hint（決死の覚悟 Lv1）
                self.base.uma.total_hints += 1;
            }
            71 => {
                self.run_competition(4)?;
            }
            73 => {
                self.run_race_reward(10, 40);
            }
            75 => {
                self.run_race_reward(10, 60);
            }
            77 => {
                self.run_race_reward(10, 80);

                // 记者羁绊终局奖励
                let reporter_fb = self
                    .persons
                    .iter()
                    .find(|p| p.person_type == PersonType::Reporter)
                    .map_or(0, |p| p.friendship);
                if reporter_fb >= 80 {
                    self.add_all_uaf_status(5);
                    self.base.uma.skill_pt += 20;
                } else if reporter_fb >= 60 {
                    self.add_all_uaf_status(3);
                    self.base.uma.skill_pt += 10;
                } else if reporter_fb >= 40 {
                    self.base.uma.skill_pt += 10;
                } else {
                    self.base.uma.skill_pt += 5;
                }

                // 5 届运动会全胜 / 全综合优胜终局结算
                let mut all_win = true;
                let mut all_totally_win = true;
                for comp in &self.uaf.win_history {
                    let wins: usize = comp.iter().flat_map(|c| c.iter()).filter(|&&w| w).count();
                    if wins < 15 {
                        all_win = false;
                    }
                    if wins < 12 {
                        all_totally_win = false;
                    }
                }
                if all_win {
                    self.add_all_uaf_status(55);
                    // 原始 PT 140 + 爆熱のキラメキ！Lv3（避免与旧版 +40 PT 折算重复计价）
                    self.base.uma.skill_pt += 140;
                    self.base.uma.total_hints += 3;
                } else if all_totally_win {
                    self.add_all_uaf_status(30);
                    // 原始 PT 90 + 爆熱のキラメキ！Lv1
                    self.base.uma.skill_pt += 90;
                    self.base.uma.total_hints += 1;
                } else {
                    self.add_all_uaf_status(20);
                    self.base.uma.skill_pt += 70;
                }

                // 15 项总等级 1200 档
                if self.uaf.total_level() >= 1200 {
                    self.base.uma.skill_pt += 60;
                } else {
                    self.base.uma.skill_pt += 20;
                }

                // 凉花终局固定事件与结尾基础奖励
                self.handle_ryoka_fixed_event();
                self.add_all_uaf_status(5);
                self.base.uma.skill_pt += 30;
            }
            _ => {}
        }
        Ok(())
    }

    /// 回合末随机事件（凉花解锁、支援卡/育成马随机事件，对齐 `Game.cpp:1494-1586`）
    pub(crate) fn check_random_events(&mut self, rng: &mut impl Rng) {
        if self.base.turn >= 72 {
            return;
        }

        // 凉花出行解锁判定
        if self.uaf.ryoka.kind != RyokaKind::None
            && self.uaf.ryoka.stage == 1
            && let Some(pid) = self.uaf.ryoka.person_index
        {
            let fb = self.persons.get(pid).map_or(0, |p| p.friendship);
            let prob = if fb >= 60 {
                self.data.friend_unlock_prob_high
            } else {
                self.data.friend_unlock_prob_low
            };
            if rng.random_bool(prob.clamp(0.0, 1.0)) {
                self.handle_ryoka_unlock();
            }
        }

        // 支援卡随机事件
        if !self.base.deck.is_empty() && rng.random_bool(SUPPORT_EVENT_PROB) {
            let card = rng.random_range(0..self.base.deck.len());
            self.add_jiban(card, 5);
            let stat = rng.random_range(0..5);
            self.add_uaf_status(stat, SUPPORT_EVENT_STRENGTH);
            self.base.uma.skill_pt += SUPPORT_EVENT_STRENGTH;

            let mot_prob = (0.4 * (1.0 - f64::from(self.base.turn) / 78.0)).clamp(0.0, 1.0);
            if rng.random_bool(mot_prob) {
                self.base.uma.add_motivation(1);
            }
            if rng.random_bool(0.5) {
                self.add_vital(10);
            } else if rng.random_bool(0.03) {
                self.add_vital(-10);
            }
            if rng.random_bool(0.03) {
                self.base.uma.flags.positive_thinking_count += 1;
            }
        }

        // 育成马随机事件
        if rng.random_bool(0.10) {
            self.add_all_uaf_status(3);
        }
        if rng.random_bool(0.10) {
            self.add_vital(5);
        }
        if rng.random_bool(0.02) {
            self.add_vital(10);
        }
        if rng.random_bool(0.02) {
            self.base.uma.add_motivation(1);
        }
        if rng.random_bool(0.04) {
            self.base.uma.add_motivation(-1);
        }

        // 异常状态：夜ふかし気味（每回合 25% 概率触发熬夜负面事件：-10 体力、-1 干劲）
        if self.base.uma.flags.ill.contains(umaai_core::Ill::NIGHT) && rng.random_bool(0.25) {
            self.add_vital(-10);
            self.base.uma.add_motivation(-1);
        }
    }
}
