//! UAF 凉花事件、固定赛程/继承/抽奖/终局事件、缓存事件表与回合末随机事件

use std::sync::OnceLock;

use anyhow::{Result, ensure};
use rand::Rng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use umaai_core::gamedata::{EventData, TriggerType};
use umasim::game::{Game, PersonType, Trainer, sample_bucket};

use super::train::HINT_EFFICIENCY;
use super::{RyokaKind, UafGame, UafState};
use crate::config::SkillEvalConfig;
use crate::value::{marginal_status_weight, marginal_vital_value};

/// 全局只读事件与常量缓存（首次初始化，消除热路径 `Data::get()`、线性扫表与 `EventData` 克隆）
pub(crate) struct CachedEventData {
    pub(crate) event_dist: [f64; 4],
    pub(crate) hint_attr: f64,
    pub(crate) extra_train: f64,
    pub(crate) base_hint_rate: f64,
    pub(crate) max_hint_per_card: i32,
    pub(crate) hint_event_value: [[i32; 6]; 5],
    pub(crate) no_event_mask: u128,
    pub(crate) story_by_turn: Vec<Vec<&'static EventData>>,
    pub(crate) has_random_story: bool,
    pub(crate) card_events: &'static [EventData],
    pub(crate) uma_events: &'static [EventData],
    pub(crate) drop_motivation: Option<&'static EventData>,
}

/// 获取全局只读事件缓存（未初始化 `Data` 时返回 `None`）
#[inline]
pub(crate) fn cached_event_data() -> Option<&'static CachedEventData> {
    static CACHE: OnceLock<CachedEventData> = OnceLock::new();
    if let Some(c) = CACHE.get() {
        return Some(c);
    }
    let data = umaai_core::Data::get().ok()?;
    let mut no_event_mask = 0u128;
    for &t in &data.consts.no_event_turns {
        if (0..128).contains(&t) {
            no_event_mask |= 1u128 << (t as u32);
        }
    }
    let mut story_by_turn: Vec<Vec<&'static EventData>> = vec![Vec::new(); 80];
    let mut has_random_story = false;
    for ev in &data.events.story_events {
        match &ev.trigger {
            TriggerType::Random { .. } => has_random_story = true,
            TriggerType::Code => {}
            TriggerType::Fixed { turns } => {
                for &t in turns {
                    if (0..80).contains(&t) {
                        story_by_turn[t as usize].push(ev);
                    }
                }
            }
        }
    }
    let mut hint_event_value = [[0i32; 6]; 5];
    for (dst, src) in hint_event_value
        .iter_mut()
        .zip(data.consts.hint_event_value.iter())
    {
        *dst = *src;
    }
    let built = CachedEventData {
        event_dist: data.consts.get_event_distribution(),
        hint_attr: data
            .event_prob("hint_attr")
            .unwrap_or(0.167)
            .clamp(0.0, 1.0),
        extra_train: data
            .event_prob("extra_train")
            .unwrap_or(0.15)
            .clamp(0.0, 1.0),
        base_hint_rate: (data.consts.base_hint_rate / 100.0).clamp(0.0, 1.0),
        max_hint_per_card: data.consts.max_hint_per_card,
        hint_event_value,
        no_event_mask,
        story_by_turn,
        has_random_story,
        card_events: &data.events.card_events,
        uma_events: &data.events.uma_events,
        drop_motivation: data.system_event("drop_motivation").ok(),
    };
    let _ = CACHE.set(built);
    CACHE.get()
}

impl UafGame {
    /// 零克隆结算单条事件（`person_override` 用于借用静态支援卡事件时指定归属人头）
    pub(crate) fn apply_event_ref(
        &mut self,
        event: &EventData,
        person_override: Option<usize>,
        choice: usize,
        rng: &mut impl Rng,
    ) -> Result<()> {
        if let Some(result) = self.base.apply_base_event(event, choice, rng) {
            self.base.uma.update_flags(&result);
            if result.value.friendship != 0 {
                let target =
                    person_override.or_else(|| self.base.event_person_target(event, &self.persons));
                if let Some(pid) = target {
                    self.add_jiban(pid, result.value.friendship);
                }
            }
            for stat in &mut self.base.uma.five_status {
                if *stat > 1200 {
                    *stat = (*stat / 2) * 2;
                }
            }
        }
        Ok(())
    }

    /// 抽取可用支援卡连续事件下标（8001 / 8002 / 8003，各上限 5 且后段不超过前段）
    pub(crate) fn pick_card_event_index(
        &self,
        card_events_len: usize,
        rng: &mut impl Rng,
    ) -> Option<usize> {
        let t0 = *self.base.events.get(&8001).unwrap_or(&0);
        let t1 = *self.base.events.get(&8002).unwrap_or(&0);
        let t2 = *self.base.events.get(&8003).unwrap_or(&0);
        let mut avail = [0usize; 3];
        let mut alen = 0usize;
        if t0 < 5 && card_events_len > 0 {
            avail[alen] = 0;
            alen += 1;
        }
        if t1 < t0 && card_events_len > 1 {
            avail[alen] = 1;
            alen += 1;
        }
        if t2 < t1 && card_events_len > 2 {
            avail[alen] = 2;
            alen += 1;
        }
        avail[..alen].choose(rng).copied()
    }

    /// `Stage::Begin` 零克隆事件管线（行为、随机消费与 `generate_events` + `apply_event` 逐位一致）
    pub(crate) fn run_begin_events<T: Trainer<Self>>(
        &mut self,
        trainer: &T,
        decision: &mut StdRng,
        rng: &mut impl Rng,
    ) -> Result<()> {
        let turn = self.base.turn;
        let Some(cache) = cached_event_data() else {
            if turn == 24 {
                self.handle_ryoka_fixed_event();
            }
            return Ok(());
        };
        // ① 固定回合事件（O(1) 查表，零克隆）
        if !cache.has_random_story && (0..80).contains(&turn) {
            let fixed = &cache.story_by_turn[turn as usize];
            if !fixed.is_empty() {
                for &ev in fixed {
                    if !ev.choices.is_empty() {
                        let choice = trainer.select_choice(self, &ev.choices, decision)?;
                        self.apply_event_ref(ev, None, choice, rng)?;
                    }
                }
                if turn == 24 {
                    self.handle_ryoka_fixed_event();
                }
                return Ok(());
            }
        } else {
            let events = self.generate_events(rng);
            for event in events {
                if !event.choices.is_empty() {
                    let choice = trainer.select_choice(self, &event.choices, decision)?;
                    self.apply_event_ref(&event, None, choice, rng)?;
                }
            }
            if turn == 24 {
                self.handle_ryoka_fixed_event();
            }
            return Ok(());
        }
        if turn == 24 {
            self.handle_ryoka_fixed_event();
        }

        // ② 合宿与引擎禁事件回合抑制随机事件（O(1) 位掩码）
        let is_no_event =
            (0..128).contains(&turn) && ((cache.no_event_mask >> (turn as u32)) & 1) != 0;
        if turn >= 72 || UafState::is_xiahesu(turn) || is_no_event {
            return Ok(());
        }

        // ③ 随机事件分布（栈上采样，直接借用 `&'static EventData` 零克隆）
        let Ok(bucket) = sample_bucket(&cache.event_dist, rng) else {
            return Ok(());
        };
        match bucket {
            0 => {
                let mut buf = [0usize; 8];
                let mut len = 0usize;
                for (idx, p) in self.persons.iter().enumerate() {
                    if p.person_type == PersonType::Card && len < buf.len() {
                        buf[len] = idx;
                        len += 1;
                    }
                }
                let Some(&pid) = buf[..len].choose(rng) else {
                    return Ok(());
                };
                if let Some(idx) = self.pick_card_event_index(cache.card_events.len(), rng)
                    && let Some(ev) = cache.card_events.get(idx)
                    && !ev.choices.is_empty()
                {
                    let choice = trainer.select_choice(self, &ev.choices, decision)?;
                    self.apply_event_ref(ev, Some(pid), choice, rng)?;
                }
            }
            1 => {
                let mut avail = [0usize; 32];
                let mut alen = 0usize;
                for (i, e) in cache.uma_events.iter().enumerate() {
                    let ok = if let TriggerType::Random { max_time } = &e.trigger {
                        *max_time == 0 || *self.base.events.get(&e.id).unwrap_or(&0) < *max_time
                    } else {
                        true
                    };
                    if ok && alen < avail.len() {
                        avail[alen] = i;
                        alen += 1;
                    }
                }
                if let Some(&idx) = avail[..alen].choose(rng)
                    && let Some(ev) = cache.uma_events.get(idx)
                    && !ev.choices.is_empty()
                {
                    let choice = trainer.select_choice(self, &ev.choices, decision)?;
                    self.apply_event_ref(ev, None, choice, rng)?;
                }
            }
            2 => {
                if turn >= 12
                    && let Some(ev) = cache.drop_motivation
                    && !ev.choices.is_empty()
                {
                    let choice = trainer.select_choice(self, &ev.choices, decision)?;
                    self.apply_event_ref(ev, None, choice, rng)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    /// 点击凉花支援卡后的事件结算（对齐 `Game.cpp:772-799`）
    pub(crate) fn handle_ryoka_click(&mut self, rng: &mut impl Rng) {
        let Some(pid) = self.uaf.ryoka.person_index else {
            return;
        };
        if self.uaf.ryoka.stage == 0 {
            self.uaf.ryoka.stage = 1;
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
                // 第 3 段双选项均给干劲 +1：上选项「回 50 体力」vs 下选项「+45 基础速度」按实时边际分择优
                let vital_gain = (50.0 * self.uaf.ryoka.vital_bonus).floor() as i32;
                let eff_vital =
                    vital_gain.min((self.base.uma.max_vital - self.base.uma.vital).max(0));
                let vital_val = f64::from(eff_vital)
                    * marginal_vital_value(
                        self.base.turn,
                        self.base.uma.vital,
                        self.base.uma.max_vital,
                    );
                let spd_gain = (45.0 * self.uaf.ryoka.status_bonus).floor() as i32;
                let eff_spd = spd_gain.min(
                    (self.base.uma.five_status_limit[0] - self.base.uma.five_status[0]).max(0),
                );
                let spd_val = f64::from(eff_spd)
                    * marginal_status_weight(
                        self.base.turn,
                        self.base.uma.five_status[0],
                        self.base.uma.five_status_limit[0],
                    )
                    * 0.65;
                if spd_val > vital_val {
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
                // 第 5 段：75% 大成功 / 25% 成功，均给干劲 +1 与「機先の勝負」Lv1 Hint
                if rng.random_range(0..4) != 0 {
                    self.add_vital_friend(40);
                    self.add_status_friend(0, 30);
                } else {
                    self.add_vital_friend(35);
                    self.add_status_friend(0, 15);
                }
                self.base.uma.add_motivation(1);
                self.add_jiban(pid, 5);
                self.base.uma.total_hints += 1;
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

    /// 凉花固定事件（`turn = 24` 经典年新年与 `turn = 77` 终局）
    pub(crate) fn handle_ryoka_fixed_event(&mut self) {
        if self.uaf.ryoka.kind == RyokaKind::None || self.uaf.ryoka.stage < 2 {
            return;
        }
        match self.base.turn {
            24 => {
                self.base.uma.max_vital = (self.base.uma.max_vital + 4).min(120);
                self.add_vital_friend(10);
                self.base.uma.add_motivation(1);
                self.add_status_friend(0, 10);
                if let Some(pid) = self.uaf.ryoka.person_index {
                    self.add_jiban(pid, 7);
                }
                // C 新年固定给「末脚」Lv3 Hint
                self.base.uma.total_hints += 3;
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

    /// 继承结算（`turn = 29` 与 `turn = 53`，含属性、PT、上限与白因子折扣 Hint）
    fn run_inherit(&mut self, rng: &mut impl Rng) {
        let blue = self.base.inherit.blue_count;
        let extra = self.base.inherit.extra_count;
        let factor = f64::from(rng.random_range(0..65536u32)) / 65536.0 * 2.0;

        for i in 0..5 {
            self.add_uaf_status(i, blue[i] * 6);
            self.add_uaf_status(i, (factor * f64::from(extra[i])).floor() as i32);
        }
        self.base.uma.skill_pt += ((0.5 + 0.5 * factor) * f64::from(extra[5])).floor() as i32;

        // 继承白因子折扣等级（与 skill_eval 分母 inherit_skill_count 对齐，经 hint_efficiency 进位入账）
        let nominal_hints = (factor * SkillEvalConfig::default().inherit_hint_per_wave).max(0.0);
        if nominal_hints > 0.0 {
            let scaled = nominal_hints * HINT_EFFICIENCY + f64::from(self.uaf.hint_carry);
            let eff = scaled.floor().max(0.0) as i32;
            self.uaf.hint_carry = (scaled - f64::from(eff)) as f32;
            self.base.uma.total_hints += eff;
        }

        let limit_gain = self.base.inherit.inherit_limit(rng);
        for (limit, gain) in self.base.uma.five_status_limit.iter_mut().zip(limit_gain) {
            *limit += gain;
        }
    }

    /// 回合末固定事件管线（对齐 `Game.cpp:1236-1492`）
    pub(crate) fn check_fixed_events(&mut self, rng: &mut impl Rng) -> Result<()> {
        self.check_new_buff_after_level_gain();

        if self.base.uma.is_race_turn(self.base.turn) {
            if self.base.turn < 72 {
                self.run_race_reward(3, 45);
                self.add_vital(-15);
                self.base.uma.set_race(self.base.turn);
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
            }
            29 => {
                self.run_inherit(rng);
            }
            35 => {
                self.run_competition(1)?;
            }
            47 => {
                self.run_competition(2)?;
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
                // S9 后剧本事件：前 4 届运动会均综合优胜（>=12 胜）时发放「決死の覚悟」Lv1 Hint
                let four_comp_won = self.uaf.win_history[..4]
                    .iter()
                    .all(|comp| comp.iter().flat_map(|c| c.iter()).filter(|&&w| w).count() >= 12);
                if four_comp_won {
                    self.base.uma.total_hints += 1;
                }
            }
            71 => {
                self.run_competition(4)?;
            }
            73 => {
                self.run_race_reward(10, 40);
                self.add_vital(-15);
            }
            75 => {
                self.run_race_reward(10, 60);
                self.add_vital(-15);
            }
            77 => {
                self.run_race_reward(10, 80);
                self.add_vital(-15);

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
                    // 原始 PT 140 + 爆熱のキラメキ！Lv3（移除旧版 total_level >= 1200 重复折算）
                    self.base.uma.skill_pt += 140;
                    self.base.uma.total_hints += 3;
                } else if all_totally_win {
                    self.add_all_uaf_status(30);
                    // 原始 PT 90 + 爆熱のキラメキ！Lv1
                    self.base.uma.skill_pt += 90;
                    self.base.uma.total_hints += 1;
                } else {
                    self.add_all_uaf_status(20);
                    // 原始 PT 70 + バーニングソウル Lv1
                    self.base.uma.skill_pt += 70;
                    self.base.uma.total_hints += 1;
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

    /// 回合末随机事件（凉花出行解锁与熬夜负面事件；支援卡/马娘随机事件已归入 `Stage::Begin` 的 `data/events.json` 管线）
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

        // 异常状态：夜ふかし気味（每回合 25% 概率触发熬夜负面事件：-10 体力、-1 干劲）
        if self.base.uma.flags.ill.contains(umaai_core::Ill::NIGHT) && rng.random_bool(0.25) {
            self.add_vital(-10);
            self.base.uma.add_motivation(-1);
        }
    }
}
