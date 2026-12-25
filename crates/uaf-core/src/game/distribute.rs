//! UAF 9 人头初始化、凉花 SSR 固有判定、互斥分布、Hint 触发与三色刷新

use anyhow::Result;
use rand::Rng;
use umasim::game::PersonType;
use umasim::game::base::BasePerson;

use super::event::cached_event_data;
use super::{Color, RyokaKind, RyokaState, UafGame};

/// SSR 都留岐凉花支援卡 ID（5 位）
pub const RYOKA_SSR_CARD_ID: u32 = 30188;
/// R 都留岐凉花支援卡 ID（5 位）
pub const RYOKA_R_CARD_ID: u32 = 10104;
/// 都留岐凉花角色 ID（非卡人头用，与 `cardDB.json` / `scenario_uaf.json` 一致）
pub const RYOKA_CHARA_ID: u32 = 9044;

impl UafGame {
    /// 初始化 UAF 人头列表（6 张支援卡 + 理事长 + 记者 + 可选非卡凉花）
    pub(crate) fn init_uaf_persons(&mut self) -> Result<()> {
        self.persons.clear();
        self.uaf.ryoka = RyokaState::default();

        // 标记卡组内 Link 卡并按卡组顺序建人头
        for card in &mut self.base.deck {
            card.is_link_card = self.data.is_link_chara(card.data.chara_id);
        }

        let persons: Vec<BasePerson> = self
            .base
            .deck
            .iter()
            .map(BasePerson::try_from)
            .collect::<Result<Vec<_>>>()?;

        for (idx, person) in persons.into_iter().enumerate() {
            if let Some(card) = self.base.deck.get(idx)
                && (card.card_id == RYOKA_SSR_CARD_ID || card.card_id == RYOKA_R_CARD_ID)
            {
                let is_ssr = card.card_id == RYOKA_SSR_CARD_ID || card.data.rarity >= 3;
                let rank = (card.rank as usize).min(4);
                let (kind, vital_bonus, status_bonus) = if is_ssr {
                    (
                        RyokaKind::Ssr,
                        self.data.friend_vital_bonus_ssr[rank] + 1e-10,
                        self.data.friend_status_bonus_ssr[rank] + 1e-10,
                    )
                } else {
                    (
                        RyokaKind::R,
                        self.data.friend_vital_bonus_r[rank] + 1e-10,
                        self.data.friend_status_bonus_r[rank] + 1e-10,
                    )
                };
                self.uaf.ryoka = RyokaState {
                    kind,
                    person_index: Some(idx),
                    stage: 0,
                    outgoing_used: 0,
                    vital_bonus,
                    status_bonus,
                    guyou_effective: false,
                };
                self.base.friend.card_id = Some(card.card_id);
            }
            self.add_person(person);
        }

        // 理事长（槽 6）与记者（槽 7，turn > 12 登场）
        self.add_person(BasePerson::yayoi());
        self.add_person(BasePerson::reporter());

        // 未携带凉花支援卡时追加非卡凉花人头（槽 8）
        if self.uaf.ryoka.kind == RyokaKind::None {
            self.add_person(BasePerson {
                person_index: 0,
                person_type: PersonType::Npc,
                train_type: -1,
                chara_id: RYOKA_CHARA_ID,
                friendship: 0,
                is_hint: false,
                card_id: None,
            });
        }

        self.base.distribution = (0..5).map(|_| Vec::with_capacity(5)).collect();
        self.check_ryoka_guyou();
        Ok(())
    }

    /// 检查并激活 SSR 凉花固有（羁绊 ≥ 60 后 6 张支援卡不在率减半）
    pub(crate) fn check_ryoka_guyou(&mut self) {
        if self.uaf.ryoka.kind != RyokaKind::Ssr || self.uaf.ryoka.guyou_effective {
            return;
        }
        if let Some(pid) = self.uaf.ryoka.person_index
            && let Some(person) = self.persons.get(pid)
            && person.friendship >= 60
        {
            self.uaf.ryoka.guyou_effective = true;
        }
    }

    /// 回合开始分布 9 人头、触发 Hint 并刷新 5 训练位三色
    ///
    /// 对应旧 `UmaAi/Game.cpp:137-270`：
    /// 1. 生涯 / URA 比赛回合不分配人头、不刷新三色；
    /// 2. 先分友人/团卡/理事长/记者（`turn > 12`）/非卡凉花，每训练位至多 1 人；
    /// 3. 再分普通支援卡，每训练位总人数上限 5；
    /// 4. 判定 Hint（黄 Buff 激活时强制全亮）；
    /// 5. 5 个训练位独立均匀随机取蓝/红/黄。
    pub(crate) fn distribute_turn(&mut self, rng: &mut impl Rng) -> Result<()> {
        self.check_ryoka_guyou();
        if self.base.distribution.len() == 5 {
            for slot in &mut self.base.distribution {
                slot.clear();
            }
        } else {
            self.base.distribution = (0..5).map(|_| Vec::with_capacity(5)).collect();
        }
        for p in &mut self.persons {
            p.is_hint = false;
        }

        if self.base.uma.is_race_turn(self.base.turn) {
            return Ok(());
        }

        let guyou = self.uaf.ryoka.guyou_effective;

        // 第一轮：友人 / 团卡 / 理事长 / 记者（每训练位至多 1 人；编成外非卡凉花不参与此互斥桶）
        // 纯栈桶（UAF 最多 9 人头，零堆分配）
        let mut buckets = [[0i32; 16]; 5];
        let mut bucket_lens = [0usize; 5];
        for (idx, p) in self.persons.iter().enumerate() {
            if p.person_type == PersonType::Reporter && self.base.turn <= 12 {
                continue;
            }
            if p.person_type == PersonType::Npc && p.chara_id == RYOKA_CHARA_ID {
                continue;
            }
            let absent_weight = match p.person_type {
                PersonType::ScenarioCard | PersonType::TeamCard | PersonType::OtherFriend => {
                    if guyou {
                        50.0
                    } else {
                        100.0
                    }
                }
                PersonType::Yayoi | PersonType::Reporter | PersonType::Npc => 200.0,
                PersonType::Card => continue,
            };
            let weights = [100.0, 100.0, 100.0, 100.0, 100.0, absent_weight];
            let slot = sample_weighted_6(&weights, rng);
            if slot < 5 && bucket_lens[slot] < buckets[slot].len() {
                buckets[slot][bucket_lens[slot]] = idx as i32;
                bucket_lens[slot] += 1;
            }
        }
        for train in 0..5 {
            let len = bucket_lens[train];
            if len > 0 {
                let pick = buckets[train][rng.random_range(0..len)];
                self.base.distribution[train].push(pick);
            }
            bucket_lens[train] = 0;
        }

        // 第二轮：普通支援卡 + 编成外非卡凉花（每训练位总人数上限 5，不与理事长/记者互斥）
        for (idx, p) in self.persons.iter().enumerate() {
            if p.person_type == PersonType::Npc && p.chara_id == RYOKA_CHARA_ID {
                // 非卡凉花按友人标准分布：单槽 1/6，总出场率 5/6 ≈ 83.3%
                let weights = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0];
                let slot = sample_weighted_6(&weights, rng);
                if slot < 5 && bucket_lens[slot] < buckets[slot].len() {
                    buckets[slot][bucket_lens[slot]] = idx as i32;
                    bucket_lens[slot] += 1;
                }
                continue;
            }
            if p.person_type != PersonType::Card {
                continue;
            }
            let deyilv = self.base.deck.get(idx).map_or(0.0, |c| {
                f64::from(c.calc_threshold_effect(&self.base.deck).deyilv).max(0.0)
            });
            let absent = if guyou { 25.0 } else { 50.0 };
            let mut weights = [100.0, 100.0, 100.0, 100.0, 100.0, absent];
            if (0..5).contains(&p.train_type) {
                weights[p.train_type as usize] += deyilv;
            }
            let slot = sample_weighted_6(&weights, rng);
            if slot < 5 && bucket_lens[slot] < buckets[slot].len() {
                buckets[slot][bucket_lens[slot]] = idx as i32;
                bucket_lens[slot] += 1;
            }
        }

        for train in 0..5 {
            let mut len = bucket_lens[train];
            let max_head = 5usize.saturating_sub(self.base.distribution[train].len());
            if len <= max_head {
                self.base.distribution[train].extend_from_slice(&buckets[train][..len]);
            } else {
                // 无放回随机抽取 max_head 人（与 Vec::swap_remove 逐位一致）
                for _ in 0..max_head {
                    let pick_idx = rng.random_range(0..len);
                    let pid = buckets[train][pick_idx];
                    len -= 1;
                    buckets[train][pick_idx] = buckets[train][len];
                    self.base.distribution[train].push(pid);
                }
            }
        }

        // Hint 触发判定（黄 Buff 生效时全员强制亮红点；常规读取缓存 constants.base_hint_rate）
        let yellow_buff = self.uaf.buff_num[2] > 0;
        let base_hint_rate = cached_event_data().map_or(0.06, |c| c.base_hint_rate);
        for train in 0..5 {
            for &pid in &self.base.distribution[train] {
                let Ok(idx) = usize::try_from(pid) else {
                    continue;
                };
                let is_card = self
                    .persons
                    .get(idx)
                    .is_some_and(|p| p.person_type == PersonType::Card);
                if !is_card {
                    continue;
                }
                let hint = if yellow_buff {
                    true
                } else {
                    let inc = self
                        .base
                        .deck
                        .get(idx)
                        .map_or(0, |c| c.card_value().hint_prob_increase);
                    let prob = (base_hint_rate * (1.0 + 0.01 * f64::from(inc))).clamp(0.0, 1.0);
                    rng.random_bool(prob)
                };
                if let Some(p) = self.persons.get_mut(idx) {
                    p.is_hint = hint;
                }
            }
        }

        // 刷新 5 训练位三色
        for c in &mut self.uaf.training_color {
            *c = Color::from_index(rng.random_range(0..3))?;
        }
        Ok(())
    }
}

/// 按 6 槽非负权重采样（`0..=4` 为训练位，`5` 为不在）
fn sample_weighted_6(weights: &[f64; 6], rng: &mut impl Rng) -> usize {
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return 5;
    }
    let mut r = rng.random_range(0.0..total);
    for (idx, &w) in weights.iter().enumerate() {
        if r < w {
            return idx;
        }
        r -= w;
    }
    5
}
