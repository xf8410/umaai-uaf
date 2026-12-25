//! 契约 impl（`Game` / `TrainingValueSource` / `FlatSearchGame`）
//!
//! 契约 trait 的 impl 必须整体落在同一文件；Phase 4（M0）后将 `FlatSearchGame` 整体迁至 `search/game.rs`。

use anyhow::{Result, anyhow};
use rand::Rng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use umaai_core::gamedata::EventData;
use umasim::game::base::BasePerson;
use umasim::game::{
    Game, PersonType, ScoreParts, StageId, SupportCard, Trainer, TrainingBasicTable,
    TrainingValueSource, Uma, sample_bucket,
};

use super::{Action, MAX_ACTION_TYPE, Stage, UafGame, UafState};
use crate::MAX_TURN;

impl TrainingValueSource for UafGame {
    fn training_basic_table(&self) -> &TrainingBasicTable {
        self.data.default_training_table()
    }
}

impl Game for UafGame {
    type Person = BasePerson;
    type Action = Action;

    fn turn(&self) -> i32 {
        self.base.turn
    }

    fn max_turn(&self) -> i32 {
        MAX_TURN
    }

    fn rule_master(&self) -> Option<u64> {
        self.base.master()
    }

    fn set_rule_master(&mut self, master: u64) {
        self.base.init_rule_streams(master);
        self.reset_strategy_stream();
    }

    fn stage(&self) -> StageId {
        self.stage.into()
    }

    fn next(&mut self) -> bool {
        if let Some(stage) = self.stage.next() {
            self.stage = stage;
        } else if self.turn < self.max_turn() {
            self.turn += 1;
            self.stage = Stage::Begin;
            self.uaf.locked_training = None;
            self.base.reset_rule_streams();
            self.reset_strategy_stream();
            return self.base.check_free_race();
        } else {
            return false;
        }
        true
    }

    fn run_stage<T: Trainer<Self>>(&mut self, trainer: &T, decision: &mut StdRng) -> Result<()> {
        let mut streams = self.base.take_rule_streams()?;
        let Some(mut strategy) = self.strategy else {
            return Err(anyhow!(
                "策略流缺失：主种子已注入但策略流未派生，应先调用 set_rule_master"
            ));
        };
        let res = self.stage_body(trainer, decision, &mut streams, &mut strategy);
        self.base.put_rule_streams(streams);
        self.strategy = Some(strategy);
        res
    }

    fn list_actions(&self) -> Result<Vec<Self::Action>> {
        let mut buf = [Action::Rest; MAX_ACTION_TYPE];
        let len = self.list_actions_into(&mut buf);
        Ok(buf[..len].to_vec())
    }

    fn generate_events(&self, rng: &mut impl Rng) -> Vec<EventData> {
        let Ok(data) = umaai_core::Data::get() else {
            return Vec::new();
        };
        // ① 引擎通用固定事件（开局、新年、继承）优先；命中时不抽随机事件
        let fixed = self.list_turn_events(&data.events.story_events);
        if !fixed.is_empty() {
            return fixed;
        }
        // ② 合宿与引擎禁事件回合抑制随机事件
        let turn = self.base.turn;
        if turn >= 72 || UafState::is_xiahesu(turn) || data.consts.no_event_turns.contains(&turn) {
            return Vec::new();
        }
        // ③ 对齐 umaai-matsuri 的随机事件分布（支援卡连续 / 马娘事件含通用切 / 掉心情）
        let dist = data.consts.get_event_distribution();
        let Ok(bucket) = sample_bucket(&dist, rng) else {
            return Vec::new();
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
                    return Vec::new();
                };
                if let Some(idx) = self.pick_card_event_index(data.events.card_events.len(), rng)
                    && let Some(mut ev) = data.events.card_events.get(idx).cloned()
                {
                    ev.person_index = Some(pid as i32);
                    vec![ev]
                } else {
                    Vec::new()
                }
            }
            1 => self
                .base
                .random_select_event(&data.events.uma_events, rng)
                .into_iter()
                .collect(),
            2 => {
                if turn >= 12 {
                    data.system_event("drop_motivation")
                        .ok()
                        .cloned()
                        .into_iter()
                        .collect()
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        }
    }

    fn apply_event(&mut self, event: &EventData, choice: usize, rng: &mut impl Rng) -> Result<()> {
        self.apply_event_ref(event, None, choice, rng)
    }

    fn persons(&self) -> &[Self::Person] {
        &self.persons
    }

    fn persons_mut(&mut self) -> &mut [Self::Person] {
        &mut self.persons
    }

    fn init_persons(&mut self) -> Result<()> {
        self.init_uaf_persons()
    }

    fn distribution(&self) -> &Vec<Vec<i32>> {
        &self.base.distribution
    }

    fn distribution_mut(&mut self) -> &mut Vec<Vec<i32>> {
        &mut self.base.distribution
    }

    fn absent_rate_drop(&self) -> i32 {
        self.base.absent_rate_drop
    }

    fn deyilv(&mut self, _person_index: i32) -> f32 {
        1.0
    }

    fn has_group_buff(&self) -> bool {
        self.base.friend.group_buff_turn > 0
    }

    fn train_level(&self, train: usize) -> usize {
        self.uaf.training_facility_level(self.base.turn, train) + 1
    }

    fn uma(&self) -> &Uma {
        &self.base.uma
    }

    fn uma_mut(&mut self) -> &mut Uma {
        &mut self.base.uma
    }

    fn deck(&self) -> &Vec<SupportCard> {
        &self.base.deck
    }

    /// 终局可归因评分分量（五维查表 + 已学技能分 + 动态技能池两段凹函数纯 PT 估值）
    fn score_parts(&self) -> Result<ScoreParts> {
        let mut parts = self.base.uma.score_parts()?;
        let cfg = crate::config::SkillEvalConfig::default();
        if cfg.enabled {
            let (eff, ov) = crate::skill_eval::eval_game_skill_parts(self, &cfg);
            parts.pt = (eff + ov).round() as i32;
        }
        Ok(parts)
    }
}

#[cfg(test)]
mod root_rng_tests {
    use rand::{RngCore, SeedableRng};
    use umasim::search::FlatSearchGame;

    use super::*;
    use crate::game::{Color, UafState};
    use crate::{UafConfig, UafData, UafTrainer, testing};

    #[test]
    fn list_actions_matches_uaf_legality_counts() -> Result<()> {
        let mut game = UafGame {
            base: Default::default(),
            persons: vec![],
            stage: Stage::Train,
            uaf: UafState {
                training_color: [
                    Color::Blue,
                    Color::Red,
                    Color::Yellow,
                    Color::Blue,
                    Color::Red,
                ],
                xiangtan_remain: 3,
                ..UafState::default()
            },
            strategy: None,
            data: UafData::load(testing::data_dir())?.into(),
        };
        // turn=20，三色齐全(2蓝2红1黄)，相谈=3，非夏合宿，可自选赛
        // 5(不谈) + 4(蓝->红)+3(蓝->黄)+4(红->蓝)+3(红->黄)+3(黄->蓝)+3(黄->红) + 15(三全转) + 3(休出赛) = 43
        game.base.turn = 20;
        assert_eq!(game.list_actions()?.len(), 43);

        // 相谈归零，夏合宿(turn=36)：禁出行，可比赛 → 5 + 2 = 7
        game.uaf.xiangtan_remain = 0;
        game.base.turn = 36;
        assert_eq!(game.list_actions()?.len(), 7);
        assert!(!game.is_action_legal(Action::Outgoing));
        assert!(game.is_action_legal(Action::Race));

        // turn=12 禁比赛 → 5 + 休 + 出 = 7
        game.base.turn = 12;
        assert_eq!(game.list_actions()?.len(), 7);
        assert!(!game.is_action_legal(Action::Race));
        Ok(())
    }

    #[test]
    fn root_action_matches_run_stage_deterministically() -> Result<()> {
        let mut root = UafGame {
            base: Default::default(),
            persons: vec![],
            stage: Stage::Train,
            uaf: UafState {
                xiangtan_remain: 0,
                ..UafState::default()
            },
            strategy: None,
            data: UafData::load(testing::data_dir())?.into(),
        };
        root.uma.max_vital = 100;
        root.uma.vital = 80;
        root.uma.motivation = 3;
        root.uma.five_status = [200; 5];
        root.uma.five_status_limit = root.data.basic_five_status_limit;
        root.base.distribution = vec![Vec::new(); 5];
        let trainer = UafTrainer::new(UafConfig::default());
        let mut decision = StdRng::seed_from_u64(7);
        let untouched = decision.clone();
        let actions = root.list_actions()?;
        let best_idx = trainer.best_action_index(&root, &actions)?;
        let action = actions[best_idx];

        let mut missing = root.clone();
        let err = missing
            .apply_root_action(&action, &mut decision)
            .unwrap_err();
        assert!(err.to_string().contains("set_rule_master"));
        assert_eq!(missing, root);

        let mut branch = root.fork_for_rollout(42);
        branch.strategy.as_mut().unwrap().next_u64();
        let mut live = branch.clone();
        branch.apply_root_action(&action, &mut decision)?;
        live.run_stage(&trainer, &mut decision)?;
        assert_eq!(branch, live);
        assert_eq!(decision, untouched);
        Ok(())
    }
}
