//! `FlatSearchGame` 契约实现（整体落在 `search/game.rs`，`RolloutTrainer` 锁定为 `UafTrainer`）

use anyhow::{Result, anyhow, ensure};
use rand::rngs::StdRng;
use umasim::game::Game;
use umasim::search::FlatSearchGame;

use crate::game::{Stage, UafGame};
use crate::trainer::UafTrainer;

impl FlatSearchGame for UafGame {
    type RolloutTrainer = UafTrainer;

    const SUPPORTS_TRUNCATED_LEAF: bool = false;

    fn default_rollout_trainer() -> Self::RolloutTrainer {
        UafTrainer::default()
    }

    fn apply_root_action(&mut self, action: &Self::Action, _decision: &mut StdRng) -> Result<()> {
        ensure!(
            self.stage == Stage::Train && !self.base.uma.is_race_turn(self.base.turn),
            "apply_root_action 仅允许在非比赛回合的 Train 阶段调用（stage={:?}, turn={}）",
            self.stage,
            self.base.turn
        );
        let mut strategy = self
            .strategy
            .ok_or_else(|| anyhow!("策略流缺失：应先调用 set_rule_master"))?;
        let result = self.apply_action(action, &mut strategy);
        self.strategy = Some(strategy);
        result
    }

    fn fork_for_rollout(&self, rollout_seed: u64) -> Self {
        let mut game = self.clone();
        game.set_rule_master(rollout_seed);
        game
    }
}
