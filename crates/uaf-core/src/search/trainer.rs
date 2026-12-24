//! 搜索驱动训练员（`SearchTrainer`）：整局跑分与在线决策共用 `RACE + APEX`

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use rand::RngCore;
use rand::rngs::StdRng;
use umaai_core::gamedata::EventChoice;
use umasim::game::Trainer;

use crate::UafConfig;
use crate::game::{Action, UafGame};
use crate::heads::distilled_head::DistilledPolicy;
use crate::search::search_root_with_trainer;
use crate::trainer::UafTrainer;

/// 由 `RACE + APEX` 驱动的训练员（`search_n == 0` 时自动回退启发式 `UafTrainer`）
#[derive(Debug, Clone)]
pub struct SearchTrainer {
    config: UafConfig,
    rollout_trainer: UafTrainer,
}

impl SearchTrainer {
    /// 用 UAF 总配置构造纯手写 Rollout 的搜索训练员
    pub fn new(config: UafConfig) -> Self {
        let rollout_trainer = UafTrainer::new(config.clone());
        Self {
            config,
            rollout_trainer,
        }
    }

    /// 用 UAF 总配置与可选蒸馏权重构造搜索训练员
    pub fn with_distilled(config: UafConfig, distilled: Option<Arc<DistilledPolicy>>) -> Self {
        let rollout_trainer = UafTrainer::with_distilled(config.clone(), distilled);
        Self {
            config,
            rollout_trainer,
        }
    }

    /// 按配置从数据目录自动加载 `distilled_apex.toml` 构造搜索训练员
    pub fn load_from_data_dir(config: UafConfig, data_dir: impl AsRef<Path>) -> Result<Self> {
        let rollout_trainer = UafTrainer::load_from_data_dir(config.clone(), data_dir)?;
        Ok(Self {
            config,
            rollout_trainer,
        })
    }

    /// 只读访问配置
    #[must_use]
    pub fn config(&self) -> &UafConfig {
        &self.config
    }

    /// 内部 Rollout 策略是否已挂载蒸馏残差头
    #[must_use]
    pub fn has_distilled(&self) -> bool {
        self.rollout_trainer.has_distilled()
    }
}

impl Trainer<UafGame> for SearchTrainer {
    fn select_action(&self, game: &UafGame, actions: &[Action], rng: &mut StdRng) -> Result<usize> {
        if self.config.search.search_n == 0 || actions.len() <= 1 {
            return self.rollout_trainer.select_action(game, actions, rng);
        }
        let seed = rng.next_u64();
        let out = search_root_with_trainer(game, &self.config, &self.rollout_trainer, seed)?;
        Ok(out.best_idx)
    }

    fn select_choice(
        &self,
        game: &UafGame,
        choices: &[Vec<EventChoice>],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        Ok(crate::value::select_best_event_choice(
            game,
            choices,
            &self.config,
        ))
    }
}
