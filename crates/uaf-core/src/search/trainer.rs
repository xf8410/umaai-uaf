//! 搜索驱动训练员（`SearchTrainer`）：整局跑分与在线决策共用 `RACE + APEX`

use std::path::Path;

use anyhow::{Result, ensure};
use rand::RngCore;
use rand::rngs::StdRng;
use umaai_core::gamedata::EventChoice;
use umasim::game::Trainer;

use crate::UafConfig;
use crate::game::{Action, UafGame};
use crate::trainer::UafTrainer;

/// 由 `RACE + APEX` 驱动的训练员（`search_n == 0` 时自动回退启发式 `UafTrainer`）
#[derive(Debug, Clone)]
pub struct SearchTrainer {
    config: UafConfig,
    heuristic: UafTrainer,
}

impl SearchTrainer {
    /// 用 UAF 总配置构造搜索训练员（纯手写 rollout，不含蒸馏）
    pub fn new(config: UafConfig) -> Self {
        let heuristic = UafTrainer::new(config.clone());
        Self { config, heuristic }
    }

    /// 注入已构造的启发式训练员（可带蒸馏头），搜索 rollout 与回退共用
    pub fn with_trainer(config: UafConfig, heuristic: UafTrainer) -> Self {
        Self { config, heuristic }
    }

    /// 按配置从数据目录加载蒸馏头后构造（生产入口；`use_distilled=true` 时缺失/退化报错）
    pub fn load_from_data_dir(config: UafConfig, data_dir: impl AsRef<Path>) -> Result<Self> {
        let heuristic = UafTrainer::load_from_data_dir(config.clone(), data_dir)?;
        Ok(Self { config, heuristic })
    }

    /// 是否已挂载蒸馏残差头
    #[must_use]
    pub fn has_distilled(&self) -> bool {
        self.heuristic.has_distilled()
    }

    /// 只读访问配置
    #[must_use]
    pub fn config(&self) -> &UafConfig {
        &self.config
    }
}

impl Trainer<UafGame> for SearchTrainer {
    fn select_action(&self, game: &UafGame, actions: &[Action], rng: &mut StdRng) -> Result<usize> {
        if self.config.search.search_n == 0 || actions.len() <= 1 {
            return self.heuristic.select_action(game, actions, rng);
        }
        let seed = rng.next_u64();
        let out =
            crate::search::search_root_with_trainer(game, &self.config, seed, &self.heuristic)?;
        ensure!(out.actions == actions, "搜索候选与调用方动作列表不一致");
        Ok(out.best_idx)
    }

    fn select_choice(
        &self,
        _game: &UafGame,
        _choices: &[Vec<EventChoice>],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        Ok(0)
    }
}
