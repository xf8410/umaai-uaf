//! UAF 手写启发式训练员（可选叠加纯栈 `DistilledPolicy` 残差头，零随机消费，兼作 Rollout 策略）

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};
use rand::rngs::StdRng;
use umaai_core::gamedata::EventChoice;
use umasim::game::Trainer;

use crate::UafConfig;
use crate::game::{Action, Color, TrainingPreview, UafGame};
use crate::heads::distilled_head::{
    DistilledPolicy, action_group, extract_cand_features, extract_state_features,
};
use crate::value;

/// UAF 启发式训练员（`use_distilled = true` 且权重存在时自动叠加残差头）
#[derive(Debug, Clone)]
pub struct UafTrainer {
    config: UafConfig,
    distilled: Option<Arc<DistilledPolicy>>,
}

impl UafTrainer {
    /// 用剧本配置构造纯手写训练员
    pub fn new(config: UafConfig) -> Self {
        Self {
            config,
            distilled: None,
        }
    }

    /// 用剧本配置与可选蒸馏权重构造训练员
    pub fn with_distilled(config: UafConfig, distilled: Option<Arc<DistilledPolicy>>) -> Self {
        let distilled = if config.trainer.use_distilled {
            distilled
        } else {
            None
        };
        Self { config, distilled }
    }

    /// 按配置从数据目录加载 `distilled_apex.toml`。
    ///
    /// `use_distilled = true` 时文件缺失或权重退化（状态通路全零）直接报错，
    /// 不再静默回退纯手写，避免“配置开着、实际没接”的假接入。
    pub fn load_from_data_dir(config: UafConfig, data_dir: impl AsRef<Path>) -> Result<Self> {
        let distilled = if config.trainer.use_distilled {
            let policy = DistilledPolicy::load_optional(data_dir)?.ok_or_else(|| {
                anyhow::anyhow!("use_distilled=true 但 data/distilled_apex.toml 缺失")
            })?;
            ensure!(
                !policy.state_path_is_dead(),
                "distilled_apex.toml 状态通路 w_state 全零，权重退化，拒绝启用"
            );
            Some(policy)
        } else {
            None
        };
        Ok(Self { config, distilled })
    }

    /// 只读访问配置
    #[must_use]
    pub fn config(&self) -> &UafConfig {
        &self.config
    }

    /// 是否已挂载蒸馏残差头
    #[must_use]
    pub fn has_distilled(&self) -> bool {
        self.distilled.is_some()
    }

    /// 为当前局面的所有候选动作计算最终评分（手写基线分 + 可选蒸馏残差）
    #[must_use]
    pub fn score_actions(&self, game: &UafGame, actions: &[Action]) -> Vec<f64> {
        let mut base_scores = value::score_actions_with_config(game, actions, &self.config);
        let Some(policy) = &self.distilled else {
            return base_scores;
        };
        if actions.is_empty() {
            return base_scores;
        }

        let best_hand = base_scores
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let state_feat = extract_state_features(game);
        let h_state = policy.precompute_state(&state_feat);

        let mut cached_colors: [Option<[Color; 5]>; 10] = [None; 10];
        let mut cached_previews: [Option<TrainingPreview>; 10] = Default::default();

        for (idx, &action) in actions.iter().enumerate() {
            let (colors, preview_opt) = match action {
                Action::Train { xiangtan, .. } => {
                    let xt_idx = xiangtan as usize;
                    let c = *cached_colors[xt_idx]
                        .get_or_insert_with(|| xiangtan.apply_to_colors(game.uaf.training_color));
                    let p = cached_previews[xt_idx]
                        .get_or_insert_with(|| game.preview_training_with_colors(c));
                    (c, Some(&*p))
                }
                _ => (game.uaf.training_color, None),
            };
            let cand_feat = extract_cand_features(
                game,
                action,
                colors,
                preview_opt,
                base_scores[idx],
                best_hand,
            );
            let residual = policy.score_candidate(&h_state, &cand_feat, action_group(action));
            base_scores[idx] += residual;
        }
        base_scores
    }

    /// 返回最高分候选下标（不消耗随机流；分数相等时取下标较小者保证确定性）
    pub fn best_action_index(&self, game: &UafGame, actions: &[Action]) -> Result<usize> {
        ensure!(!actions.is_empty(), "候选动作列表不能为空");
        let scores = self.score_actions(game, actions);
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, &score) in scores.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        Ok(best_idx)
    }
}

impl Default for UafTrainer {
    fn default() -> Self {
        Self::new(UafConfig::default())
    }
}

impl Trainer<UafGame> for UafTrainer {
    fn select_action(
        &self,
        game: &UafGame,
        actions: &[Action],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        self.best_action_index(game, actions)
    }

    fn select_choice(
        &self,
        game: &UafGame,
        choices: &[Vec<EventChoice>],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        Ok(value::select_best_event_choice(game, choices, &self.config))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use umasim::game::Game;

    use super::*;
    use crate::game::{Color, Stage, UafState};
    use crate::{UafData, testing};

    #[test]
    fn trainer_prefers_rest_when_vital_is_critical() -> Result<()> {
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
                xiangtan_remain: 0,
                ..UafState::default()
            },
            strategy: None,
            data: Arc::new(UafData::load(testing::data_dir())?),
        };
        game.base.turn = 20;
        game.base.uma.max_vital = 100;
        game.base.uma.vital = 5;
        game.base.uma.motivation = 4;
        game.base.uma.five_status = [300; 5];
        game.base.uma.five_status_limit = game.data.basic_five_status_limit;
        game.base.distribution = vec![Vec::new(); 5];

        let actions = game.list_actions()?;
        let trainer = UafTrainer::default();
        let best = trainer.best_action_index(&game, &actions)?;
        assert_eq!(actions[best], Action::Rest, "极低体力时应优先选择休息");

        // 挂载全零蒸馏头应与纯手写结果逐位一致
        let mut cfg = UafConfig::default();
        cfg.trainer.use_distilled = true;
        let zero_trainer =
            UafTrainer::with_distilled(cfg, Some(Arc::new(DistilledPolicy::zeros())));
        assert!(zero_trainer.has_distilled());
        assert_eq!(
            zero_trainer.score_actions(&game, &actions),
            trainer.score_actions(&game, &actions)
        );
        Ok(())
    }
}
