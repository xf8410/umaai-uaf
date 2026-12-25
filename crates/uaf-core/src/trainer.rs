//! UAF 手写启发式训练员（可选叠加纯栈 `DistilledPolicy` 残差头，零随机消费，兼作 Rollout 策略）

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};
use rand::rngs::StdRng;
use umaai_core::gamedata::EventChoice;
use umasim::game::Trainer;

use crate::UafConfig;
use crate::game::train::TurnTrainingBase;
use crate::game::{Action, Color, MAX_ACTION_TYPE, UafGame};
use crate::heads::distilled_head::{
    DISTILLED_CAND_DIM, DISTILLED_STATE_DIM, DistilledPolicy, action_group,
    extract_cand_features_fast, extract_state_features,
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

    /// 计算给定终局局面的综合评分（使用训练员持有的 `skill_eval` 配置）
    pub fn terminal_score(&self, game: &UafGame) -> Result<f64> {
        crate::skill_eval::terminal_score(game, &self.config.skill_eval)
    }

    /// 克隆训练员配置并覆写单候选搜索预算 `search_n`
    #[must_use]
    pub fn config_with_search_n(&self, search_n: usize) -> UafConfig {
        let mut cfg = self.config.clone();
        cfg.search.search_n = search_n;
        cfg
    }

    /// 是否已挂载蒸馏残差头
    #[must_use]
    pub fn has_distilled(&self) -> bool {
        self.distilled.is_some()
    }

    /// 单趟计算当前局面的手写基线分与（可选）蒸馏候选特征，写入固定栈缓冲（0 堆分配、0 重复训练预览）
    ///
    /// 返回 `(best_hand, scores_written)`；调用方须确保 `actions.len() <= MAX_ACTION_TYPE`。
    fn eval_actions_stack(
        &self,
        game: &UafGame,
        actions: &[Action],
        out_scores: &mut [f64; MAX_ACTION_TYPE],
        mut out_cands: Option<&mut [[f32; DISTILLED_CAND_DIM]; MAX_ACTION_TYPE]>,
    ) -> f64 {
        let ctx = value::TurnEvalContext::new(game, &self.config);
        let mut train_base: Option<TurnTrainingBase> = None;
        let mut cached_colors: [Option<([Color; 5], [usize; 3])>; 10] = [None; 10];
        let mut best_hand = f64::NEG_INFINITY;

        for (idx, &action) in actions.iter().enumerate() {
            let (hb, colors, single_opt) = match action {
                Action::Train { train, xiangtan } => {
                    let base = train_base.get_or_insert_with(|| game.build_turn_training_base());
                    let xt_idx = xiangtan as usize;
                    let (colors, counts) = *cached_colors[xt_idx].get_or_insert_with(|| {
                        let c = xiangtan.apply_to_colors(game.uaf.training_color);
                        let mut cnt = [0usize; 3];
                        for col in c {
                            cnt[col.as_index()] += 1;
                        }
                        (c, cnt)
                    });
                    let t = usize::from(train);
                    let single = game.preview_single_train(base, t, colors, counts);
                    let s = value::evaluate_training_action_fast(
                        game,
                        t,
                        xiangtan,
                        colors,
                        base,
                        &single,
                        &ctx,
                        &self.config.value,
                    );
                    (s, colors, Some(single))
                }
                other => {
                    let s = value::evaluate_non_train_action_fast(
                        game,
                        other,
                        &ctx,
                        &self.config.value,
                    );
                    (s, game.uaf.training_color, None)
                }
            };
            out_scores[idx] = hb;
            if hb > best_hand {
                best_hand = hb;
            }
            if let Some(cands) = out_cands.as_deref_mut() {
                cands[idx] = extract_cand_features_fast(
                    game,
                    action,
                    colors,
                    train_base.as_ref(),
                    single_opt.as_ref(),
                    &ctx,
                );
            }
        }
        best_hand
    }

    /// 单趟提取当前局面的全局特征、各候选手写基线分与 21 维候选特征（供离线采样工具复用，零重复预览）
    #[must_use]
    pub fn extract_turn_features(
        &self,
        game: &UafGame,
        actions: &[Action],
    ) -> (
        [f32; DISTILLED_STATE_DIM],
        Vec<f64>,
        Vec<[f32; DISTILLED_CAND_DIM]>,
    ) {
        let state = extract_state_features(game);
        let n = actions.len();
        if n == 0 {
            return (state, Vec::new(), Vec::new());
        }
        if n <= MAX_ACTION_TYPE {
            let mut scores = [0.0f64; MAX_ACTION_TYPE];
            let mut cands = [[0.0f32; DISTILLED_CAND_DIM]; MAX_ACTION_TYPE];
            let best_hand = self.eval_actions_stack(game, actions, &mut scores, Some(&mut cands));
            for i in 0..n {
                cands[i][17] = ((scores[i] - best_hand) / 1000.0).clamp(-3.0, 3.0) as f32;
            }
            return (state, scores[..n].to_vec(), cands[..n].to_vec());
        }
        // 超长动作切片兜底路径（常规合法动作数 ≤ 54）
        let ctx = value::TurnEvalContext::new(game, &self.config);
        let mut train_base: Option<TurnTrainingBase> = None;
        let mut cached_colors: [Option<([Color; 5], [usize; 3])>; 10] = [None; 10];
        let mut scores = Vec::with_capacity(n);
        let mut cands = Vec::with_capacity(n);
        let mut best_hand = f64::NEG_INFINITY;
        for &action in actions {
            let (hb, colors, single_opt) = match action {
                Action::Train { train, xiangtan } => {
                    let base = train_base.get_or_insert_with(|| game.build_turn_training_base());
                    let xt_idx = xiangtan as usize;
                    let (colors, counts) = *cached_colors[xt_idx].get_or_insert_with(|| {
                        let c = xiangtan.apply_to_colors(game.uaf.training_color);
                        let mut cnt = [0usize; 3];
                        for col in c {
                            cnt[col.as_index()] += 1;
                        }
                        (c, cnt)
                    });
                    let t = usize::from(train);
                    let single = game.preview_single_train(base, t, colors, counts);
                    let s = value::evaluate_training_action_fast(
                        game,
                        t,
                        xiangtan,
                        colors,
                        base,
                        &single,
                        &ctx,
                        &self.config.value,
                    );
                    (s, colors, Some(single))
                }
                other => (
                    value::evaluate_non_train_action_fast(game, other, &ctx, &self.config.value),
                    game.uaf.training_color,
                    None,
                ),
            };
            if hb > best_hand {
                best_hand = hb;
            }
            scores.push(hb);
            cands.push(extract_cand_features_fast(
                game,
                action,
                colors,
                train_base.as_ref(),
                single_opt.as_ref(),
                &ctx,
            ));
        }
        for (c, &hb) in cands.iter_mut().zip(&scores) {
            c[17] = ((hb - best_hand) / 1000.0).clamp(-3.0, 3.0) as f32;
        }
        (state, scores, cands)
    }

    /// 为当前局面的所有候选动作计算最终评分（手写基线分 + 可选蒸馏残差；单趟零重复预览）
    #[must_use]
    pub fn score_actions(&self, game: &UafGame, actions: &[Action]) -> Vec<f64> {
        let n = actions.len();
        if n == 0 {
            return Vec::new();
        }
        if n <= MAX_ACTION_TYPE {
            let mut scores = [0.0f64; MAX_ACTION_TYPE];
            if let Some(policy) = &self.distilled {
                let mut cands = [[0.0f32; DISTILLED_CAND_DIM]; MAX_ACTION_TYPE];
                let best_hand =
                    self.eval_actions_stack(game, actions, &mut scores, Some(&mut cands));
                let state_feat = extract_state_features(game);
                let h_state = policy.precompute_state(&state_feat);
                for (idx, &action) in actions.iter().enumerate() {
                    cands[idx][17] = ((scores[idx] - best_hand) / 1000.0).clamp(-3.0, 3.0) as f32;
                    scores[idx] +=
                        policy.score_candidate(&h_state, &cands[idx], action_group(action));
                }
            } else {
                self.eval_actions_stack(game, actions, &mut scores, None);
            }
            return scores[..n].to_vec();
        }
        let (state_feat, mut scores, cands) = self.extract_turn_features(game, actions);
        if let Some(policy) = &self.distilled {
            let h_state = policy.precompute_state(&state_feat);
            for (idx, &action) in actions.iter().enumerate() {
                scores[idx] += policy.score_candidate(&h_state, &cands[idx], action_group(action));
            }
        }
        scores
    }

    /// 返回最高分候选下标（不消耗随机流、常规候选数下零堆分配；分数相等时取下标较小者保证确定性）
    pub fn best_action_index(&self, game: &UafGame, actions: &[Action]) -> Result<usize> {
        ensure!(!actions.is_empty(), "候选动作列表不能为空");
        let n = actions.len();
        if n <= MAX_ACTION_TYPE {
            let mut scores = [0.0f64; MAX_ACTION_TYPE];
            let mut best_idx = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            if let Some(policy) = &self.distilled {
                let mut cands = [[0.0f32; DISTILLED_CAND_DIM]; MAX_ACTION_TYPE];
                let best_hand =
                    self.eval_actions_stack(game, actions, &mut scores, Some(&mut cands));
                let state_feat = extract_state_features(game);
                let h_state = policy.precompute_state(&state_feat);
                for (idx, &action) in actions.iter().enumerate() {
                    cands[idx][17] = ((scores[idx] - best_hand) / 1000.0).clamp(-3.0, 3.0) as f32;
                    let total = scores[idx]
                        + policy.score_candidate(&h_state, &cands[idx], action_group(action));
                    if total > best_score {
                        best_score = total;
                        best_idx = idx;
                    }
                }
            } else {
                self.eval_actions_stack(game, actions, &mut scores, None);
                for (idx, &score) in scores[..n].iter().enumerate() {
                    if score > best_score {
                        best_score = score;
                        best_idx = idx;
                    }
                }
            }
            return Ok(best_idx);
        }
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
