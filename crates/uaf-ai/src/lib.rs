//! # UAF 在线决策核心（`uaf-ai`）
//!
//! 帧 → 局面还原（含 UAF 扩展段）→ `RACE + APEX`（或启发式回退）→ `protocol::output` 决策信封的纯函数闭环；
//! 帧循环归宿主（`uaf-cli` 提供终端入口），本 crate 不持有帧通道、不打印输出。

use std::sync::Arc;

use anyhow::Result;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde_json::{Value, json};
use uaf_core::{UafConfig, UafData, UafGame, UafTrainer};
use umaai::protocol::{
    BaseParams, DecisionEnvelope, final_payload, parse_base_status, parse_final_score,
};
use umasim::game::{Game, Trainer};
use umasim::luck::{ActualChoiceInput, DecisionInput, DecisionSurface, LuckTracker, P90Config};

/// 信封里的剧本键
pub const SCENARIO_KEY: &str = "uaf";

/// 决策行示例
#[must_use]
pub fn decision_example(turn: i32) -> Value {
    let scores = [Some(1200.0), None];
    let descriptions = ["训练".to_string(), "休息".to_string()];
    DecisionEnvelope {
        turn,
        scenario: SCENARIO_KEY,
        decision_kind: "train",
        action_index: 0,
        score: 1200.0,
        candidate_scores: &scores,
        candidate_descriptions: &descriptions,
        candidate_n: 16,
        scenario_extra: json!({"note": "uaf-race-apex"}),
    }
    .to_json()
}

/// 运气 / P90 快照示例
pub fn luck_snapshot_example(total_turns: i32) -> Result<Value> {
    let mut tracker = LuckTracker::new(P90Config::default(), total_turns)?;
    let input = DecisionInput {
        turn: 0,
        surface: DecisionSurface::Train,
        hand_official_score: 1200.0,
        best_official_score: 1260.0,
        rollout_stdev: 90.0,
        career_failed_rate: 0.0,
        hard_quit_triggered: false,
    };
    let snapshot = tracker.observe_decision(input)?;
    Ok(json!({
        "p90_prob": snapshot.p90_prob,
        "luck_z": snapshot.luck_z,
        "quit_status": format!("{:?}", snapshot.quit_status),
    }))
}

/// 跨回合在线会话态：持久化 `LuckTracker`，在每帧搜索后更新运气 / P90 追踪并在新育成或终局时自动重置
pub struct OnlineSession {
    total_turns: i32,
    luck: LuckTracker,
    last_turn: Option<i32>,
    last_luck_snapshot: Option<Value>,
}

impl OnlineSession {
    /// 创建在线会话（UAF 默认 `total_turns = 78`）
    pub fn new(total_turns: i32) -> Result<Self> {
        Ok(Self {
            total_turns,
            luck: LuckTracker::new(P90Config::default(), total_turns)?,
            last_turn: None,
            last_luck_snapshot: None,
        })
    }

    /// 重置当前会话的运气追踪状态（新开一局时调用）
    pub fn reset(&mut self) -> Result<()> {
        self.luck = LuckTracker::new(P90Config::default(), self.total_turns)?;
        self.last_turn = None;
        self.last_luck_snapshot = None;
        Ok(())
    }

    /// 处理一帧 `thisTurn.json`：还原局面 → 执行搜索/启发式决策 → 更新会话 `LuckTracker` → 返回决策信封
    pub fn decide_frame(
        &mut self,
        frame_json: &str,
        params: &BaseParams,
        config: &UafConfig,
        data: Arc<UafData>,
        distilled: Option<Arc<uaf_core::heads::distilled_head::DistilledPolicy>>,
        decision_seed: u64,
    ) -> Result<Value> {
        decide_frame_inner(
            frame_json,
            params,
            config,
            data,
            distilled,
            decision_seed,
            Some(self),
        )
    }

    /// 处理终局帧 `finalScore.json` 并重置会话态以准备下一局
    pub fn handle_final_frame(
        &mut self,
        frame_json: &str,
        expected_scenario_id: u32,
    ) -> Result<Value> {
        let out = final_example(frame_json, expected_scenario_id)?;
        self.reset()?;
        Ok(out)
    }

    fn observe_search(
        &mut self,
        turn: i32,
        hand_score: f64,
        best_score: f64,
        rollout_stdev: f64,
    ) -> Option<Value> {
        if let Some(prev) = self.last_turn {
            // 同回合重复帧去重：直接返回上次快照，避免重复推进 LuckTracker
            if turn == prev {
                return self.last_luck_snapshot.clone();
            }
            if turn < prev && self.reset().is_err() {
                return None;
            }
        }
        self.last_turn = Some(turn);
        let input = DecisionInput {
            turn,
            surface: DecisionSurface::Train,
            hand_official_score: hand_score,
            best_official_score: best_score,
            rollout_stdev: rollout_stdev.max(1.0),
            career_failed_rate: 0.0,
            hard_quit_triggered: false,
        };
        let snapshot = self.luck.observe_decision(input).ok().map(|snap| {
            let _ = self.luck.record_actual(ActualChoiceInput {
                hand_official_score: hand_score,
                best_official_score: best_score,
                actual_official_score: best_score,
                unbiased_actual_official_score: None,
            });
            json!({
                "p90_prob": snap.p90_prob,
                "luck_z": snap.luck_z,
                "quit_status": format!("{:?}", snap.quit_status),
            })
        });
        self.last_luck_snapshot.clone_from(&snapshot);
        snapshot
    }
}

/// 在线决策入口（纯手写基线；如需加载蒸馏权重请调用 [`decide_frame_with_distilled`]）
pub fn decide_frame(
    frame_json: &str,
    params: &BaseParams,
    config: &UafConfig,
    data: Arc<UafData>,
    decision_seed: u64,
) -> Result<Value> {
    decide_frame_with_distilled(frame_json, params, config, data, None, decision_seed)
}

/// 在线决策入口：一帧 `thisTurn.json` → 局面还原（含 UAF 扩展段）→ `RACE + APEX`（或启发式回退，可选叠加蒸馏残差头）→ 决策信封
pub fn decide_frame_with_distilled(
    frame_json: &str,
    params: &BaseParams,
    config: &UafConfig,
    data: Arc<UafData>,
    distilled: Option<Arc<uaf_core::heads::distilled_head::DistilledPolicy>>,
    decision_seed: u64,
) -> Result<Value> {
    decide_frame_inner(
        frame_json,
        params,
        config,
        data,
        distilled,
        decision_seed,
        None,
    )
}

fn decide_frame_inner(
    frame_json: &str,
    params: &BaseParams,
    config: &UafConfig,
    data: Arc<UafData>,
    distilled: Option<Arc<uaf_core::heads::distilled_head::DistilledPolicy>>,
    decision_seed: u64,
    session: Option<&mut OnlineSession>,
) -> Result<Value> {
    let status = parse_base_status(frame_json)?;
    let (game, _notes) = UafGame::from_frame_json_with_skill_eval(
        frame_json,
        &status,
        params,
        data,
        &config.skill_eval,
    )?;
    let view = game.view();
    let trainer = UafTrainer::with_distilled(config.clone(), distilled);
    let actions = game.list_actions()?;

    // 生涯/URA 比赛回合无训练动作可选，直接返回比赛回合空候选信封，避免搜索阶段报错
    if actions.is_empty() {
        return Ok(DecisionEnvelope {
            turn: status.turn,
            scenario: SCENARIO_KEY,
            decision_kind: "race",
            action_index: 0,
            score: 0.0,
            candidate_scores: &[],
            candidate_descriptions: &[],
            candidate_n: 0,
            scenario_extra: json!({
                "source": "race-turn",
                "distilled_active": trainer.has_distilled(),
                "luck": Value::Null,
                "xiangtan_remain": view.xiangtan_remain,
                "buff_num": view.buff_num,
                "color_level_total": view.color_level_total,
                "ryoka_stage": view.ryoka_stage,
                "ryoka_outgoing_used": view.ryoka_outgoing_used,
            }),
        }
        .to_json());
    }

    if config.search.search_n > 0 {
        let out =
            uaf_core::search::search_root_with_trainer(&game, config, &trainer, decision_seed)?;
        let best_score = out.candidate_ce.get(out.best_idx).copied().unwrap_or(0.0);
        let best_mean = out
            .candidate_means
            .get(out.best_idx)
            .copied()
            .unwrap_or(0.0);
        // 统一官方分口径（算术均值），手写/策略基策与中选动作同尺度比较，避免混用 mean 与 APEX CE
        let hand_mean = out
            .candidate_means
            .get(out.policy_argmax)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(best_mean);
        let candidate_scores: Vec<Option<f64>> = out
            .candidate_ce
            .iter()
            .map(|&s| s.is_finite().then_some(s))
            .collect();
        let candidate_descriptions: Vec<String> =
            out.actions.iter().map(ToString::to_string).collect();
        let best_n = out.candidate_n.get(out.best_idx).copied().unwrap_or(0);
        let luck = if best_mean.is_finite() {
            session
                .and_then(|s| s.observe_search(status.turn, hand_mean, best_mean, out.best_stdev))
        } else {
            None
        };
        return Ok(DecisionEnvelope {
            turn: status.turn,
            scenario: SCENARIO_KEY,
            decision_kind: "train",
            action_index: out.best_idx,
            score: best_score,
            candidate_scores: &candidate_scores,
            candidate_descriptions: &candidate_descriptions,
            candidate_n: best_n as i64,
            scenario_extra: json!({
                "source": "race-apex",
                "apex_enabled": config.search.apex.enabled,
                "apex_ess": out.best_ess,
                "apex_ess_ratio": out.best_ess_ratio,
                "apex_ess_warning": out.ess_warning,
                "distilled_active": trainer.has_distilled(),
                "coarse_filtered": out.coarse_filtered,
                "coarse_survivors": out.coarse_survivors,
                "total_rollouts": out.total_rollouts,
                "rollout_health": {
                    "planned": out.health.planned,
                    "succeeded": out.health.succeeded,
                    "failed": out.health.failed,
                    "clean": out.health.is_clean(),
                },
                "chosen_unbiased_score": out.chosen_unbiased_score,
                "chosen_unbiased_mean": out.chosen_unbiased_mean,
                "candidate_paired_se": out.paired_se,
                "luck": luck,
                "xiangtan_remain": view.xiangtan_remain,
                "buff_num": view.buff_num,
                "color_level_total": view.color_level_total,
                "ryoka_stage": view.ryoka_stage,
                "ryoka_outgoing_used": view.ryoka_outgoing_used,
            }),
        }
        .to_json());
    }

    let raw_scores = trainer.score_actions(&game, &actions);
    let mut rng = StdRng::seed_from_u64(decision_seed);
    let action_index = trainer.select_action(&game, &actions, &mut rng)?;
    let best_score = raw_scores.get(action_index).copied().unwrap_or(0.0);
    let candidate_scores: Vec<Option<f64>> = raw_scores.into_iter().map(Some).collect();
    let candidate_descriptions: Vec<String> = actions.iter().map(ToString::to_string).collect();

    Ok(DecisionEnvelope {
        turn: status.turn,
        scenario: SCENARIO_KEY,
        decision_kind: "train",
        action_index,
        score: best_score,
        candidate_scores: &candidate_scores,
        candidate_descriptions: &candidate_descriptions,
        candidate_n: 0,
        scenario_extra: json!({
            "source": "uaf-heuristic",
            "distilled_active": trainer.has_distilled(),
            "luck": Value::Null,
            "xiangtan_remain": view.xiangtan_remain,
            "buff_num": view.buff_num,
            "color_level_total": view.color_level_total,
            "ryoka_stage": view.ryoka_stage,
            "ryoka_outgoing_used": view.ryoka_outgoing_used,
        }),
    }
    .to_json())
}

/// 终局行示例
pub fn final_example(frame_json: &str, expected_scenario_id: u32) -> Result<Value> {
    let frame = parse_final_score(frame_json, expected_scenario_id)?;
    Ok(final_payload(
        frame.turn,
        SCENARIO_KEY,
        frame.is_usable(),
        None,
        None,
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: &str = r#"{
        "baseGame": {
            "scenarioId": 7,
            "umaId": 101901,
            "umaStar": 3,
            "turn": 31,
            "vital": 80,
            "maxVital": 100,
            "motivation": 3,
            "fiveStatus": [300, 200, 150, 100, 100],
            "fiveStatusLimit": [1200, 1200, 1200, 1200, 1200],
            "skillPt": 10,
            "skillScore": 0,
            "totalHints": 21,
            "trainLevelCount": [0, 0, 0, 0, 0],
            "failureRateBias": 0,
            "isIll": false,
            "isQieZhe": false,
            "isAiJiao": false,
            "zhongMaBlueCount": [1, 0, 0, 0, 0],
            "isRacing": false,
            "cardId": [302424],
            "lockedTrainingId": -1,
            "friendship_noncard_yayoi": 0,
            "friendship_noncard_reporter": 0,
            "friend_stage": 0,
            "friend_outgoingUsed": 0,
            "playing_state": 1
        },
        "uaf_trainingColor": [1, 1, 2, 2, 3],
        "uaf_trainingLevel": [20, 20, 20, 20, 20, 15, 15, 15, 15, 15, 10, 10, 10, 10, 10],
        "uaf_xiangtanRemain": 2,
        "uaf_buffActivated": [2, 1, 1],
        "uaf_buffNum": [2, 0, 1],
        "uaf_rankGainIncreased": true,
        "personDistribution": [[0, 102], [103], [111], [], []]
    }"#;

    #[test]
    fn decide_frame_restores_uaf_extra_and_scores_candidates() -> Result<()> {
        let Some(engine_dir) = uaf_core::testing::static_data_dir() else {
            return Ok(());
        };
        umaai_core::Data::init(&engine_dir)?;
        let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
        let race_grades = cfg.race_grades()?.to_vec();
        let params = BaseParams {
            extra_count: cfg.inherit().extra_count,
            race_grades: &race_grades,
            friend_chara_id: 0,
            friend_first_event: 0,
        };
        let data = Arc::new(UafData::load(uaf_core::testing::data_dir())?);
        let mut uaf_cfg = UafConfig::default();
        uaf_cfg.search.search_n = 0;
        let value = decide_frame(FRAME, &params, &uaf_cfg, data.clone(), 0)?;
        assert_eq!(value["type"], json!("decision"));
        assert_eq!(value["turn"], json!(31));
        assert!(
            value["action_index"].as_u64().expect("下标") < uaf_core::game::MAX_ACTION_TYPE as u64
        );
        assert_eq!(value["scenario_extra"]["distilled_active"], json!(false));
        assert_eq!(value["scenario_extra"]["xiangtan_remain"], json!(2));
        assert_eq!(value["scenario_extra"]["buff_num"], json!([2, 0, 1]));
        assert_eq!(
            value["scenario_extra"]["color_level_total"],
            json!([100, 75, 50])
        );

        let distilled = Arc::new(uaf_core::heads::distilled_head::DistilledPolicy::zeros());
        let with_dist =
            decide_frame_with_distilled(FRAME, &params, &uaf_cfg, data, Some(distilled), 0)?;
        assert_eq!(with_dist["scenario_extra"]["distilled_active"], json!(true));
        Ok(())
    }

    #[test]
    fn race_turn_frame_with_zero_colors_returns_race_envelope() -> Result<()> {
        let Some(engine_dir) = uaf_core::testing::static_data_dir() else {
            return Ok(());
        };
        umaai_core::Data::init(&engine_dir)?;
        let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
        let race_grades = cfg.race_grades()?.to_vec();
        let params = BaseParams {
            extra_count: cfg.inherit().extra_count,
            race_grades: &race_grades,
            friend_chara_id: 0,
            friend_first_event: 0,
        };
        let data = Arc::new(UafData::load(uaf_core::testing::data_dir())?);
        let race_frame = FRAME
            .replace("\"turn\": 31", "\"turn\": 32")
            .replace("\"isRacing\": false", "\"isRacing\": true")
            .replace(
                "\"uaf_trainingColor\": [1, 1, 2, 2, 3]",
                "\"uaf_trainingColor\": [0, 0, 0, 0, 0]",
            );
        let mut uaf_cfg = UafConfig::default();
        uaf_cfg.search.search_n = 16;
        let value = decide_frame(&race_frame, &params, &uaf_cfg, data, 0)?;
        assert_eq!(value["type"], json!("decision"));
        assert_eq!(value["decision_kind"], json!("race"));
        assert_eq!(value["scenario_extra"]["source"], json!("race-turn"));
        assert_eq!(value["candidate_scores"], json!([]));
        Ok(())
    }

    #[test]
    fn decision_has_ten_fields() {
        let value = decision_example(3);
        assert_eq!(value.as_object().expect("对象").len(), 10);
        assert_eq!(value["turn"], json!(3));
        assert_eq!(value["scenario"], json!("uaf"));
    }

    #[test]
    fn luck_snapshot_has_probability() {
        let value = luck_snapshot_example(uaf_core::MAX_TURN).expect("快照");
        assert!(value["p90_prob"].as_f64().is_some_and(f64::is_finite));
        assert!(value["luck_z"].as_f64().is_some_and(f64::is_finite));
    }

    #[test]
    fn final_frame_produces_final_payload() {
        let frame = r#"{"scenarioId":7,"fiveStatus":[1,2,3,4,5],"fiveStatusLimit":[10,10,10,10,10],"skillPt":50,"turn":77}"#;
        let value = final_example(frame, 7).expect("终局帧");
        assert_eq!(value["type"], json!("final"));
        assert_eq!(value["accepted"], json!(true));
    }
}
