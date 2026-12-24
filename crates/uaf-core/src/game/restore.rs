//! UAF 在线帧还原（支持 `Protocol.cpp` 原生扩展字段与 `umaai-next` `BaseStatus` 信封）

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use umaai::{BaseParams, BaseStatus, FrameNote, FrameOutcome};
use umasim::game::{Game, PersonType};

use super::{Color, Stage, UafGame, UafState};
use crate::config::SkillEvalConfig;
use crate::data::UafData;

/// 旧协议 `personDistribution` 中的非卡槽位编码
const PROTO_YAYOI_ID: i32 = 102;
const PROTO_REPORTER_ID: i32 = 103;
const PROTO_RYOKA_NONCARD_ID: i32 = 111;

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersonFrame {
    #[serde(default)]
    friendship: Option<i32>,
    #[serde(default)]
    is_hint: Option<bool>,
}

/// UAF 在线协议扩展段（对齐旧 `UmaAi/Game/Protocol.cpp`）
#[derive(Debug, Default, Deserialize)]
struct UafFrameExtra {
    #[serde(default, rename = "uaf_trainingColor")]
    uaf_training_color: Option<Vec<i32>>,
    #[serde(default, rename = "uaf_trainingLevel")]
    uaf_training_level: Option<Vec<u8>>,
    #[serde(default, rename = "uaf_winHistory")]
    uaf_win_history: Option<Vec<Value>>,
    #[serde(default, rename = "lianghua_outgoingUsed")]
    lianghua_outgoing_used: Option<u8>,
    #[serde(default, rename = "lianghua_outgoingStage")]
    lianghua_outgoing_stage: Option<u8>,
    #[serde(default, rename = "uaf_rankGainIncreased")]
    uaf_rank_gain_increased: Option<bool>,
    #[serde(default, rename = "uaf_xiangtanRemain")]
    uaf_xiangtan_remain: Option<u8>,
    #[serde(default, rename = "uaf_buffActivated")]
    uaf_buff_activated: Option<[u8; 3]>,
    #[serde(default, rename = "uaf_buffNum")]
    uaf_buff_num: Option<[u8; 3]>,
    #[serde(default, rename = "personDistribution")]
    person_distribution: Option<Vec<Vec<i32>>>,
    #[serde(default)]
    persons: Option<Vec<PersonFrame>>,
    #[serde(default, rename = "skillHints")]
    skill_hints: Option<BTreeMap<String, i32>>,
}

impl UafGame {
    /// 仅从 `BaseStatus` 还原局面（使用默认 `SkillEvalConfig`）
    pub fn from_frame(
        status: &BaseStatus,
        params: &BaseParams,
        data: Arc<UafData>,
    ) -> Result<(Self, Vec<FrameNote>)> {
        Self::from_frame_with_skill_eval(status, params, data, &SkillEvalConfig::default())
    }

    /// 仅从 `BaseStatus` 还原局面（透传自定义 `SkillEvalConfig` 构建动态技能池先验）
    pub fn from_frame_with_skill_eval(
        status: &BaseStatus,
        params: &BaseParams,
        data: Arc<UafData>,
        skill_eval: &SkillEvalConfig,
    ) -> Result<(Self, Vec<FrameNote>)> {
        let FrameOutcome { game: base, notes } = status.to_base_game(params)?;
        let skill_pool_prior =
            data.skill_pool()
                .build_deck_prior(base.uma.uma_id, &status.card_id, skill_eval);
        let uaf = UafState {
            is_link_uma: data.is_link_chara(base.uma.uma_id),
            skill_pool_prior,
            ..UafState::default()
        };
        let mut game = Self {
            base,
            persons: Vec::new(),
            stage: Stage::Train,
            uaf,
            strategy: None,
            data,
        };
        game.init_persons()?;
        Ok((game, notes))
    }

    /// 从完整在线帧 JSON 还原局面（使用默认 `SkillEvalConfig`）
    pub fn from_frame_json(
        frame_json: &str,
        status: &BaseStatus,
        params: &BaseParams,
        data: Arc<UafData>,
    ) -> Result<(Self, Vec<FrameNote>)> {
        Self::from_frame_json_with_skill_eval(
            frame_json,
            status,
            params,
            data,
            &SkillEvalConfig::default(),
        )
    }

    /// 从完整在线帧 JSON 还原局面（透传自定义 `SkillEvalConfig`，用于动态技能池先验与 `skillHints` 快照）
    pub fn from_frame_json_with_skill_eval(
        frame_json: &str,
        status: &BaseStatus,
        params: &BaseParams,
        data: Arc<UafData>,
        skill_eval: &SkillEvalConfig,
    ) -> Result<(Self, Vec<FrameNote>)> {
        let (mut game, notes) = Self::from_frame_with_skill_eval(status, params, data, skill_eval)?;
        let root: Value = serde_json::from_str(frame_json).context("解析 UAF 帧 JSON 失败")?;

        // 兼容顶层直接放 UAF 字段，或挂在 `uaf` / `baseGame` 下的封包格式
        let extra_val = root.get("uaf").filter(|v| v.is_object()).unwrap_or(&root);
        let extra: UafFrameExtra =
            serde_json::from_value(extra_val.clone()).context("解析 UAF 扩展段失败")?;
        game.apply_uaf_extra(&extra)?;
        // 支持顶层或 baseGame 下的 skillHints 实测技能池快照
        let hints_raw = extra.skill_hints.or_else(|| {
            root.get("baseGame")
                .and_then(|bg| bg.get("skillHints"))
                .and_then(|v| serde_json::from_value::<BTreeMap<String, i32>>(v.clone()).ok())
        });
        if let Some(raw_map) = hints_raw {
            let parsed: BTreeMap<u32, i32> = raw_map
                .into_iter()
                .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
                .collect();
            if !parsed.is_empty() {
                let snap = game.data.skill_pool().snapshot_from_hints(
                    game.base.turn,
                    &parsed,
                    game.base.uma.total_hints,
                    skill_eval.fallback_base_cost,
                );
                game.uaf.online_skill_snapshot = Some(snap);
            }
        }
        Ok((game, notes))
    }

    fn apply_uaf_extra(&mut self, extra: &UafFrameExtra) -> Result<()> {
        if let Some(colors) = &extra.uaf_training_color {
            ensure!(
                colors.len() == 5,
                "uaf_trainingColor 长度应为 5，实际 {}",
                colors.len()
            );
            for (slot, &raw) in self.uaf.training_color.iter_mut().zip(colors) {
                let idx = match raw {
                    1..=3 => (raw - 1) as usize,
                    other => bail!("uaf_trainingColor 编码非法: {other}（应为 1..=3）"),
                };
                *slot = Color::from_index(idx)?;
            }
        }

        if let Some(levels) = &extra.uaf_training_level {
            ensure!(
                levels.len() == 15,
                "uaf_trainingLevel 长度应为 15，实际 {}",
                levels.len()
            );
            for c in 0..3 {
                for t in 0..5 {
                    self.uaf.training_level[c][t] = levels[c * 5 + t].min(100);
                }
            }
        }

        if let Some(history) = &extra.uaf_win_history {
            ensure!(
                history.len() == 75,
                "uaf_winHistory 长度应为 75，实际 {}",
                history.len()
            );
            for a in 0..5 {
                for b in 0..3 {
                    for c in 0..5 {
                        let v = &history[a * 15 + b * 5 + c];
                        self.uaf.win_history[a][b][c] = match v {
                            Value::Bool(flag) => *flag,
                            Value::Number(num) => num.as_i64().unwrap_or(0) != 0,
                            _ => false,
                        };
                    }
                }
            }
        }

        if let Some(used) = extra.lianghua_outgoing_used {
            self.uaf.ryoka.outgoing_used = used.min(5);
        }
        if let Some(stage) = extra.lianghua_outgoing_stage {
            self.uaf.ryoka.stage = stage.min(2);
        }
        if let Some(flag) = extra.uaf_rank_gain_increased {
            self.uaf.last_turn_not_train = flag;
        }
        if let Some(remain) = extra.uaf_xiangtan_remain {
            self.uaf.xiangtan_remain = remain.min(3);
        }
        if let Some(activated) = extra.uaf_buff_activated {
            self.uaf.buff_activated = activated;
        }
        if let Some(buff_num) = extra.uaf_buff_num {
            self.uaf.buff_num = buff_num;
        }

        if let Some(persons_frame) = &extra.persons {
            for (idx, pf) in persons_frame.iter().enumerate() {
                if let Some(person) = self.persons.get_mut(idx) {
                    if let Some(fb) = pf.friendship {
                        person.friendship = fb.clamp(0, 100);
                        if let Some(card) = self.base.deck.get_mut(idx) {
                            card.friendship = person.friendship;
                        }
                    }
                    if let Some(hint) = pf.is_hint {
                        person.is_hint = hint;
                    }
                }
            }
        }

        if let Some(dist) = &extra.person_distribution {
            ensure!(
                dist.len() == 5,
                "personDistribution 长度应为 5，实际 {}",
                dist.len()
            );
            let yayoi_idx = self
                .persons
                .iter()
                .position(|p| p.person_type == PersonType::Yayoi)
                .map(|i| i as i32);
            let reporter_idx = self
                .persons
                .iter()
                .position(|p| p.person_type == PersonType::Reporter)
                .map(|i| i as i32);
            let noncard_ryoka_idx = self
                .persons
                .iter()
                .position(|p| p.person_type == PersonType::Npc)
                .map(|i| i as i32);

            let mut mapped = vec![Vec::new(); 5];
            for (train, row) in dist.iter().enumerate() {
                for &raw_id in row {
                    if raw_id < 0 {
                        continue;
                    }
                    let pid = match raw_id {
                        PROTO_YAYOI_ID => yayoi_idx,
                        PROTO_REPORTER_ID => reporter_idx,
                        PROTO_RYOKA_NONCARD_ID => noncard_ryoka_idx,
                        id if (id as usize) < self.persons.len() => Some(id),
                        _ => None,
                    };
                    if let Some(valid_pid) = pid {
                        mapped[train].push(valid_pid);
                    }
                }
            }
            self.base.distribution = mapped;
        }

        self.check_ryoka_guyou();
        Ok(())
    }
}
