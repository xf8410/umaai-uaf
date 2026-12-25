//! UAF APEX ExIt 蒸馏样本采集工具
//!
//! 用法：`cargo run -p uaf-tools --release --bin distill -- --games 32 --search-n 2048 --out data/distill_samples.jsonl`
//! 若 `data/distilled_apex.toml` 已存在，自动载入作第 2 轮 ExIt Rollout 策略。

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::Serialize;
use uaf_core::game::{Action, Color, Stage, TrainingPreview};
use uaf_core::heads::distilled_head::{
    DISTILLED_CAND_DIM, DISTILLED_STATE_DIM, action_group, extract_cand_features,
    extract_state_features,
};
use uaf_core::search::search_root_with_trainer;
use uaf_core::{UafConfig, UafData, UafTrainer, build_game, value};
use umaai::Config;
use umaai_core::Data;
use umasim::game::Game;
use umasim::search::FlatSearchGame;

const DATA_ROOT: &str = "data";

#[derive(Serialize)]
struct DistillCandSample {
    group: usize,
    sample_n: usize,
    base_score: f64,
    target_ce: f64,
    target_mean: f64,
    candidate_n: usize,
    cand: [f32; DISTILLED_CAND_DIM],
}

#[derive(Serialize)]
struct DistillDecisionSample {
    deck: String,
    seed: u64,
    turn: i32,
    best_idx: usize,
    coarse_filtered: bool,
    best_ess_ratio: f64,
    state: [f32; DISTILLED_STATE_DIM],
    candidates: Vec<DistillCandSample>,
}

fn main() -> Result<()> {
    let mut games: usize = 32;
    let mut search_n: usize = 2048;
    let mut seed: u64 = 20261223;
    let mut out_path = PathBuf::from("data/distill_samples.jsonl");
    let mut no_distilled = false;
    let mut policy_path: Option<PathBuf> = None;
    let mut decks_spec: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--games" => {
                games = args
                    .next()
                    .ok_or_else(|| anyhow!("--games 需要正整数"))?
                    .parse()
                    .context("--games 必须为 usize")?;
            }
            "--search-n" => {
                search_n = args
                    .next()
                    .ok_or_else(|| anyhow!("--search-n 需要正整数"))?
                    .parse()
                    .context("--search-n 必须为 usize")?;
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or_else(|| anyhow!("--seed 需要整数"))?
                    .parse()
                    .context("--seed 必须为 u64")?;
            }
            "--out" => {
                out_path = PathBuf::from(args.next().ok_or_else(|| anyhow!("--out 需要输出路径"))?);
            }
            "--no-distilled" => {
                no_distilled = true;
            }
            "--policy" => {
                policy_path = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow!("--policy 需要权重文件路径"))?,
                ));
            }
            "--decks" => {
                decks_spec = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--decks 需要预设列表或 all"))?,
                );
            }
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    uaf_cfg.search.search_n = search_n;
    if no_distilled {
        uaf_cfg.trainer.use_distilled = false;
    }

    let rollout_trainer = if let Some(ref p) = policy_path {
        let policy = uaf_core::heads::distilled_head::DistilledPolicy::load_file(p)?;
        UafTrainer::with_distilled(uaf_cfg.clone(), Some(policy))
    } else {
        UafTrainer::load_from_data_dir(uaf_cfg.clone(), DATA_ROOT)?
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(&out_path)
        .with_context(|| format!("创建输出文件失败: {}", out_path.display()))?;
    let mut writer = BufWriter::new(file);
    let presets = match decks_spec {
        Some(ref spec) => uaf_tools::parse_deck_presets(spec)?,
        None => Vec::new(),
    };
    if !presets.is_empty() {
        let names: Vec<&str> = presets.iter().map(|p| p.name).collect();
        eprintln!(
            "[distill] multi-deck mode: {} (total games={})",
            names.join(","),
            games
        );
    }

    let mut total_samples: usize = 0;
    let mut ess_warnings: usize = 0;

    for g in 0..games {
        let game_seed = seed.wrapping_add(g as u64);
        let (deck_name, game_cfg) = if presets.is_empty() {
            ("default".to_string(), cfg.clone())
        } else {
            let preset = presets[g % presets.len()];
            let mut c = cfg.clone();
            c.sim.cards = preset.cards.to_vec();
            (preset.name.to_string(), c)
        };
        let mut game = build_game(&game_cfg, data.clone())?;
        game.set_rule_master(game_seed);
        let mut decision = StdRng::seed_from_u64(game_seed ^ 0xDEAD_BEEF_1234_5678);

        loop {
            if game.stage == Stage::Train && !game.uma().is_race_turn(game.turn()) {
                let actions = game.list_actions()?;
                if actions.len() >= 2 {
                    let turn_seed = game_seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(game.turn() as u64);
                    let out =
                        search_root_with_trainer(&game, &uaf_cfg, &rollout_trainer, turn_seed)?;
                    if out.ess_warning {
                        ess_warnings += 1;
                    }
                    let base_scores = value::score_actions_with_config(&game, &actions, &uaf_cfg);
                    let best_base = base_scores
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let state = extract_state_features(&game);

                    // 峰值回合触发两阶段粗筛时，直接按 SearchOutput.fine_indices 显式保留精筛幸存者
                    // （不再依赖 candidate_n > coarse_n 反推，避免调大 coarse_n 后误杀精筛早停候选）
                    let filter_coarse = out.coarse_filtered;

                    let mut cached_colors: [Option<[Color; 5]>; 10] = [None; 10];
                    let mut cached_previews: [Option<TrainingPreview>; 10] = Default::default();
                    let mut candidates = Vec::with_capacity(actions.len());
                    let mut remapped_best_idx = 0usize;

                    for (idx, &action) in actions.iter().enumerate() {
                        let sample_n = out.candidate_n[idx];
                        if filter_coarse && !out.fine_indices.contains(&idx) && idx != out.best_idx
                        {
                            continue;
                        }
                        if idx == out.best_idx {
                            remapped_best_idx = candidates.len();
                        }
                        let (colors, preview_opt) = match action {
                            Action::Train { xiangtan, .. } => {
                                let xt_idx = xiangtan as usize;
                                let c = *cached_colors[xt_idx].get_or_insert_with(|| {
                                    xiangtan.apply_to_colors(game.uaf.training_color)
                                });
                                let p = cached_previews[xt_idx]
                                    .get_or_insert_with(|| game.preview_training_with_colors(c));
                                (c, Some(&*p))
                            }
                            _ => (game.uaf.training_color, None),
                        };
                        let cand = extract_cand_features(
                            &game,
                            action,
                            colors,
                            preview_opt,
                            base_scores[idx],
                            best_base,
                        );
                        candidates.push(DistillCandSample {
                            group: action_group(action),
                            sample_n,
                            base_score: base_scores[idx],
                            target_ce: out.candidate_ce[idx],
                            target_mean: out.candidate_means[idx],
                            candidate_n: out.candidate_n[idx],
                            cand,
                        });
                    }

                    if candidates.len() >= 2 {
                        let record = DistillDecisionSample {
                            deck: deck_name.clone(),
                            seed: game_seed,
                            turn: game.turn(),
                            best_idx: remapped_best_idx,
                            coarse_filtered: out.coarse_filtered,
                            best_ess_ratio: out.best_ess_ratio,
                            state,
                            candidates,
                        };
                        serde_json::to_writer(&mut writer, &record)?;
                        writer.write_all(b"\n")?;
                        total_samples += 1;
                    }

                    // 执行搜索选出的最优动作推进局面
                    game.apply_root_action(&out.best_action, &mut decision)?;
                } else {
                    game.run_stage(&rollout_trainer, &mut decision)?;
                }
            } else {
                game.run_stage(&rollout_trainer, &mut decision)?;
            }

            if !game.next() {
                break;
            }
        }
    }

    writer.flush()?;
    println!(
        "采集完成：games={games}, samples={total_samples}, ess_warnings={ess_warnings}, distilled_rollout={}, out={}",
        rollout_trainer.has_distilled(),
        out_path.display()
    );
    Ok(())
}
