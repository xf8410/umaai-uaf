//! UAF 离线 RL 自博弈轨迹采样工具（供纯高 K PKPO `scripts/train_peak_rollout.py` 使用）
//!
//! 在每个普通训练决策点对 `hand_base + residual` 执行温度 Softmax 随机探索，
//! 并行跑完 `--games` 局后按 `game_idx` 升序写出紧凑小端二进制 `.rlsamp`（v1，0 外部依赖）。

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, ensure};
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use uaf_core::game::{Action, UafGame};
use uaf_core::heads::distilled_head::{
    DISTILLED_CAND_DIM, DISTILLED_STATE_DIM, DistilledPolicy, action_group,
};
use uaf_core::{UafConfig, UafData, UafTrainer, build_game, skill_eval};
use umaai::Config;
use umaai_core::Data;
use umaai_core::gamedata::EventChoice;
use umasim::game::{Game, Trainer};

const DATA_ROOT: &str = "data";
const RLSAMP_MAGIC: &[u8; 8] = b"URLSAM01";
const RLSAMP_VERSION: u32 = 1;

struct SampleCand {
    group: u32,
    hand_base: f32,
    cand: [f32; DISTILLED_CAND_DIM],
}

struct SampleDecision {
    chosen_local: u16,
    beh_logp: f32,
    state: [f32; DISTILLED_STATE_DIM],
    cands: Vec<SampleCand>,
}

struct SampleGame {
    seed: u64,
    score: i32,
    pt: i32,
    turn: i32,
    all_win: u32,
    decisions: Vec<SampleDecision>,
}

struct StochasticRolloutTrainer {
    hand: UafTrainer,
    policy: Option<Arc<DistilledPolicy>>,
    temp: f64,
    decisions: Mutex<Vec<SampleDecision>>,
}

impl StochasticRolloutTrainer {
    fn new(cfg: UafConfig, policy: Option<Arc<DistilledPolicy>>, temp: f64) -> Self {
        let mut plain_cfg = cfg;
        plain_cfg.trainer.use_distilled = false;
        let hand = UafTrainer::new(plain_cfg);
        Self {
            hand,
            policy,
            temp,
            decisions: Mutex::new(Vec::new()),
        }
    }

    fn take_decisions(&self) -> Result<Vec<SampleDecision>> {
        let mut guard = self
            .decisions
            .lock()
            .map_err(|_| anyhow!("rl_sample 决策缓冲锁异常"))?;
        Ok(std::mem::take(&mut *guard))
    }
}

#[inline]
fn next_unit_f64(rng: &mut StdRng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

impl Trainer<UafGame> for StochasticRolloutTrainer {
    fn select_action(
        &self,
        game: &UafGame,
        actions: &[Action],
        rng: &mut StdRng,
    ) -> Result<usize> {
        if actions.len() < 2 {
            return self.hand.select_action(game, actions, rng);
        }
        let (state, base_scores, cand_feats) = self.hand.extract_turn_features(game, actions);
        let h_state = self
            .policy
            .as_deref()
            .map(|p| p.precompute_state(&state));

        let mut action_indices = Vec::with_capacity(actions.len());
        let mut logits = Vec::with_capacity(actions.len());
        let mut cands = Vec::with_capacity(actions.len());

        for (idx, &action) in actions.iter().enumerate() {
            let hb = base_scores[idx];
            if !hb.is_finite() {
                continue;
            }
            let cand = cand_feats[idx];
            let group_usize = action_group(action);
            let residual = match (self.policy.as_deref(), h_state.as_ref()) {
                (Some(policy), Some(hs)) => policy.score_candidate(hs, &cand, group_usize),
                _ => 0.0,
            };
            let logit = (hb + residual) / self.temp;
            if !logit.is_finite() {
                continue;
            }
            let group = u32::try_from(group_usize).context("action_group 超出 u32 范围")?;
            action_indices.push(idx);
            logits.push(logit);
            cands.push(SampleCand {
                group,
                hand_base: hb as f32,
                cand,
            });
        }

        if logits.len() < 2 {
            return self.hand.select_action(game, actions, rng);
        }

        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut exps = Vec::with_capacity(logits.len());
        let mut sum_exp = 0.0_f64;
        for &z in &logits {
            let e = (z - max_logit).exp();
            exps.push(e);
            sum_exp += e;
        }
        ensure!(
            sum_exp.is_finite() && sum_exp > 0.0,
            "rl_sample softmax 归一化分母非法: {sum_exp}"
        );
        let log_z = max_logit + sum_exp.ln();

        let u = next_unit_f64(rng);
        let mut cdf = 0.0_f64;
        let mut chosen_local = logits.len() - 1;
        for (i, &e) in exps.iter().enumerate() {
            cdf += e / sum_exp;
            if u < cdf {
                chosen_local = i;
                break;
            }
        }

        let beh_logp = (logits[chosen_local] - log_z) as f32;
        let chosen_local_u16 = u16::try_from(chosen_local).context("chosen_local 超出 u16 范围")?;
        let chosen_action = action_indices[chosen_local];

        {
            let mut guard = self
                .decisions
                .lock()
                .map_err(|_| anyhow!("rl_sample 决策缓冲锁异常"))?;
            guard.push(SampleDecision {
                chosen_local: chosen_local_u16,
                beh_logp,
                state,
                cands,
            });
        }
        Ok(chosen_action)
    }

    fn select_choice(
        &self,
        game: &UafGame,
        choices: &[Vec<EventChoice>],
        rng: &mut StdRng,
    ) -> Result<usize> {
        self.hand.select_choice(game, choices, rng)
    }
}

fn write_rlsamp(path: &Path, temp: f64, games: &[SampleGame]) -> Result<(u64, u64)> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("创建输出目录失败: {}", parent.display()))?;
    }
    let file = File::create(path)
        .with_context(|| format!("创建 .rlsamp 文件失败: {}", path.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);

    let n_games = games.len() as u64;
    let n_decs: u64 = games.iter().map(|g| g.decisions.len() as u64).sum();
    let n_rows: u64 = games
        .iter()
        .flat_map(|g| g.decisions.iter())
        .map(|d| d.cands.len() as u64)
        .sum();
    ensure!(n_games <= u64::from(u32::MAX), "局数超出 u32 索引上限: {n_games}");
    ensure!(n_rows <= u64::from(u32::MAX), "候选总行数超出 u32 索引上限: {n_rows}");

    // Header (48 bytes)
    out.write_all(RLSAMP_MAGIC)?;
    out.write_all(&RLSAMP_VERSION.to_le_bytes())?;
    out.write_all(&(DISTILLED_STATE_DIM as u32).to_le_bytes())?;
    out.write_all(&(DISTILLED_CAND_DIM as u32).to_le_bytes())?;
    out.write_all(&(temp as f32).to_le_bytes())?;
    out.write_all(&n_games.to_le_bytes())?;
    out.write_all(&n_decs.to_le_bytes())?;
    out.write_all(&n_rows.to_le_bytes())?;

    // Game table (24 bytes / game)
    for g in games {
        out.write_all(&g.seed.to_le_bytes())?;
        out.write_all(&g.score.to_le_bytes())?;
        out.write_all(&g.pt.to_le_bytes())?;
        out.write_all(&g.turn.to_le_bytes())?;
        out.write_all(&g.all_win.to_le_bytes())?;
    }

    // Decision table (16 + 4 * STATE_DIM bytes / decision)
    let mut row_cursor: u32 = 0;
    for (game_idx, g) in games.iter().enumerate() {
        let game_idx_u32 = u32::try_from(game_idx).context("game_idx 超出 u32 范围")?;
        for dec in &g.decisions {
            let n_cands_u16 = u16::try_from(dec.cands.len()).context("n_cands 超出 u16 范围")?;
            out.write_all(&game_idx_u32.to_le_bytes())?;
            out.write_all(&row_cursor.to_le_bytes())?;
            out.write_all(&n_cands_u16.to_le_bytes())?;
            out.write_all(&dec.chosen_local.to_le_bytes())?;
            out.write_all(&dec.beh_logp.to_le_bytes())?;
            for &v in &dec.state {
                out.write_all(&v.to_le_bytes())?;
            }
            row_cursor = row_cursor
                .checked_add(u32::from(n_cands_u16))
                .context("row_cursor 溢出")?;
        }
    }

    // Candidate table (8 + 4 * CAND_DIM bytes / candidate)
    for g in games {
        for dec in &g.decisions {
            for cand in &dec.cands {
                out.write_all(&cand.group.to_le_bytes())?;
                out.write_all(&cand.hand_base.to_le_bytes())?;
                for &v in &cand.cand {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
        }
    }

    out.flush()?;
    Ok((n_decs, n_rows))
}

fn main() -> Result<()> {
    let mut games: usize = 1024;
    let mut seed: u64 = 40_000_000;
    let mut temp: f64 = 50.0;
    let mut out_path: Option<PathBuf> = None;
    let mut policy_path: Option<PathBuf> = None;
    let mut no_distilled = false;
    let mut deck_spec: Option<String> = None;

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
            "--seed" => {
                seed = args
                    .next()
                    .ok_or_else(|| anyhow!("--seed 需要整数"))?
                    .parse()
                    .context("--seed 必须为 u64")?;
            }
            "--temp" => {
                temp = args
                    .next()
                    .ok_or_else(|| anyhow!("--temp 需要正浮点数"))?
                    .parse()
                    .context("--temp 必须为 f64")?;
            }
            "--out" => {
                out_path = Some(PathBuf::from(
                    args.next().ok_or_else(|| anyhow!("--out 需要输出路径"))?,
                ));
            }
            "--policy" => {
                policy_path = Some(PathBuf::from(
                    args.next().ok_or_else(|| anyhow!("--policy 需要权重文件路径"))?,
                ));
            }
            "--no-distilled" => {
                no_distilled = true;
            }
            "--deck" => {
                deck_spec = Some(args.next().ok_or_else(|| anyhow!("--deck 需要预设名"))?);
            }
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    ensure!(games > 0, "--games 必须大于 0");
    ensure!(temp.is_finite() && temp > 0.0, "--temp 必须为正有限数");
    let out_path = out_path.ok_or_else(|| anyhow!("必须指定 --out <path>"))?;
    ensure!(
        !(policy_path.is_some() && no_distilled),
        "--policy 与 --no-distilled 互斥"
    );

    Data::init(DATA_ROOT)?;
    let mut cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    if let Some(ref spec) = deck_spec {
        let presets = uaf_tools::parse_deck_presets(spec)?;
        ensure!(presets.len() == 1, "--deck 一次仅指定一套卡组预设");
        cfg.sim.cards = presets[0].cards.to_vec();
    }
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;

    let policy = if no_distilled {
        None
    } else if let Some(ref p) = policy_path {
        Some(DistilledPolicy::load_file(p)?)
    } else {
        DistilledPolicy::load_optional(DATA_ROOT)?
    };

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .min(games);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<SampleGame>>> = (0..games).map(|_| Mutex::new(None)).collect();
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    if first_err.lock().is_ok_and(|g| g.is_some()) {
                        break;
                    }
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= games {
                        break;
                    }
                    let res: Result<SampleGame> = (|| {
                        let game_seed = seed.wrapping_add(i as u64);
                        let mut game = build_game(&cfg, data.clone())?;
                        game.set_rule_master(game_seed);
                        let trainer =
                            StochasticRolloutTrainer::new(uaf_cfg.clone(), policy.clone(), temp);
                        let mut decision =
                            StdRng::seed_from_u64(game_seed ^ 0xA5A5_5A5A_1234_5678);
                        loop {
                            game.run_stage(&trainer, &mut decision)?;
                            if !game.next() {
                                break;
                            }
                        }
                        let score =
                            skill_eval::terminal_score(&game, &uaf_cfg.skill_eval)?.round() as i32;
                        let pt = game.uma().skill_pt;
                        let turn = game.turn();
                        let view = game.view();
                        let all_win =
                            u32::from(!view.have_lose && view.color_win_count == [25, 25, 25]);
                        let decisions = trainer.take_decisions()?;
                        Ok(SampleGame {
                            seed: game_seed,
                            score,
                            pt,
                            turn,
                            all_win,
                            decisions,
                        })
                    })();
                    match res {
                        Ok(sg) => {
                            if let Ok(mut slot) = slots[i].lock() {
                                *slot = Some(sg);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut err_guard) = first_err.lock()
                                && err_guard.is_none()
                            {
                                *err_guard = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err
        .into_inner()
        .map_err(|_| anyhow!("rl_sample 错误锁异常"))?
    {
        return Err(err);
    }
    let mut sample_games = Vec::with_capacity(games);
    for slot in slots {
        let sg = slot
            .into_inner()
            .map_err(|_| anyhow!("rl_sample 结果锁异常"))?
            .ok_or_else(|| anyhow!("rl_sample 缺失样本槽位"))?;
        sample_games.push(sg);
    }
    let (n_decs, n_rows) = write_rlsamp(&out_path, temp, &sample_games)?;
    let mean_score = sample_games.iter().map(|g| f64::from(g.score)).sum::<f64>() / games as f64;
    println!(
        "rl_sample 完成: games={games}, decs={n_decs}, rows={n_rows}, mean={mean_score:.1}, temp={temp}, out={}",
        out_path.display()
    );
    Ok(())
}
