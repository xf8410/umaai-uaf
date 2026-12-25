//! 批量跑分、分布分位统计、APEX 效用与 CRN 配对对比（`uaf-sim`）

use std::sync::Arc;

use anyhow::{Result, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use uaf_core::config::SkillEvalConfig;
use uaf_core::search::{SearchTrainer, apex};
use uaf_core::{UafConfig, UafData, UafGame, UafTrainer, build_game, skill_eval};
use umaai::Config;
use umasim::game::{Game, Trainer};

/// 单局终局样本
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GameRunRecord {
    /// 主种子
    pub seed: u64,
    /// 终局评分（与搜索目标一致的 `skill_eval::terminal_score` 口径）
    pub score: f64,
    /// 终局纯真实技能点（`uma.skill_pt`，不含 Hint 虚拟折算）
    pub skill_pt: i32,
    /// 终局累计技能折扣等级（`uma.total_hints`）
    pub total_hints: i32,
    /// 15 项竞技总等级
    pub total_level: u16,
    /// 5 届运动会是否全 15 胜
    pub all_win: bool,
}

/// 批量跑分统计汇总（含分位数、APEX CE 与 UAF 专属指标）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSummary {
    /// 总局数
    pub games: usize,
    /// 终局评估分算术均值（与搜索口径一致）
    pub mean: f64,
    /// 终局纯真实技能点均值（`uma.skill_pt`）
    pub pt_mean: f64,
    /// 终局累计技能折扣等级均值（`uma.total_hints`）
    pub hint_mean: f64,
    /// 样本标准差
    pub stdev: f64,
    /// 中位数（P50）
    pub p50: f64,
    /// 90 分位（P90）
    pub p90: f64,
    /// 95 分位（P95）
    pub p95: f64,
    /// 最高分
    pub max: f64,
    /// APEX 确定性等价分（CE）
    pub apex_ce: f64,
    /// APEX Kish 有效样本量（ESS）
    pub apex_ess: f64,
    /// APEX Kish 有效样本比例（ESS / N）
    pub apex_ess_ratio: f64,
    /// 5 届全胜率（0.0..=1.0）
    pub all_win_rate: f64,
    /// 平均 15 项总等级
    pub avg_total_level: f64,
}

impl BenchSummary {
    /// 返回仅用于展示的舍入副本（分数/标准差/ESS/总等级保留 1 位小数，比例保留 4 位小数），不影响内部 `f64` 精度
    #[must_use]
    pub fn rounded_for_display(&self) -> Self {
        let r1 = |v: f64| (v * 10.0).round() / 10.0;
        let r4 = |v: f64| (v * 10_000.0).round() / 10_000.0;
        Self {
            games: self.games,
            mean: r1(self.mean),
            pt_mean: r1(self.pt_mean),
            hint_mean: r1(self.hint_mean),
            stdev: r1(self.stdev),
            p50: r1(self.p50),
            p90: r1(self.p90),
            p95: r1(self.p95),
            max: r1(self.max),
            apex_ce: r1(self.apex_ce),
            apex_ess: r1(self.apex_ess),
            apex_ess_ratio: r4(self.apex_ess_ratio),
            all_win_rate: r4(self.all_win_rate),
            avg_total_level: r1(self.avg_total_level),
        }
    }
}

/// 同种子 CRN 配对对比结果（B 相对 A 的提升）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedDiff {
    /// 配对局数
    pub games: usize,
    /// 均值差（B - A）
    pub mean_diff: f64,
    /// 差值标准误
    pub se: f64,
    /// 配对 t 统计量
    pub t_stat: f64,
    /// B 相对 A 的 APEX CE 差
    pub ce_diff: f64,
    /// B 胜率（不含平局）
    pub win_rate: f64,
}

/// 跑完单局 78 回合 UAF 并返回终局记录（统一使用 `skill_eval::terminal_score` 与纯真实 `skill_pt` / `total_hints`）
pub fn run_one_game<T: Trainer<UafGame>>(
    cfg: &Config,
    data: Arc<UafData>,
    skill_eval_cfg: &SkillEvalConfig,
    trainer: &T,
    seed: u64,
) -> Result<GameRunRecord> {
    let mut game = build_game(cfg, data)?;
    game.set_rule_master(seed);
    let mut decision = StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
    loop {
        game.run_stage(trainer, &mut decision)?;
        if !game.next() {
            break;
        }
    }
    let score = skill_eval::terminal_score(&game, skill_eval_cfg)?;
    let skill_pt = game.uma().skill_pt;
    let total_hints = game.uma().total_hints;
    let view = game.view();
    let all_win = !view.have_lose && view.color_win_count == [25, 25, 25];
    Ok(GameRunRecord {
        seed,
        score,
        skill_pt,
        total_hints,
        total_level: game.uaf.total_level(),
        all_win,
    })
}

/// 并行运行 `games` 局并汇总统计（纯手写 Rollout / 启发式基线）
pub fn run_batch(
    cfg: &Config,
    data: Arc<UafData>,
    uaf_cfg: &UafConfig,
    games: usize,
    base_seed: u64,
) -> Result<(BenchSummary, Vec<GameRunRecord>)> {
    run_batch_with_distilled(cfg, data, uaf_cfg, None, games, base_seed)
}

/// 并行运行 `games` 局并汇总统计（可选挂载蒸馏残差头；`search_n == 0` 跑启发式，否则跑 `RACE + APEX`）
pub fn run_batch_with_distilled(
    cfg: &Config,
    data: Arc<UafData>,
    uaf_cfg: &UafConfig,
    distilled: Option<Arc<uaf_core::heads::distilled_head::DistilledPolicy>>,
    games: usize,
    base_seed: u64,
) -> Result<(BenchSummary, Vec<GameRunRecord>)> {
    ensure!(games > 0, "局数必须 > 0");
    let skill_eval_cfg = &uaf_cfg.skill_eval;
    let records: Result<Vec<GameRunRecord>> = if uaf_cfg.search.search_n == 0 {
        let trainer = UafTrainer::with_distilled(uaf_cfg.clone(), distilled);
        (0..games)
            .into_par_iter()
            .map(|i| {
                run_one_game(
                    cfg,
                    data.clone(),
                    skill_eval_cfg,
                    &trainer,
                    base_seed.wrapping_add(i as u64),
                )
            })
            .collect()
    } else {
        let trainer = SearchTrainer::with_distilled(uaf_cfg.clone(), distilled);
        (0..games)
            .into_par_iter()
            .map(|i| {
                run_one_game(
                    cfg,
                    data.clone(),
                    skill_eval_cfg,
                    &trainer,
                    base_seed.wrapping_add(i as u64),
                )
            })
            .collect()
    };
    let records = records?;
    let summary = summarize(&records, uaf_cfg);
    Ok((summary, records))
}

/// 汇总单批终局样本
#[must_use]
pub fn summarize(records: &[GameRunRecord], uaf_cfg: &UafConfig) -> BenchSummary {
    let n = records.len();
    if n == 0 {
        return BenchSummary {
            games: 0,
            mean: 0.0,
            pt_mean: 0.0,
            hint_mean: 0.0,
            stdev: 0.0,
            p50: 0.0,
            p90: 0.0,
            p95: 0.0,
            max: 0.0,
            apex_ce: 0.0,
            apex_ess: 0.0,
            apex_ess_ratio: 0.0,
            all_win_rate: 0.0,
            avg_total_level: 0.0,
        };
    }
    let scores: Vec<f64> = records.iter().map(|r| r.score).collect();
    let mean = scores.iter().sum::<f64>() / n as f64;
    let pt_mean = records.iter().map(|r| f64::from(r.skill_pt)).sum::<f64>() / n as f64;
    let hint_mean = records
        .iter()
        .map(|r| f64::from(r.total_hints))
        .sum::<f64>()
        / n as f64;
    let var = if n > 1 {
        scores.iter().map(|&s| (s - mean) * (s - mean)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    let mut sorted = scores.clone();
    sorted.sort_by(f64::total_cmp);
    let quantile = |p: f64| -> f64 {
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let all_win_rate = records.iter().filter(|r| r.all_win).count() as f64 / n as f64;
    let avg_total_level = records
        .iter()
        .map(|r| f64::from(r.total_level))
        .sum::<f64>()
        / n as f64;
    let apex_ce = apex::certainty_equivalent(&scores, &uaf_cfg.search.apex);
    let apex_ess = apex::kish_ess(&scores, &uaf_cfg.search.apex);
    let apex_ess_ratio = apex::ess_ratio(&scores, &uaf_cfg.search.apex);

    BenchSummary {
        games: n,
        mean,
        pt_mean,
        hint_mean,
        stdev: var.sqrt(),
        p50: quantile(0.50),
        p90: quantile(0.90),
        p95: quantile(0.95),
        max: *sorted.last().unwrap_or(&0.0),
        apex_ce,
        apex_ess,
        apex_ess_ratio,
        all_win_rate,
        avg_total_level,
    }
}

/// 计算同种子 CRN 配对对比（`b` 相对 `a` 的增益）
pub fn compare_paired(
    a: &[GameRunRecord],
    b: &[GameRunRecord],
    uaf_cfg: &UafConfig,
) -> Result<PairedDiff> {
    ensure!(
        a.len() == b.len() && !a.is_empty(),
        "配对局数必须非空且相等"
    );
    let n = a.len();
    let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| y.score - x.score).collect();
    let mean_diff = diffs.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        diffs
            .iter()
            .map(|&d| (d - mean_diff) * (d - mean_diff))
            .sum::<f64>()
            / (n - 1) as f64
    } else {
        0.0
    };
    let se = (var / n as f64).sqrt();
    let t_stat = if se > 1e-12 { mean_diff / se } else { 0.0 };
    let scores_a: Vec<f64> = a.iter().map(|r| r.score).collect();
    let scores_b: Vec<f64> = b.iter().map(|r| r.score).collect();
    let ce_diff = apex::certainty_equivalent(&scores_b, &uaf_cfg.search.apex)
        - apex::certainty_equivalent(&scores_a, &uaf_cfg.search.apex);
    let win_rate = diffs.iter().filter(|&&d| d > 0.0).count() as f64 / n as f64;

    Ok(PairedDiff {
        games: n,
        mean_diff,
        se,
        t_stat,
        ce_diff,
        win_rate,
    })
}
