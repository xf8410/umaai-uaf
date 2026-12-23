//! 批量跑分、分布分位统计、APEX 效用与 CRN 配对对比（`uaf-sim`）

use std::sync::Arc;

use anyhow::{Result, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use uaf_core::search::{SearchTrainer, apex};
use uaf_core::{UafConfig, UafData, UafGame, UafTrainer, build_game};
use umaai::Config;
use umasim::game::{Game, Trainer};

/// 单局终局样本
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GameRunRecord {
    /// 主种子
    pub seed: u64,
    /// 终局评分
    pub score: f64,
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
    /// 算术均值
    pub mean: f64,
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
    /// 5 届全胜率（0.0..=1.0）
    pub all_win_rate: f64,
    /// 平均 15 项总等级
    pub avg_total_level: f64,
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

/// 跑完单局 78 回合 UAF 并返回终局记录
pub fn run_one_game<T: Trainer<UafGame>>(
    cfg: &Config,
    data: Arc<UafData>,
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
    let score = f64::from(game.uma().calc_score()?);
    let view = game.view();
    let all_win = !view.have_lose && view.color_win_count == [25, 25, 25];
    Ok(GameRunRecord {
        seed,
        score,
        total_level: game.uaf.total_level(),
        all_win,
    })
}

/// 并行运行 `games` 局并汇总统计（`uaf_cfg.search.search_n == 0` 跑启发式，否则跑 `RACE + APEX`）
pub fn run_batch(
    cfg: &Config,
    data: Arc<UafData>,
    uaf_cfg: &UafConfig,
    games: usize,
    base_seed: u64,
) -> Result<(BenchSummary, Vec<GameRunRecord>)> {
    ensure!(games > 0, "局数必须 > 0");
    let records: Result<Vec<GameRunRecord>> = if uaf_cfg.search.search_n == 0 {
        let trainer = UafTrainer::load_from_data_dir(uaf_cfg.clone(), "data")?;
        (0..games)
            .into_par_iter()
            .map(|i| {
                run_one_game(
                    cfg,
                    data.clone(),
                    &trainer,
                    base_seed.wrapping_add(i as u64),
                )
            })
            .collect()
    } else {
        let trainer = SearchTrainer::load_from_data_dir(uaf_cfg.clone(), "data")?;
        (0..games)
            .into_par_iter()
            .map(|i| {
                run_one_game(
                    cfg,
                    data.clone(),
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
            stdev: 0.0,
            p50: 0.0,
            p90: 0.0,
            p95: 0.0,
            max: 0.0,
            apex_ce: 0.0,
            all_win_rate: 0.0,
            avg_total_level: 0.0,
        };
    }
    let scores: Vec<f64> = records.iter().map(|r| r.score).collect();
    let mean = scores.iter().sum::<f64>() / n as f64;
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

    BenchSummary {
        games: n,
        mean,
        stdev: var.sqrt(),
        p50: quantile(0.50),
        p90: quantile(0.90),
        p95: quantile(0.95),
        max: *sorted.last().unwrap_or(&0.0),
        apex_ce,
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
