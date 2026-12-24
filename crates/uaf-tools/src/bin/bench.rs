//! UAF 批量跑分基线工具（`cargo run -p uaf-tools --release --bin bench -- --games 200 --search-n 0`）

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use uaf_core::heads::distilled_head::DistilledPolicy;
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::run_batch_with_distilled;
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

fn main() -> Result<()> {
    let mut games: usize = 64;
    let mut search_n: Option<usize> = None;
    let mut seed: u64 = 20261223;
    let mut temp: Option<f64> = None;
    let mut ref_score: Option<f64> = None;
    let mut no_distilled = false;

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
                search_n = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--search-n 需要整数"))?
                        .parse()
                        .context("--search-n 必须为 usize")?,
                );
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or_else(|| anyhow!("--seed 需要整数"))?
                    .parse()
                    .context("--seed 必须为 u64")?;
            }
            "--temp" => {
                temp = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--temp 需要浮点数"))?
                        .parse()
                        .context("--temp 必须为 f64")?,
                );
            }
            "--ref-score" => {
                ref_score = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--ref-score 需要浮点数"))?
                        .parse()
                        .context("--ref-score 必须为 f64")?,
                );
            }
            "--no-distilled" => {
                no_distilled = true;
            }
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    // 未显式传 --search-n 时用生产配置 search_n，不默认覆盖为 0
    if let Some(n) = search_n {
        uaf_cfg.search.search_n = n;
    }
    if no_distilled {
        uaf_cfg.trainer.use_distilled = false;
    }
    if let Some(t) = temp {
        uaf_cfg.search.apex.temperature = t;
    }
    if let Some(r) = ref_score {
        uaf_cfg.search.apex.ref_score = r;
    }

    let distilled = if uaf_cfg.trainer.use_distilled {
        // use_distilled=true 时缺失/退化直接报错，不静默回退（防假接入）
        let policy = DistilledPolicy::load_optional(DATA_ROOT)?
            .ok_or_else(|| anyhow!("use_distilled=true 但 data/distilled_apex.toml 缺失"))?;
        if policy.state_path_is_dead() {
            return Err(anyhow!(
                "distilled_apex.toml 状态通路 w_state 全零，权重退化，拒绝启用"
            ));
        }
        Some(policy)
    } else {
        None
    };
    eprintln!("[bench] distilled_active={}", distilled.is_some());

    let distilled_active = distilled.is_some();
    let (summary, _) = run_batch_with_distilled(&cfg, data, &uaf_cfg, distilled, games, seed)?;
    eprintln!(
        "[bench] games={} mean={:.1} raw_mean={:.1} stdev={:.1} p50={:.1} p90={:.1} p95={:.1} max={:.1} apex_ce={:.1} ess={:.1} ({:.1}%) all_win={:.2}% avg_lv={:.1}",
        summary.games,
        summary.mean,
        summary.raw_mean,
        summary.stdev,
        summary.p50,
        summary.p90,
        summary.p95,
        summary.max,
        summary.apex_ce,
        summary.apex_ess,
        summary.apex_ess_ratio * 100.0,
        summary.all_win_rate * 100.0,
        summary.avg_total_level,
    );
    // 合法性回显：uma/cards/games/search_n/seed 与 summary 同包输出，供跑分审计
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "uma": cfg.sim.uma,
            "cards": cfg.sim.cards,
            "games": games,
            "search_n": uaf_cfg.search.search_n,
            "seed": seed,
            "distilled_active": distilled_active,
            "summary": summary.rounded_for_display(),
        }))?
    );
    Ok(())
}
