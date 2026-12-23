//! UAF 批量跑分基线工具（`cargo run -p uaf-tools --release --bin bench -- --games 200 --search-n 0`）

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::run_batch;
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

fn main() -> Result<()> {
    let mut games: usize = 64;
    let mut search_n: Option<usize> = None;
    let mut seed: u64 = 20261223;
    let mut temp: Option<f64> = None;
    let mut ref_score: Option<f64> = None;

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
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    if let Some(n) = search_n {
        uaf_cfg.search.search_n = n;
    }
    if let Some(t) = temp {
        uaf_cfg.search.apex.temperature = t;
    }
    if let Some(r) = ref_score {
        uaf_cfg.search.apex.ref_score = r;
    }

    let (summary, _) = run_batch(&cfg, data, &uaf_cfg, games, seed)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "uma": cfg.sim.uma,
            "cards": cfg.sim.cards,
            "games": games,
            "search_n": uaf_cfg.search.search_n,
            "seed": seed,
            "summary": summary,
        }))?
    );
    Ok(())
}
