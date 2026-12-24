//! UAF 同种子 CRN 测卡对比工具（`cargo run -p uaf-tools --release --bin cardtest -- --slot 0 --card-a 301884 --card-b 302424 --games 200`）

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use uaf_core::heads::distilled_head::DistilledPolicy;
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::{compare_paired, run_batch_with_distilled};
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

fn main() -> Result<()> {
    let mut slot: usize = 0;
    let mut card_a: Option<u32> = None;
    let mut card_b: Option<u32> = None;
    let mut games: usize = 100;
    let mut search_n: Option<usize> = None;
    let mut seed: u64 = 20261223;
    let mut no_distilled = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--slot" => {
                slot = args
                    .next()
                    .ok_or_else(|| anyhow!("--slot 需要 0..=5"))?
                    .parse()
                    .context("--slot 必须为 usize")?;
            }
            "--card-a" => {
                card_a = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--card-a 需要卡 ID+突破"))?
                        .parse()
                        .context("--card-a 必须为 u32")?,
                );
            }
            "--card-b" => {
                card_b = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--card-b 需要卡 ID+突破"))?
                        .parse()
                        .context("--card-b 必须为 u32")?,
                );
            }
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
            "--no-distilled" => {
                no_distilled = true;
            }
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    ensure!(slot < 6, "--slot 必须在 0..=5");
    Data::init(DATA_ROOT)?;
    let mut cfg_a = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    let mut cfg_b = cfg_a.clone();
    if let Some(a) = card_a {
        cfg_a.sim.cards[slot] = a;
    }
    if let Some(b) = card_b {
        cfg_b.sim.cards[slot] = b;
    }

    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    // 未显式传 --search-n 时用生产配置 search_n，不默认覆盖为 0
    if let Some(n) = search_n {
        uaf_cfg.search.search_n = n;
    }
    if no_distilled {
        uaf_cfg.trainer.use_distilled = false;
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

    let (sum_a, rec_a) = run_batch_with_distilled(
        &cfg_a,
        data.clone(),
        &uaf_cfg,
        distilled.clone(),
        games,
        seed,
    )?;
    let (sum_b, rec_b) =
        run_batch_with_distilled(&cfg_b, data, &uaf_cfg, distilled.clone(), games, seed)?;
    let diff = compare_paired(&rec_a, &rec_b, &uaf_cfg)?;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "distilled_active": distilled.is_some(),
            "slot": slot,
            "card_a": cfg_a.sim.cards[slot],
            "card_b": cfg_b.sim.cards[slot],
            "summary_a": sum_a,
            "summary_b": sum_b,
            "paired_diff_b_minus_a": diff,
        }))?
    );
    Ok(())
}
