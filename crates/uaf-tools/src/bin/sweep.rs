//! UAF APEX 超参 / 启发式价值权重网格扫描工具
//!
//! 用法：
//! - 扫 APEX 温度与粗筛保留数（默认）：`cargo run -p uaf-tools --release --bin sweep -- --mode apex --games 32 --search-n 128`
//! - 扫动态价值权重与技能池凹函数（快扫）：`cargo run -p uaf-tools --release --bin sweep -- --mode weights --games 128 --search-n 0 --no-distilled`

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use uaf_core::heads::distilled_head::DistilledPolicy;
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::run_batch_with_distilled;
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

fn main() -> Result<()> {
    let mut mode = String::from("apex");
    let mut games: usize = 32;
    let mut search_n: Option<usize> = None;
    let mut seed: u64 = 20261223;
    let mut no_distilled = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                mode = args
                    .next()
                    .ok_or_else(|| anyhow!("--mode 需要 apex 或 weights"))?;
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

    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut base_uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    if no_distilled {
        base_uaf_cfg.trainer.use_distilled = false;
    }
    let distilled = if base_uaf_cfg.trainer.use_distilled {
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

    let mut rows = Vec::new();
    match mode.as_str() {
        "apex" => {
            let eff_search_n = search_n.unwrap_or(128);
            // 扫描按 UAF 分数分布标定的 APEX 温度（含关闭 APEX 的纯均值基线）与粗筛保留数
            let temps = [None, Some(800.0), Some(1200.0), Some(1800.0), Some(2500.0)];
            let keeps = [10usize, 14usize];
            for &t_opt in &temps {
                for &keep in &keeps {
                    let mut uaf_cfg = base_uaf_cfg.clone();
                    uaf_cfg.search.search_n = eff_search_n;
                    uaf_cfg.search.coarse_keep = keep;
                    match t_opt {
                        Some(t) => {
                            uaf_cfg.search.apex.enabled = true;
                            uaf_cfg.search.apex.temperature = t;
                        }
                        None => {
                            uaf_cfg.search.apex.enabled = false;
                        }
                    }
                    let (summary, _) = run_batch_with_distilled(
                        &cfg,
                        data.clone(),
                        &uaf_cfg,
                        distilled.clone(),
                        games,
                        seed,
                    )?;
                    let ess_warning = uaf_cfg.search.apex.enabled
                        && summary.apex_ess_ratio < uaf_cfg.search.apex.min_ess_ratio;
                    rows.push(serde_json::json!({
                        "mode": "apex",
                        "distilled_active": distilled.is_some(),
                        "apex_enabled": uaf_cfg.search.apex.enabled,
                        "temperature": t_opt,
                        "coarse_keep": keep,
                        "ess_warning": ess_warning,
                        "summary": summary.rounded_for_display(),
                    }));
                }
            }
        }
        "weights" => {
            let eff_search_n = search_n.unwrap_or(0);
            type Mutator = (&'static str, Box<dyn Fn(&mut UafConfig)>);
            let presets: Vec<Mutator> = vec![
                ("baseline_concave", Box::new(|_| {})),
                (
                    "skill_eval_linear",
                    Box::new(|c| {
                        c.skill_eval.enabled = false;
                    }),
                ),
                (
                    "level_scale_1.25",
                    Box::new(|c| {
                        c.value.level_scale = 1.25;
                    }),
                ),
                (
                    "competition_urgency_1.3",
                    Box::new(|c| {
                        c.value.competition_urgency_scale = 1.3;
                    }),
                ),
                (
                    "pt_scale_0.8",
                    Box::new(|c| {
                        c.value.pt_scale = 0.8;
                    }),
                ),
                (
                    "pt_scale_1.2",
                    Box::new(|c| {
                        c.value.pt_scale = 1.2;
                    }),
                ),
                (
                    "xiangtan_cost_0.75",
                    Box::new(|c| {
                        c.value.xiangtan_cost_scale = 0.75;
                    }),
                ),
                (
                    "vital_cost_1.2",
                    Box::new(|c| {
                        c.value.vital_cost_scale = 1.2;
                    }),
                ),
            ];
            for (name, apply) in presets {
                let mut uaf_cfg = base_uaf_cfg.clone();
                uaf_cfg.search.search_n = eff_search_n;
                apply(&mut uaf_cfg);
                let (summary, _) = run_batch_with_distilled(
                    &cfg,
                    data.clone(),
                    &uaf_cfg,
                    distilled.clone(),
                    games,
                    seed,
                )?;
                rows.push(serde_json::json!({
                    "mode": "weights",
                    "preset": name,
                    "distilled_active": distilled.is_some(),
                    "summary": summary.rounded_for_display(),
                }));
            }
        }
        other => return Err(anyhow!("未知 --mode: {other}（可选 apex / weights）")),
    }

    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}
