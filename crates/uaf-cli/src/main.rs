//! 终端前端 bin `uaf`：装配一局 UAF 剧本并打印，或进入在线监听/回放循环
//!
//! 用法：
//! - `uaf [训练员]`：跑局（缺省 `uaf`；可切 `random` / `manual`）；
//! - `uaf online --root <目录>`：在线真机目录监听或离线帧回放；
//! - `uaf search [--seed <n>]`：开局训练决策点跑一次 `FlatSearch`（默认 `Race`）；
//! - `uaf --version`：对齐启动器 `--version` 契约。

mod manual;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use uaf_core::search::SearchTrainer;
use uaf_core::{UafConfig, UafData, UafTrainer, build_game};
use umaai::Config;
use umaai::protocol::{
    BaseParams, FrameKind, FrameSource, connected_payload, error_payload, final_payload, plugin_dir,
};
use umaai::runner::Runner;
use umaai_cli::frontend::{PrintFrontend, PrintOptions, Verbosity};
use umaai_cli::logging::init_logger;
use umaai_cli::render::term;
use umaai_core::Data;
use umasim::game::Game;
use umasim::trainer::RandomTrainer;

/// 统一数据根（代码级配置）：引擎静态数据 + UAF 资产 + 双配置默认层
const DATA_ROOT: &str = "data";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("错误: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--version" | "-V") => {
            println!("uaf {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("online") => run_online(args.collect()),
        Some("search") => run_search(args.collect()),
        Some(trainer) => run_game(trainer),
        None => run_game("uaf"),
    }
}

fn run_online(args: Vec<String>) -> Result<()> {
    let mut root: Option<PathBuf> = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--root" => {
                let value = iter.next().ok_or_else(|| anyhow!("--root 需要一个目录"))?;
                root = Some(PathBuf::from(value));
            }
            other => return Err(anyhow!("未知参数 {other}（online 只支持 --root <目录>）")),
        }
    }
    let root = root.unwrap_or_else(|| PathBuf::from("."));
    init_logger("warn")?;
    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".").context("载入配置失败")?;
    let race_grades = cfg.race_grades()?.to_vec();
    let data = Arc::new(UafData::load(DATA_ROOT).context("载入剧本数据失败")?);
    let uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".").context("载入剧本配置失败")?;
    let scenario_id = u32::try_from(data.scenario_id).context("剧本 ID 必须非负")?;
    // 日服 UAF 友人：凉花 chara 9044（SSR 卡 30188）
    let params = BaseParams {
        extra_count: cfg.inherit().extra_count,
        race_grades: &race_grades,
        friend_chara_id: 9044,
        friend_first_event: 0,
    };
    // 生产真接入：蒸馏头只加载一次，贯穿搜索 rollout 与回退
    let trainer = UafTrainer::load_from_data_dir(uaf_cfg.clone(), DATA_ROOT)
        .context("加载蒸馏头失败（use_distilled=true 时缺失/退化不静默回退）")?;
    eprintln!("distilled={}", trainer.has_distilled());
    let mut source = if plugin_dir(&root).is_dir() {
        FrameSource::open_live(&root)?
    } else {
        FrameSource::open_replay(&root)?
    };
    println!("{}", connected_payload(uaf_ai::SCENARIO_KEY));
    let mut frame_idx: u64 = 0;
    while let Some(frame) = source.next_frame(Duration::from_millis(50))? {
        frame_idx += 1;
        // 每帧派生不同 CRN 种子基底，避免跨回合恒同种子
        let decision_seed =
            0x5541_4637_2026_1223_u64 ^ frame_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let payload = match frame.kind {
            FrameKind::ThisTurn => match uaf_ai::decide_frame_with_trainer(
                &frame.contents,
                &params,
                &uaf_cfg,
                data.clone(),
                decision_seed,
                &trainer,
            ) {
                Ok(value) => value,
                Err(err) => error_payload(uaf_ai::SCENARIO_KEY, &format!("{err:#}")),
            },
            FrameKind::FinalScore => match uaf_ai::final_example(&frame.contents, scenario_id) {
                Ok(value) => value,
                Err(err) => error_payload(uaf_ai::SCENARIO_KEY, &format!("{err:#}")),
            },
        };
        println!("{payload}");
    }
    println!(
        "{}",
        final_payload(
            0,
            uaf_ai::SCENARIO_KEY,
            false,
            None,
            None,
            Some("loop_finished")
        )
    );
    Ok(())
}

fn run_search(args: Vec<String>) -> Result<()> {
    let mut seed: u64 = 0;
    let mut search_n: Option<usize> = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--seed" => {
                let value = iter.next().ok_or_else(|| anyhow!("--seed 需要整数"))?;
                seed = value.parse().context("--seed 必须是 u64")?;
            }
            "--search-n" => {
                let value = iter.next().ok_or_else(|| anyhow!("--search-n 需要整数"))?;
                search_n = Some(value.parse().context("--search-n 必须是 usize")?);
            }
            other => return Err(anyhow!("未知参数 {other}（search 支持 --seed/--search-n）")),
        }
    }
    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".").context("载入配置失败")?;
    let data = Arc::new(UafData::load(DATA_ROOT).context("载入剧本数据失败")?);
    // 用生产配置（含 overlay 粗筛/APEX/蒸馏开关），--search-n 仅作预算覆盖
    let mut uaf_cfg =
        UafConfig::load_with_overlay_file(DATA_ROOT, ".").context("载入剧本配置失败")?;
    if let Some(n) = search_n {
        uaf_cfg.search.search_n = n;
    }
    let trainer = UafTrainer::load_from_data_dir(uaf_cfg.clone(), DATA_ROOT)?;
    let mut game = build_game(&cfg, data)?;
    game.next();
    let out = uaf_core::search::search_root_with_trainer(&game, &uaf_cfg, seed, &trainer)?;
    println!(
        "best={} idx={} distilled={} total_rollouts={} n={:?} means={:?} ce={:?}",
        out.best_action,
        out.best_idx,
        trainer.has_distilled(),
        out.total_rollouts,
        out.candidate_n,
        out.candidate_means,
        out.candidate_ce
    );
    Ok(())
}

fn run_game(trainer_name: &str) -> Result<()> {
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".").context("载入配置失败")?;
    Data::init(DATA_ROOT)?;
    let data = Arc::new(UafData::load(DATA_ROOT).context("载入剧本数据失败")?);
    let uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".").context("载入剧本配置失败")?;

    let consts = &Data::get()?.consts;
    let mut out = std::io::stdout();
    let opts = PrintOptions {
        verbosity: Verbosity::Normal,
        width: term::resolve_width(None),
        color: false,
    };
    let mut fe = PrintFrontend::new(&mut out, opts, consts);
    let game = build_game(&cfg, data)?;
    let mut runner = Runner::new(&cfg, &mut fe)?;
    match trainer_name {
        "uaf" => {
            // 启发式 + 蒸馏头（真加载，缺失/退化报错）
            let trainer = UafTrainer::load_from_data_dir(uaf_cfg, DATA_ROOT)?;
            eprintln!("distilled={}", trainer.has_distilled());
            runner.run_game(game, &trainer, None)?;
        }
        "search" => {
            // RACE+APEX 搜索整局（预算取 uaf_config search_n，rollout 带蒸馏头）
            let trainer = SearchTrainer::load_from_data_dir(uaf_cfg, DATA_ROOT)?;
            eprintln!("distilled={}", trainer.has_distilled());
            runner.run_game(game, &trainer, None)?;
        }
        "random" => {
            runner.run_game(game, &RandomTrainer, None)?;
        }
        "manual" => {
            runner.run_game(game, &manual::ManualTrainer, None)?;
        }
        other => {
            return Err(anyhow!(
                "未知训练员: {other}（可选 uaf / search / random / manual）"
            ));
        }
    }
    Ok(())
}
