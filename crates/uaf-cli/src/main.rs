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
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use rand::SeedableRng;
use rand::rngs::StdRng;
use uaf_core::game::distribute::RYOKA_CHARA_ID;
use uaf_core::heads::distilled_head::DistilledPolicy;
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

fn load_distilled_if_enabled(uaf_cfg: &UafConfig) -> Result<Option<Arc<DistilledPolicy>>> {
    if uaf_cfg.trainer.use_distilled {
        DistilledPolicy::load_optional(DATA_ROOT).context("载入蒸馏残差头失败")
    } else {
        Ok(None)
    }
}

/// 为在线帧派生非零动态搜索种子（混合会话启动熵、帧序号与帧内容 FNV-1a 哈希，避免全回合写死 seed=0）
fn derive_online_seed(session_salt: u64, frame_seq: u64, frame_contents: &str) -> u64 {
    let mut h: u64 =
        0xcbf2_9ce4_8422_2325 ^ session_salt ^ frame_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &b in frame_contents.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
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
    let distilled = load_distilled_if_enabled(&uaf_cfg)?;
    let scenario_id = u32::try_from(data.scenario_id).context("剧本 ID 必须非负")?;
    let params = BaseParams {
        extra_count: cfg.inherit().extra_count,
        race_grades: &race_grades,
        friend_chara_id: RYOKA_CHARA_ID,
        friend_first_event: 0,
    };
    let mut source = if plugin_dir(&root).is_dir() {
        FrameSource::open_live(&root)?
    } else {
        FrameSource::open_replay(&root)?
    };
    let session_salt = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x5541_465F_5345_4544, |d| d.as_nanos() as u64);
    let mut frame_seq: u64 = 0;
    let mut session = uaf_ai::OnlineSession::new(78)?;
    println!("{}", connected_payload(uaf_ai::SCENARIO_KEY));
    while let Some(frame) = source.next_frame(Duration::from_millis(50))? {
        frame_seq = frame_seq.wrapping_add(1);
        let decision_seed = derive_online_seed(session_salt, frame_seq, &frame.contents);
        let payload = match frame.kind {
            FrameKind::ThisTurn => match session.decide_frame(
                &frame.contents,
                &params,
                &uaf_cfg,
                data.clone(),
                distilled.clone(),
                decision_seed,
            ) {
                Ok(value) => value,
                Err(err) => error_payload(uaf_ai::SCENARIO_KEY, &format!("{err:#}")),
            },
            FrameKind::FinalScore => match session.handle_final_frame(&frame.contents, scenario_id)
            {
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
    let mut target_turn: i32 = 0;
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
            "--turn" => {
                let value = iter.next().ok_or_else(|| anyhow!("--turn 需要整数"))?;
                target_turn = value.parse().context("--turn 必须是 i32")?;
            }
            other => {
                return Err(anyhow!(
                    "未知参数 {other}（search 支持 --seed <n> / --search-n <n> / --turn <t>）"
                ));
            }
        }
    }
    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".").context("载入配置失败")?;
    let data = Arc::new(UafData::load(DATA_ROOT).context("载入剧本数据失败")?);
    let mut uaf_cfg =
        UafConfig::load_with_overlay_file(DATA_ROOT, ".").context("载入剧本配置失败")?;
    if let Some(n) = search_n {
        uaf_cfg.search.search_n = n;
    }
    let trainer =
        UafTrainer::load_from_data_dir(uaf_cfg.clone(), DATA_ROOT).context("载入训练员失败")?;
    let mut game = build_game(&cfg, data)?;
    game.set_rule_master(seed);
    let mut begin_rng = StdRng::seed_from_u64(seed);
    loop {
        if game.turn() >= target_turn
            && game.stage == uaf_core::game::Stage::Train
            && !game.list_actions()?.is_empty()
        {
            break;
        }
        game.run_stage(&trainer, &mut begin_rng)?;
        if !game.next() {
            return Err(anyhow!("在到达目标回合 {target_turn} 前已结束对局"));
        }
    }
    let started = std::time::Instant::now();
    let out = uaf_core::search::search_root_with_trainer(&game, &uaf_cfg, &trainer, seed)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "turn={} actions={} coarse={}({}) rollouts={} elapsed_ms={:.1} best={} idx={} distilled={} ess={:.1}%",
        game.turn(),
        out.actions.len(),
        out.coarse_filtered,
        out.coarse_survivors,
        out.total_rollouts,
        elapsed_ms,
        out.best_action,
        out.best_idx,
        trainer.has_distilled(),
        out.best_ess_ratio * 100.0,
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
            let trainer =
                UafTrainer::load_from_data_dir(uaf_cfg, DATA_ROOT).context("载入训练员失败")?;
            runner.run_game(game, &trainer, None)?;
        }
        "random" => {
            runner.run_game(game, &RandomTrainer, None)?;
        }
        "manual" => {
            runner.run_game(game, &manual::ManualTrainer, None)?;
        }
        other => {
            return Err(anyhow!("未知训练员: {other}（可选 uaf / random / manual）"));
        }
    }
    Ok(())
}
