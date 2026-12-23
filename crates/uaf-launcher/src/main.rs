//! UAF 发布启动器薄壳：只声明剧本常量，菜单 / 自检 / 数据与程序更新都在引擎 `umaai-launcher`。

use std::process::ExitCode;

use umaai_launcher::{
    AppConfig, BrandConfig, ChannelDest, ChannelGuard, ChannelSpec, ChecksConfig, FramesConfig,
    LauncherConfig, LayoutConfig, ProgramConfig, SourceConfig,
};

/// 数据侧频道表（发版前按真实更新源调整）
const CHANNELS: [ChannelSpec; 1] = [ChannelSpec {
    id: "uaf_data",
    label: "UAF 剧本数据",
    dest: ChannelDest::Data,
    guard: ChannelGuard::ExactSet(&["scenario_uaf.json"]),
    schema_gated: true,
    local_version: None,
}];

/// 程序更新包内文件白名单（严格字典序）
const PROGRAM_FILES: [&str; 4] = [
    "bin/uaf.exe",
    "data/distilled_apex.toml",
    "data/uaf_config.toml",
    "uaf-ai.exe",
];

/// UAF 启动器配置（编译期常量注入）
const CONFIG: LauncherConfig = LauncherConfig {
    brand: BrandConfig {
        window_title: "UAF AI",
        header_title: "UAF AI · Ready GO!",
        version: "0.1.0",
    },
    app: AppConfig {
        launcher_exe_stem: "uaf-ai",
        core_exe_stem: "uaf",
        core_dir: "bin",
        companion_exe_stem: "UmaAiBoard",
        online_subcommand: "online",
    },
    layout: LayoutConfig {
        data_dir: "data",
        portable_dir: ".portable",
        plugin_parent: "PluginData",
        plugin_name: "UafPlugin",
    },
    frames: FramesConfig {
        this_turn: "thisTurn.json",
        final_score_suffix: "_finalScore.json",
        game_prefix: "game",
    },
    checks: ChecksConfig {
        disable_env: "UAF_NO_UPDATE_CHECK",
        fresh_secs: 120,
        connect_timeout_secs: 5,
        total_timeout_secs: 8,
        detail_chars: 28,
    },
    source: SourceConfig {
        base_url: "https://cdn.example/uaf",
        headers: &[],
    },
    channels: &CHANNELS,
    schema_manifest: "data/manifest.json",
    program: ProgramConfig {
        channel: "program",
        protocol: 1,
        files: &PROGRAM_FILES,
        launcher_rel: "uaf-ai.exe",
        core_rel: "bin/uaf.exe",
        thumbprints: &["0000000000000000000000000000000000000000"],
        updated_env: "UAF_UPDATED",
        work_root: ".uaf-update",
        temp_dir: "program",
    },
};

fn main() -> ExitCode {
    umaai_launcher::run(&CONFIG)
}
