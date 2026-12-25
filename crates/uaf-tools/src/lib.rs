//! # UAF 外围离线工具（`uaf-tools`）
//!
//! 规划子命令与 bin（不含复盘模块）：
//! - `bench`：性能微基准、基线校验、APEX 分布标定；
//! - `distill`：APEX ExIt 蒸馏样本采集（支持 `--decks all` 多卡组混合采样）；
//! - `cardtest`：配对测卡；
//! - `sweep`：开局因子与超参扫参。

use anyhow::{Result, anyhow};

/// UAF 当期标准主推卡组预设（`[速, 耐, 力, 根, 智]` + 1 友人 `301884`）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeckPreset {
    /// 配卡简称（如 `"21101"`）
    pub name: &'static str,
    /// 6 张满破支援卡 ID（`card_id * 10 + 4`）
    pub cards: [u32; 6],
}

/// 4 套 UAF 当期主推满破卡组：21101 / 21011 / 21110 / 20111
pub const UAF_DECK_PRESETS: &[DeckPreset] = &[
    // 2速 1耐 1力 0根 1智 + 1友：神鹰 / 大鸣大放 / 万籁争鸣 / 目白高峰(力) / 目白麦昆(智) / 都留岐凉花
    DeckPreset {
        name: "21101",
        cards: [301614, 301784, 301734, 301754, 301724, 301884],
    },
    // 2速 1耐 0力 1根 1智 + 1友：神鹰 / 大鸣大放 / 万籁争鸣 / 黄金巨匠(根) / 目白麦昆(智) / 都留岐凉花
    DeckPreset {
        name: "21011",
        cards: [301614, 301784, 301734, 301874, 301724, 301884],
    },
    // 2速 1耐 1力 1根 0智 + 1友：神鹰 / 大鸣大放 / 万籁争鸣 / 目白高峰(力) / 黄金巨匠(根) / 都留岐凉花
    DeckPreset {
        name: "21110",
        cards: [301614, 301784, 301734, 301754, 301874, 301884],
    },
    // 2速 0耐 1力 1根 1智 + 1友：神鹰 / 大鸣大放 / 目白高峰(力) / 黄金巨匠(根) / 目白麦昆(智) / 都留岐凉花
    DeckPreset {
        name: "20111",
        cards: [301614, 301784, 301754, 301874, 301724, 301884],
    },
];

/// 解析 `--decks` 参数（支持 `"all"` 或逗号分隔的预设名如 `"21101,21011,21110,20111"`）
pub fn parse_deck_presets(spec: &str) -> Result<Vec<DeckPreset>> {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(UAF_DECK_PRESETS.to_vec());
    }
    let mut out = Vec::new();
    for token in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let preset = UAF_DECK_PRESETS
            .iter()
            .copied()
            .find(|p| p.name == token)
            .ok_or_else(|| {
                anyhow!("未知卡组预设: {token:?}（可选: 21101, 21011, 21110, 20111, all）")
            })?;
        if !out.contains(&preset) {
            out.push(preset);
        }
    }
    if out.is_empty() {
        return Err(anyhow!(
            "--decks 不能为空（可选: 21101, 21011, 21110, 20111, all）"
        ));
    }
    Ok(out)
}
