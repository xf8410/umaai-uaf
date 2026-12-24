# umaai-uaf（UAF 剧本仓）

`umaai-next` 引擎仓的「U.A.F. Ready GO! ～アスリートのキラメキ～」（**UAF 篇** / scenarioId **7**）独立实现仓，提供**离线模拟**、**在线帧决策（RACE + APEX + 蒸馏头 + 运气分追踪；上游 2026-12-23 九提交已同步，见 docs/stubs.md）**、**测卡与扫参工具**及 **Windows 发布启动器**（不含复盘模块）。

## 1. 数据准备

将 `umaai-next/gamedata/` 下的 6 张静态表（`cardDB.json`、`umaDB.json`、`events.json`、`text_data_dict.json`、`constants.json`、`manifest.json`）与 `ai_config.toml` 拷入本仓 `data/` 目录（测试在未拷贝时会自动回退读取并列目录 `../umaai-next/gamedata/`）。

## 2. 快速开始

```powershell
cargo run --release --bin uaf --
cargo run --release --bin uaf -- random
cargo run --release --bin uaf -- manual
cargo run --release --bin uaf -- search --seed 7 --search-n 512
cargo run --release --bin uaf -- search-game   # 整局 RACE+APEX（预算取 uaf_config）
cargo run --release --bin uaf -- online --root <游戏或帧目录>
```

## 3. 开发验收

```powershell
cargo fmt --all --check
cargo check --workspace --all-targets --offline
cargo test --workspace --release --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
deslop-please --allow .deslop-please.allow
```

## 4. 深入文档

| 文档 | 用途 |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Crate 拓扑、模块落点与架构约束 |
| [`GLOSSARY.md`](GLOSSARY.md) | UAF 领域术语与官方译名 |
| [`docs/README.md`](docs/README.md) | 机制、S0 核对、待办与 ADR 文档索引 |

## 日服口径

- scenarioId 7，默认卡组含凉花 SSR 30188，在线帧校验 scenarioId、友人 chara 9044。
- 数据为日服最新池快照（简中译名），版本出处见 `data/PROVENANCE.json`，未知项不冒充。
- 蒸馏：上游新权重 `w_state` 非零、`use_distilled=true`；缺失/退化时生产入口直接报错不静默回退。重训走 GitHub Actions `Distill train (CI)`。
- fork 同步：上游 `LaplaceTor/umaai-uaf` master 2927fa5（9 提交）已合并；日服口径（凉花默认组、scenarioId 校验、PROVENANCE、CI master 触发、五配卡 bench）保留。
