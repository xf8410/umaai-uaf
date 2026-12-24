//! # UAF 剧本仓核心（`uaf-core`）
//!
//! 「U.A.F. Ready GO! ～アスリートのキラメキ～」（**UAF 篇** / scenarioId **7**）的机制本体、
//! 训练员、搜索（`RACE + APEX`）、动作残差蒸馏头与局面装配（宿主稳定面）。
//!
//! ## 纪律（详见仓根 `ARCHITECTURE.md`）
//!
//! - **阶段自持**：内部用强类型枚举 [`Stage`]，对外只投影显式赋号的 `StageId`（只增不改）。
//! - **三条随机轴**：局面流 / 事件流从 `BaseGame` 取出，策略流本局面自持，决策流只给 `Trainer`。
//! - **数据与配置由宿主注入**：本 crate 不写死路径；引擎静态表走 `umaai_core::Data`，
//!   剧本资产与配置由 [`UafData`] / [`UafConfig`] 载入。
//! - **搜索接入**：实现 `FlatSearchGame`，分支只能经 `fork_for_rollout` 创建。

pub mod config;
pub mod data;
pub mod game;
pub mod heads;
pub mod search;
pub mod skill_eval;
pub mod testing;
pub mod trainer;
pub mod value;

pub use config::UafConfig;
pub use data::UafData;
pub use game::{Action, Stage, TrainingPreview, UafGame, UafView, build_game};
pub use heads::DistilledPolicy;
pub use trainer::UafTrainer;

/// UAF 育成最大回合（0 基，共 78 回合）
pub const MAX_TURN: i32 = 77;
