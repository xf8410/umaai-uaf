# 当前待办（TODO）

- [x] Phase 1（S1）：在 `umaai-uaf/` 建立六 crate Workspace 骨架、CI 与文档体系
- [x] Phase 2（S0）：逐行核对旧 `UmaAi` 的 `Game.cpp` / `GameConstants.cpp`，清零 `docs/intake.md` 阻塞项并落盘 `docs/mechanism.md`
- [x] Phase 2（S2）：完成完整 `scenario_uaf.json`、`uaf_config.toml` 与 `uaf-core/src/{data.rs, config.rs}` 强校验及单测
- [x] Phase 2（S3–S4）：实现 `UafState` 状态账本、完整 53 动作（`Xiangtan × Train` + 休息/出行/比赛）与合法性过滤单测
- [x] Phase 2（S5–S6）：实现 UAF 训练数值/连击/红蓝黄 Buff/失败率公式、9 人头分布、5 届运动会、凉花与固定/随机事件管线及机制单测
- [x] Phase 3（S7–S8）：完成手写训练员、估值层、`uaf-ai` 在线帧还原与 `uaf-cli` 面板
- [x] Phase 4（M0–M4）：落地 `RACE + APEX`、峰值回合两阶段粗筛与无蒸馏基线锁定
- [ ] Phase 5：`DistilledPolicy` 实现与生产接线已完成；两轮 APEX ExIt 蒸馏**未完成**（现权重退化，待 CI 重训验收）；启动器配置占位
