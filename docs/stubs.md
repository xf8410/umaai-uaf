# 数值占位登记（STUB / TBD）

| 模块 | 项 | 当前占位 | 替换阶段 |
|---|---|---|---|
| `uaf-launcher/src/main.rs` | `SourceConfig.base_url` 与发布证书 `thumbprints` | 示例占位值 | Phase 5 发版前 |
| `crates/uaf-core/src/game/restore.rs` | 真机插件 `uaf_trainingColor` 编码基数与扩展段字段实帧对拍 | 按旧 `Protocol.cpp`（`1..=3`）实现 | 真机联调时 |
| 蒸馏头 | `data/distilled_apex.toml` | fork自训权重补零至27/21维（新特征权重0），上游PKPO权重未采用 | 重训后 |
