# 数值占位登记（STUB / TBD）

| 模块 | 项 | 当前状态 | 替换阶段 |
|---|---|---|---|
| 蒸馏头 | `data/distilled_apex.toml` 权重 | 2026-12-24 fork 自训两轮 ExIt 权重（32局x2048/轮，4352样本，run 51541661407），bench A/B 200v200 search512 delta_mean +1494.5 门禁通过，`use_distilled=true`；生产入口缺失/退化直接报错不静默回退。出处见 PROVENANCE.json 与 docs/distill-retrain-20261224.md | bench 验收后 |
| 搜索 | 事件选项 `select_choice` | 上游已接 `value::select_best_event_choice`（事件决策建模），不再恒选 0 | 已同步 |
| `data/uaf_config.toml` | APEX `temperature/ref_score` | 上游标定 2500/40000（注释称按蒸馏+搜索终局分约 40000–43000）；本 fork 未独立复核分布 | 复核后 |
| 数据出处 | cardDB/umaDB 等静态表 | 日服最新池快照（简中译名层），客户端/master 版本未知，数值未与日服 master 逐字段对账；见 `data/PROVENANCE.json` | 拿到日服 master 后重刷 |
| `uaf-launcher` | `base_url`/证书 | 示例占位 | 发版前 |
