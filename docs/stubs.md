# 数值占位登记（STUB / TBD）

| 模块 | 项 | 当前状态 | 替换阶段 |
|---|---|---|---|
| 蒸馏头 | `data/distilled_apex.toml` 权重 | **退化**：`w_state` 768 个数全零，状态通路死亡；生产接线已真接入（注入式 trainer），但 `use_distilled` 默认关，启用时缺失/退化直接报错。CI `Distill train` workflow 重训非退化权重并验收后才可开启 | 重训验收后 |
| 搜索 | 事件选项 `select_choice` | 恒选 0（stub），搜索 rollout 事件决策未建模 | 后续 |
| `data/uaf_config.toml` | APEX `temperature/ref_score` | 2500/45000 未按 UAF 终局分布标定 | 标定后 |
| 数据出处 | cardDB/umaDB 等静态表 | 日服最新池快照（简中译名层），客户端/master 版本未知，数值未与日服 master 逐字段对账；见 `data/PROVENANCE.json` | 拿到日服 master 后重刷 |
| `uaf-launcher` | `base_url`/证书 | 示例占位 | 发版前 |
