# UAF S0 机制核对清单（intake）

> 状态：**S0 通过**（所有机制与数值均已对照 `../UmaAi` 与 `uaf_memo.md` 核对并落盘至 [`mechanism.md`](mechanism.md) 与 `data/scenario_uaf.json`）。

| # | 剧本形态 | 核对状态 | 落盘位置 |
|---|---|---|---|
| 1 | 阶段与决策点（78 回合、夏合宿、出道/目标/URA 赛、自选赛等级表、`StageId` 投影） | **已确认** | [`mechanism.md`](mechanism.md) §1 |
| 2 | 54 动作空间、相谈合法性与训练限制禁 Link | **已确认** | [`mechanism.md`](mechanism.md) §2 |
| 3 | 三色训练等级、上下层各 100 封顶、连击加成、红/蓝/黄 Buff 与失败率公式 | **已确认** | [`mechanism.md`](mechanism.md) §3–4、`data/scenario_uaf.json` |
| 4 | 5 届运动会胜线、单届综合优胜奖励与终局结算 | **已确认** | [`mechanism.md`](mechanism.md) §5、`data/scenario_uaf.json` |
| 5 | 8/9 人头分布、Link 角色与凉花 SSR/R 固有及 5 段出行 | **已确认** | [`mechanism.md`](mechanism.md) §6、`data/scenario_uaf.json` |
| 6 | 搜索（`RACE + APEX` + 峰值两阶段粗筛）与单头动作残差蒸馏 | **已确认** | [`mechanism.md`](mechanism.md) §7、`data/uaf_config.toml` |
| 7 | 在线帧还原与真机协议实帧对拍（已实现 `restore.rs`，待实帧验证键名与色编码） | **待真机对拍** | [`stubs.md`](stubs.md) |
