# UAF 机制规格（mechanism）

> 剧本：「U.A.F. Ready GO! ～アスリートのキラメキ～」（`uaf` / `scenarioId = 7`）
> 真值来源：`../UmaAi/UmaSimulator/Game/{Game.h, Game.cpp, Action.h, Action.cpp}` 与 `uaf_memo.md`（已同步核对当前实现）。

## 1. 基础参数与回合赛程

- **总回合数**：`0..=77`（78 回合），出道战 `turn = 11`，URA 赛 `turn = 73 / 75 / 77`。
- **夏合宿**：`turn ∈ 36..=39` 与 `turn ∈ 60..=63`（训练设施强制 Lv5，即下标 4；连击副属性按 Lv5 取 3；禁止出行与治病，休息固定体力 +40、干劲 +1）。
- **初始五维上限（1200 以上不减半坐标，与 `umaai-next` 一致）**：`[2200, 1800, 1800, 1800, 1400]`（游戏内显示 `1700 / 1500 / 1500 / 1500 / 1300`）。正向属性增量直接累加并在 > 1200 时向下偶数对齐；负向扣减在 > 1200 时按不折半（2 倍坐标）扣减。
- **相谈次数**：开局 `3` 次；在 `turn = 11`（出道战）及每次运动会（`turn = 23 / 35 / 47 / 59 / 71`）结算时重置为 `3` 次。
- **比赛与新年**：生涯目标赛与 URA 赛扣 15 体力并记入 `last_turn_not_train`（生涯目标赛基础 `(3, 45)` 吃 `race_bonus`）；自选赛按赛程表 `race_grades` 校验可赛性与 G1/G2-3/OP 奖励；经典年/古马年新年事件统一由 `turn = 24 / 48` 的 `Stage::Begin`（`events.json` `4009 / 4010`）结算，避免双算。

## 2. 动作空间与合法性（54 动作）

- **编码**：`0..=49` 为 `xiangtan_type * 5 + train`（`xiangtan_type ∈ 0..10`，`train ∈ 0..5`）；`50 = 休息`、`51 = 出行`、`52 = 比赛`、`53 = 治病`。
- **相谈映射**：
  - `0`：不相谈（耗 0）。
  - `1..=6`：单色互转 `蓝→红 / 蓝→黄 / 红→蓝 / 红→黄 / 黄→蓝 / 黄→红`（耗 1 次；要求盘面存在 `from` 色，且所选训练原色须为 `from` 或 `to`）。
  - `7..=9`：全转 `全蓝 / 全红 / 全黄`（耗 2 次；要求其余两色均在盘面存在）。
- **合法性边界**：
  - 生涯/URA 比赛回合 `list_actions()` 为空；
  - 训练限制（`locked_training`）生效时仅允许执行锁定训练，且**不触发同色 Link 训练**；
  - 夏合宿禁出行与治病；自选赛需满足 `can_self_race()`；治病需处于异常状态且非夏合宿。

## 3. 三色训练等级、连击与 Buff 机制

- **等级范围**：`training_level[color][train]` 初值 `1`，上限 `100`；非夏合宿训练设施档位映射 `1..19 → Lv1(0)`、`20..29 → Lv2(1)`、`30..39 → Lv3(2)`、`40..49 → Lv4(3)`、`50..100 → Lv5(4)`。
- **每回合颜色刷新**：每非比赛回合 5 个训练位独立均匀随机取 `0(蓝) / 1(红) / 2(黄)`。
- **单训练位等级增量**：
  - `base = 3 + card_num_level_bonus[level_card_num]`，其中 `card_num_level_bonus = [0, 1, 2, 2, 3, 3]`，`level_card_num` 包含编成支援卡与编成外非卡凉花（排除理事长/记者）。
  - 若该训练位有彩圈（含普通卡羁绊 ≥ 80 与团队卡开 Buff，`shining_num > 0`），`base *= 2`。
  - 加上该训练位 Link 角色数 `link_num`；若上回合未训练（休息/出行/比赛/治病），再 `+3`。
  - 训练成功后，无训练限制时同色所有训练位同步加上各自 `level_gain[i]`（封顶 100）；有训练限制时仅当前训练位升级。
- **等级总和 Buff（按颜色独立累计）**：
  - 回合末检查各色 5 项等级总和 `total = sum(training_level[c][0..5])`，每跨过 `50` 的整数倍（`total / 50 > buff_activated[c]`），该色 `buff_num[c] += 2 * (new_tier - old_tier)`。
  - 每次执行训练动作后（无论成败），所有 `buff_num[c] > 0` 均 `-1`。
  - **蓝 Buff（`color = 0`）**：训练收益额外加 `floor(level_gain[i] / 2) + 1`（五维各项）与 `+20 PT`（不吃大会/红 Buff 倍率）。
  - **红 Buff（`color = 1`）**：当前所选训练对应主属性乘以 `1 + 0.01 * red_buff_bonus[color_num]`，`red_buff_bonus = [0, 0, 30, 45, 54, 60]`。
  - **黄 Buff（`color = 2`）**：当回合训练位所有支援卡强制亮红点（`is_hint = true`），点击后从同一参加卡独立抽取 2 次（可组合技能 Hint 与属性 Hint）。

## 4. 训练收益与失败率公式

- **基础表**：`training_basic_value[color][train][level][0..7]`（`0..5` 为五维、`5` 为 PT、`6` 为基础体力变化 `-15`）；详见 `data/scenario_uaf.json`。
- **连击基础值加成（仅当非训练限制且同色数 `color_num >= 2`）**：
  - 对同色且非当前训练位 `t` 的属性 `i`：非夏合宿按 `splevel < 30 → +1`，`< 50 → +2`，`>= 50 → +3`（夏合宿强制 Lv5 → `+3`）；
  - 连击基础 PT 统一 `+color_num`（`リンク数 × 1`）；
  - 原基础值为 0、因连击从 0 变正的副属性，吃 `card_mul` 但不吃支援卡副属性 bonus 与马娘成长率。
- **训练值计算**：
  1. 卡片效果经 `card.calc_training_effect(self, train)` 计算（含闪彩型 `unique_effect_type == 13`）；对引擎暂未实现的 `unique_effect_type == 16`（如 `[力]目白高峰`），在剧本侧按 `cardDB.json` `uniqueEffectParam` 与回合进度渐进补算（`T<12:0 / T<18:1 / T<24:2 / T>=24:cap`）。
  2. `card_mul = (1 + 0.05 * support_card_num) * (1 + 0.01 * xunlian) * (1 + 0.1 * (motivation - 3) * (1 + 0.01 * ganjing)) * prod(1 + 0.01 * youqing_shining)`（编成外非卡凉花不计入 `support_card_num`）。
  3. 下层：`lower_raw = min(floor((basic + bonus) * card_mul * uma_bonus), 100)`，再按 1200+ 偶数对齐得 `lower`。
  4. 从**未截断**的下层与连击基础值出发，主属性乘 `1 + 0.01 * link_num_bonus[color_num]`（常规 `[0,0,10,20,25,30]`，夏合宿 `[0,0,20,30,35,40]`）及红 Buff，全 6 项乘三色胜场总加成 `1 + 0.01 * uaf_training_bonus`，再加蓝 Buff 得 `total_f`。
  5. **上下层独立 100 封顶**：下层溢出自动留在 `total_f - lower` 并入上层，`upper = clamp(floor(total_f) - lower, 0, 100)`，`val = calculate_real_status_gain(lower + upper)`（五维与 PT 均适用，总值最高 200）。
- **体力与失败率**：
  - 基础体力消耗表 `LINK_VITAL_COST = [15, 15, 16, 17, 17, 18]`（3/4 连同为 17，5 连 18）；`vital_cost_basic = max(0, LINK_VITAL_COST[color_num] - wiz_shining_vital_bonus)`，再乘体力消耗下降倍率（UAF 训练不回体力）。
  - 失败率二次公式：`x0 = 50.4`，`dif = max(0, x0 - vital)`，`f = clamp(0.025 * dif^2 + 1.25 * dif, 0, 99) * fail_rate_mul`，四舍五入后加 `failure_rate_bias` 并限幅 `[0, 100]`。
- **PT 与 Hint 严格分离（对齐 `umaai-matsuri`）**：
  - 训练陪跑：理事长与编成外非卡凉花按羁绊 `<40 / <60 / <80 / >=80` 给予 `+2 / +3 / +4 / +5` 真实 PT（羁绊 `+7`），记者给予同档主属性（羁绊 `+9`）。
  - 红点 Hint 严格分轨：`event_probs.hint_attr`（`16.7%`，对齐 `umaai-matsuri`）给属性 Hint（纯属性，不加虚构 PT）；技能 Hint 记入 `card.total_hints`（单卡上限 `5 * card_hint_skill_count`，缺省 60），经 `hint_efficiency = 0.92` 与小数结转 `hint_carry` 记入 `uma.total_hints`；两次继承（`turn = 29 / 53`）同步按 `inherit_hint_per_wave = 12.0` 写入白因子折扣 Hint，与技能池分母 `inherit_skill_count` 对齐。
  - 随机事件统一走引擎 `data/events.json`（与 `umaai-matsuri` 同口径：支援卡连续 `8001..8003`、马娘 `5001..5007` + 大胃王 `5010`、掉干劲 `drop_motivation = 0.10` `-5` 体 / `-1` 干劲），非合宿训练后按 `extra_train = 0.15` 触发追加训练（加练）。

## 5. 五届运动会与终局奖励

- **举办回合与胜线**：第 `n ∈ 0..5` 届分别在 `turn = 23 / 35 / 47 / 59 / 71`，单项胜线 `level_req = 10 + 10 * n`（即 `10 / 20 / 30 / 40 / 50`），共 15 项。
- **单届奖励**：
  - `win_count < 12`：全属性 `+(n == 0 ? 3 : 5*n)`，PT `+(30 + 10*n)`（无 Link+3 / 体力 / 干劲 / 理事长羁绊）。
  - `win_count >= 12`（综合优胜）：理事长羁绊 `+5`，全属性 `+(5 + 5*n)`（Link 育成马再 `+3`），PT `+(40 + 10*n)`，干劲 `+1`，体力 `+15`；第 4/5 届分别发放固定剧本 Hint（`バーニングソウル Lv1` / `全身全霊 Lv1`）。
  - 注：大会粉丝数奖励因引擎 `umaai_next` 的 `Uma` 不建模粉丝数字段（赛程门槛由 `free_races` 抽象）而省略。
- **S9 后事件（`turn = 65`）**：干劲 `+1`；前 4 届运动会均综合优胜（`>= 12` 胜）时发放 `決死の覚悟 Lv1`（`total_hints += 1`）。
- **终局结算（`turn = 77` URA3 后）**：
  - 5 届均 15 胜：全属性 `+55`、PT `+140`、`爆熱のキラメキ！ Lv3`（`total_hints += 3`）；
  - 5 届均 ≥ 12 胜（至少 1 届 < 15）：全属性 `+30`、PT `+90`、`爆熱のキラメキ！ Lv1`（`total_hints += 1`）；
  - 其余：全属性 `+20`、PT `+70`、`バーニングソウル Lv1`（`total_hints += 1`）。

## 6. 友人卡「都留岐凉花」与人头分布

- **识别与人头槽位（8/9 位）**：`0..=5` 为支援卡（仅按 SSR `30188` / R `10104` 识别凉花，不误判其他友人卡），`6` 理事长，`7` 记者（`turn > 12` 登场），未带凉花卡时槽 `8` 追加编成外非卡凉花。
- **分布规则**：第一轮分配友人/团卡/理事长/记者（每训练位至多 1 人）；第二轮分配普通支援卡与编成外非卡凉花（单槽 1/6，不与理事长/记者互斥，每训练位总人数上限 5）；普通卡基础 Hint 率读取引擎 `constants.base_hint_rate`（`7.5%`）。
- **SSR 凉花固有**：羁绊 `>= 60` 后，6 张支援卡的不在权重减半。
- **凉花事件与 5 段出行**：
  - 首次点击：阶段 `0→1`，速/智 `+5`（受事件加成）、羁绊 `+10`、干劲 `+1`（不加体力上限）。
  - 回合末解锁出行：阶段 `1` 每回合概率 `0.08`（羁绊 `< 60`）或 `0.15`（`>= 60`），解锁后阶段 `1→2`，体力上限 `+4`、回复 `20`、干劲 `+1`、羁绊 `+5`。
  - 5 段出行：每次全 15 项竞技等级 `+1`（封顶 100）；第 3 段双选项均干劲 `+1`、羁绊 `+7`；第 5 段 75% 大成功 / 25% 成功，均干劲 `+1` 并给 `機先の勝負 Lv1`（`total_hints += 1`）。
  - 固定事件：`turn = 24`（`Stage::Begin` C 新年：体力上限 `+4`、回复 `10`、干劲 `+1`、速 `+10`、羁绊 `+7`、`末脚 Lv3`）；`turn = 77`（满 5 段速/智 `+30`、PT `+45`，未满速/智 `+25`、PT `+35`）。

## 7. 搜索与蒸馏范式（目标生产配置）

- **技能池估值**：`pt_favor_rate = 1.0`；`Game::score_parts` 通过 `data/cardSkillPool.json`（含 UAF `scenarioFixedSkills["7"]`）构造卡组级两段凹函数技能池先验（针对 UAF `3.5K–4.5K` 真实终局 PT 拟合：`knee_ratio = 0.33, k_hi = 1.77, k_lo = 1.28, tail_slope = 0.10, inherit_hint_per_wave = 12.0`），在线模式结合真机 `skillHints` 实时修正。
- **搜索**：`scheme = "race"` + `[search.apex] enabled = true`（`temperature = 1500.0, ref_score = 38500.0, min_ess_ratio = 0.15`）；峰值回合（合法动作数 `> coarse_threshold = 10`）先经蒸馏先验预剪（`coarse_prefilter = 16`）再走两阶段 CRN 粗筛（`coarse_n = 24, coarse_keep = 6`）并强制保送 `policy_argmax`；均值与标准差直接取 `UafTerminal` 原始终局分。
- **蒸馏**：单头纯栈 `DistilledPolicy`（`27×21` v4 特征、32 隐单元、1,921 `f32`、`clamp(±1500)`，`data/distilled_apex.toml`），经 4 卡组两轮 APEX ExIt（Mean Head 暖启）+ `rl_sample` 纯高 $K$ PKPO（`K = 16`）训练落盘。
