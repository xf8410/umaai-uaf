# UAF 5 decks bench 2026-12-23

run 51370954382 sha d3ed26635468c453fada6b69b7f7b8c9a270590c

| job | games | mean | stdev | p50 | p90 | max | apex_ce | all_win | avg_level | cards |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| heuristic-deck1-base-2spd | 200 | 34498.705 | 1764.5781986271816 | 34449.0 | 36954.0 | 38451.0 | 35096.60104624679 | 0.465 | 1216.185 | [302424, 302464, 302564, 302644, 302484, 301884] |
| heuristic-deck2-3spd | 200 | 34483.26 | 1889.406421479413 | 34454.0 | 36860.0 | 39343.0 | 35141.512306534976 | 0.345 | 1174.275 | [302424, 302464, 302754, 302564, 302484, 301884] |
| heuristic-deck3-sta-link | 200 | 36760.935 | 2043.7988402167562 | 37119.0 | 39136.0 | 41190.0 | 37483.25616479087 | 0.605 | 1267.46 | [302754, 302864, 302584, 302734, 303064, 301884] |
| heuristic-deck4-pwr-guts | 200 | 34203.475 | 1824.813131308512 | 34326.0 | 36320.0 | 38162.0 | 34802.261197419895 | 0.58 | 1212.45 | [302424, 302434, 302564, 302644, 302884, 301884] |
| heuristic-deck5-balanced-link | 200 | 36399.23 | 2038.9936470138434 | 36475.0 | 38821.0 | 41423.0 | 37149.745934780425 | 0.755 | 1293.61 | [302464, 302584, 302734, 302644, 302484, 301884] |
| search-deck1-base-2spd | 4 | 37835.0 | 1985.240035864681 | 37457.0 | 40592.0 | 40592.0 | 38480.16063448187 | 0.75 | 1227.5 | [302424, 302464, 302564, 302644, 302484, 301884] |
| search-deck2-3spd | 4 | 39255.75 | 776.9776380308509 | 39236.0 | 40275.0 | 40275.0 | 39348.377232819985 | 1.0 | 1198.25 | [302424, 302464, 302754, 302564, 302484, 301884] |
| search-deck3-sta-link | 4 | 40544.75 | 1135.6708369945932 | 41193.0 | 41430.0 | 41430.0 | 40714.612512974 | 1.0 | 1260.75 | [302754, 302864, 302584, 302734, 303064, 301884] |
| search-deck4-pwr-guts | 4 | 36265.0 | 1938.179558245314 | 35912.0 | 39014.0 | 39014.0 | 36894.5993780633 | 0.5 | 1242.5 | [302424, 302434, 302564, 302644, 302884, 301884] |
| search-deck5-balanced-link | 4 | 38858.25 | 1215.8992214269515 | 39448.0 | 40244.0 | 40244.0 | 39076.92747840559 | 1.0 | 1259.25 | [302464, 302584, 302734, 302644, 302484, 301884] |

## calc_score excerpt
```
umaai_next/crates/umaai/src/protocol/final_score.rs:115:    pub fn calc_score(&self) -> Result<i32> {
umaai_next/crates/umaai/src/protocol/final_score.rs-116-        Uma {
umaai_next/crates/umaai/src/protocol/final_score.rs-117-            five_status: self.five_status,
umaai_next/crates/umaai/src/protocol/final_score.rs-118-            five_status_limit: self.five_status_limit,
umaai_next/crates/umaai/src/protocol/final_score.rs-119-            skill_pt: self.skill_pt,
umaai_next/crates/umaai/src/protocol/final_score.rs-120-            skill_score: 0,
umaai_next/crates/umaai/src/protocol/final_score.rs-121-            total_hints: self.total_hints,
umaai_next/crates/umaai/src/protocol/final_score.rs-122-            ..Default::default()
umaai_next/crates/umaai/src/protocol/final_score.rs-123-        }
umaai_next/crates/umaai/src/protocol/final_score.rs-124-        .calc_score()
umaai_next/crates/umaai/src/protocol/final_score.rs-125-    }
umaai_next/crates/umaai/src/protocol/final_score.rs-126-
umaai_next/crates/umaai/src/protocol/final_score.rs-127-    /// 终局评分对应的档次名
umaai_next/crates/umaai/src/protocol/final_score.rs-128-    pub fn rank_name(&self) -> Result<String> {
umaai_next/crates/umaai/src/protocol/final_score.rs-129-        Ok(Data::get()?.consts.get_rank_name(self.calc_score()?).to_string())
umaai_next/crates/umaai/src/protocol/final_score.rs-130-    }
umaai_next/crates/umaai/src/protocol/final_score.rs-131-}
umaai_next/crates/umaai/src/protocol/final_score.rs-132-
umaai_next/crates/umaai/src/protocol/final_score.rs-133-/// 解析终局帧并校验剧本 id
umaai_next/crates/umaai/src/protocol/final_score.rs-134-///
umaai_next/crates/umaai/src/protocol/final_score.rs-135-/// 帧内 `scenario_id` 必须等于 `expected_scenario_id`：终局帧与回合帧同目录，
umaai_next/crates/umaai/src/protocol/final_score.rs-136-/// 目录里可能躺着别的剧本的终局帧。不匹配时错误信息带**帧内实际 id 与期望 id**，
umaai_next/crates/umaai/src/protocol/final_score.rs-137-/// 便于直接核对 `master` 数据。三道闸的另两道（`is_usable` 与局号匹配）
umaai_next/crates/umaai/src/protocol/final_score.rs-138-/// 由调用方按顺序自行执行。
umaai_next/crates/umaai/src/protocol/final_score.rs-139-pub fn parse_final_score(frame: &str, expected_scenario_id: u32) -> Result<FinalScoreFrame> {
umaai_next/crates/umaai/src/protocol/final_score.rs-140-    let parsed = FinalScoreFrame::parse(frame).context("终局帧解析失败")?;
umaai_next/crates/umaai/src/protocol/final_score.rs-141-    if parsed.scenario_id != expected_scenario_id {
umaai_next/crates/umaai/src/protocol/final_score.rs-142-        bail!(
umaai_next/crates/umaai/src/protocol/final_score.rs-143-            "不是本剧本的终局帧：scenarioId={}（期望 {expected_scenario_id}）",
umaai_next/crates/umaai/src/protocol/final_score.rs-144-            parsed.scenario_id
umaai_next/crates/umaai/src/protocol/final_score.rs-145-        );
umaai_next/crates/umaai/src/protocol/final_score.rs-146-    }
umaai_next/crates/umaai/src/protocol/final_score.rs-147-    Ok(parsed)
umaai_next/crates/umaai/src/protocol/final_score.rs-148-}
umaai_next/crates/umaai/src/protocol/final_score.rs-149-
umaai_next/crates/umaai/src/protocol/final_score.rs-150-#[cfg(test)]
umaai_next/crates/umaai/src/protocol/final_score.rs-151-mod tests {
umaai_next/crates/umaai/src/protocol/final_score.rs-152-    use super::*;
umaai_next/crates/umaai/src/protocol/final_score.rs-153-
umaai_next/crates/umaai/src/protocol/final_score.rs-154-    fn frame(five: Array5, limit: Array5) -> FinalScoreFrame {
umaai_next/crates/umaai/src/protocol/final_score.rs-155-        FinalScoreFrame {
umaai_next/crates/umaai/src/protocol/final_score.rs-156-            scenario_id: 1,
umaai_next/crates/umaai/src/protocol/final_score.rs-157-            single_mode_chara_id: Some(7),
umaai_next/crates/umaai/src/protocol/final_score.rs-158-            uma_id: 101901,
umaai_next/crates/umaai/src/protocol/final_score.rs-159-            uma_star: 4,
umaai_next/crates/umaai/src/protocol/final_score.rs-160-            turn: 77,
--
umaai_next/crates/umasim/src/game/uma.rs:244:    pub fn calc_score(&self) -> Result<i32> {
umaai_next/crates/umasim/src/game/uma.rs-245-        Ok(self.score_parts()?.total())
umaai_next/crates/umasim/src/game/uma.rs-246-    }
umaai_next/crates/umasim/src/game/uma.rs-247-
umaai_next/crates/umasim/src/game/uma.rs-248-    /// 增减干劲：**掉心情时优先消耗【心情盾】**（`positive_thinking_count`），盾为 0 才真掉
umaai_next/crates/umasim/src/game/uma.rs-249-    ///
umaai_next/crates/umasim/src/game/uma.rs-250-    /// 心情盾按「防一次掉心情」计：一次扣减（无论扣几级，如大失败的 -3）消耗一层盾，
umaai_next/crates/umasim/src/game/uma.rs-251-    /// 心情不变；盾为 0 时按原规则 `max(1).min(5)` 夹取。心情上涨不消耗盾。
umaai_next/crates/umasim/src/game/uma.rs-252-    pub fn add_motivation(&mut self, delta: i32) -> &mut Self {
umaai_next/crates/umasim/src/game/uma.rs-253-        if delta < 0 && self.flags.positive_thinking_count > 0 {
umaai_next/crates/umasim/src/game/uma.rs-254-            self.flags.positive_thinking_count -= 1;
umaai_next/crates/umasim/src/game/uma.rs-255-            return self;
umaai_next/crates/umasim/src/game/uma.rs-256-        }
umaai_next/crates/umasim/src/game/uma.rs-257-        self.motivation = (self.motivation + delta).clamp(1, 5);
umaai_next/crates/umasim/src/game/uma.rs-258-        self
umaai_next/crates/umasim/src/game/uma.rs-259-    }
umaai_next/crates/umasim/src/game/uma.rs-260-
umaai_next/crates/umasim/src/game/uma.rs-261-    /// 应用一次训练 / 事件效果（五维截上限、PT 累加、体力夹取）
umaai_next/crates/umasim/src/game/uma.rs-262-    pub fn add_value(&mut self, action: &ActionValue) -> &mut Self {
umaai_next/crates/umasim/src/game/uma.rs-263-        for i in 0..5 {
umaai_next/crates/umasim/src/game/uma.rs-264-            self.five_status[i] = (self.five_status[i] + action.status_pt[i]).min(self.five_status_limit[i]);
umaai_next/crates/umasim/src/game/uma.rs-265-        }
umaai_next/crates/umasim/src/game/uma.rs-266-        self.skill_pt += action.status_pt[5];
umaai_next/crates/umasim/src/game/uma.rs-267-        self.add_motivation(action.motivation);
umaai_next/crates/umasim/src/game/uma.rs-268-        self.max_vital += action.max_vital;
umaai_next/crates/umasim/src/game/uma.rs-269-        self.vital = (self.vital + action.vital).min(self.max_vital).max(0);
umaai_next/crates/umasim/src/game/uma.rs-270-        self.total_hints += action.hint_level;
umaai_next/crates/umasim/src/game/uma.rs-271-        self
umaai_next/crates/umasim/src/game/uma.rs-272-    }
umaai_next/crates/umasim/src/game/uma.rs-273-
umaai_next/crates/umasim/src/game/uma.rs-274-    /// 根据事件选项更新 Flag 状态
umaai_next/crates/umasim/src/game/uma.rs-275-    pub fn update_flags(&mut self, choice: &EventChoice) -> &mut Self {
umaai_next/crates/umasim/src/game/uma.rs-276-        if let Some(flags) = &choice.add_flags {
umaai_next/crates/umasim/src/game/uma.rs-277-            self.flags.add(flags);
umaai_next/crates/umasim/src/game/uma.rs-278-        }
umaai_next/crates/umasim/src/game/uma.rs-279-        if let Some(flags) = &choice.remove_flags {
umaai_next/crates/umasim/src/game/uma.rs-280-            self.flags.remove(flags);
umaai_next/crates/umasim/src/game/uma.rs-281-        }
umaai_next/crates/umasim/src/game/uma.rs-282-        self
umaai_next/crates/umasim/src/game/uma.rs-283-    }
umaai_next/crates/umasim/src/game/uma.rs-284-
umaai_next/crates/umasim/src/game/uma.rs-285-    /// 返回自选比赛场数（区间掩码与已赛位段的交集）
umaai_next/crates/umasim/src/game/uma.rs-286-    pub fn count_free_race(&self, free: &FreeRaceData) -> u32 {
umaai_next/crates/umasim/src/game/uma.rs-287-        (self.win_races.bits() & free.mask.bits()).count_ones()
umaai_next/crates/umasim/src/game/uma.rs-288-    }
umaai_next/crates/umasim/src/game/uma.rs-289-
--
umaai_next/crates/umasim/src/game/traits.rs:658:    fn calc_score(&self) -> Result<i32> {
umaai_next/crates/umasim/src/game/traits.rs-659-        Ok(self.score_parts()?.total())
umaai_next/crates/umasim/src/game/traits.rs-660-    }
umaai_next/crates/umasim/src/game/traits.rs-661-}
umaai_next/crates/umasim/src/game/traits.rs-662-
umaai_next/crates/umasim/src/game/traits.rs-663-/// 支援卡效果计算的契约侧实现（与 `Game` 同模块，避免 `support_card` 反向依赖契
```
