# UAF 5 decks bench 2026-12-23

run 51371403425 sha f25503b3a005d8ad10c8775eef69b4823a8832b9

| job | games | mean | stdev | p50 | p90 | max | apex_ce | all_win | avg_level | cards |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| heuristic-deck1-base-2spd | 500 | 34536.628 | 1802.3619388828286 | 34524.0 | 36944.0 | 39105.0 | 35148.62985039766 | 0.486 | 1216.072 | [302424, 302464, 302564, 302644, 302484, 301884] |
| heuristic-deck2-3spd | 500 | 34475.022 | 1825.0722547301991 | 34518.0 | 36784.0 | 39343.0 | 35097.068242321766 | 0.338 | 1172.142 | [302424, 302464, 302754, 302564, 302484, 301884] |
| heuristic-deck3-sta-link | 500 | 36778.898 | 1952.5553627195738 | 36996.0 | 39090.0 | 41789.0 | 37465.643340148774 | 0.612 | 1266.638 | [302754, 302864, 302584, 302734, 303064, 301884] |
| heuristic-deck4-pwr-guts | 500 | 34108.998 | 1858.3728801074972 | 34304.0 | 36283.0 | 38224.0 | 34718.07671032061 | 0.532 | 1212.256 | [302424, 302434, 302564, 302644, 302884, 301884] |
| heuristic-deck5-balanced-link | 500 | 36470.152 | 2008.4004106040782 | 36498.0 | 38904.0 | 41766.0 | 37233.8607758599 | 0.748 | 1293.572 | [302464, 302584, 302734, 302644, 302484, 301884] |
| search-deck1-base-2spd | 32 | 40221.65625 | 1581.8038418695364 | 40601.0 | 41952.0 | 43077.0 | 40661.598506287926 | 0.96875 | 1260.84375 | [302424, 302464, 302564, 302644, 302484, 301884] |
| search-deck2-3spd | 32 | 40053.4375 | 1322.4620230537264 | 40031.0 | 41726.0 | 42054.0 | 40374.78338846663 | 0.875 | 1218.78125 | [302424, 302464, 302754, 302564, 302484, 301884] |
| search-deck3-sta-link | 32 | 41500.1875 | 1354.8769361446723 | 41713.0 | 42679.0 | 45019.0 | 41872.743087564544 | 1.0 | 1291.78125 | [302754, 302864, 302584, 302734, 303064, 301884] |
| search-deck4-pwr-guts | 32 | 38136.75 | 1405.9029700837546 | 38323.0 | 40222.0 | 40579.0 | 38517.97208330454 | 0.96875 | 1247.9375 | [302424, 302434, 302564, 302644, 302884, 301884] |
| search-deck5-balanced-link | 32 | 40480.96875 | 1539.3417840181542 | 40572.0 | 42316.0 | 43611.0 | 40914.77486149335 | 0.9375 | 1309.40625 | [302464, 302584, 302734, 302644, 302484, 301884] |

## calc_score excerpt
```
umaai_next/crates/umasim/src/game/uma.rs:227:    pub fn score_parts(&self) -> Result<ScoreParts> {
umaai_next/crates/umasim/src/game/uma.rs-228-        let cons = &Data::get()?.consts;
umaai_next/crates/umasim/src/game/uma.rs-229-        let mut five_status = [0i32; 5];
umaai_next/crates/umasim/src/game/uma.rs-230-        for (slot, (status, limit)) in five_status
umaai_next/crates/umasim/src/game/uma.rs-231-            .iter_mut()
umaai_next/crates/umasim/src/game/uma.rs-232-            .zip(self.five_status.iter().zip(self.five_status_limit.iter()))
umaai_next/crates/umasim/src/game/uma.rs-233-        {
umaai_next/crates/umasim/src/game/uma.rs-234-            *slot = cons.status_final_score((*status).min(*limit));
umaai_next/crates/umasim/src/game/uma.rs-235-        }
umaai_next/crates/umasim/src/game/uma.rs-236-        Ok(ScoreParts {
umaai_next/crates/umasim/src/game/uma.rs-237-            skill: self.skill_score,
umaai_next/crates/umasim/src/game/uma.rs-238-            pt: (self.total_pt()? as f32 * cons.pt_score_rate * self.flags.pt_score_rate_factor()) as i32,
umaai_next/crates/umasim/src/game/uma.rs-239-            five_status,
umaai_next/crates/umasim/src/game/uma.rs-240-        })
umaai_next/crates/umasim/src/game/uma.rs-241-    }
umaai_next/crates/umasim/src/game/uma.rs-242-
umaai_next/crates/umasim/src/game/uma.rs-243-    /// 正常计算评分，等于 [`Self::score_parts`] 七个分量之和
umaai_next/crates/umasim/src/game/uma.rs-244-    pub fn calc_score(&self) -> Result<i32> {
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
--
umaai_next/crates/umasim/src/game/traits.rs:653:    fn score_parts(&self) -> Result<crate::game::ScoreParts> {
umaai_next/crates/umasim/src/game/traits.rs-654-        self.uma().score_parts()
umaai_next/crates/umasim/src/game/traits.rs-655-    }
umaai_next/crates/umasim/src/game/traits.rs-656-
umaai_next/crates/umasim/src/game/traits.rs-657-    /// 计算终局官方总分（默认等于 [`Self::score_parts`] 七分量之和）
umaai_next/crates/umasim/src/game/traits.rs-658-    fn calc_score(&self) -> Result<i32> {
umaai_next/crates/umasim/src/game/traits.rs-659-        Ok(self.score_parts()?.total())
umaai_next/crates/umasim/src/game/traits.rs-660-    }
umaai_next/crates/umasim/src/game/traits.rs-661-}
umaai_next/crates/umasim/src/game/traits.rs-662-
umaai_next/crates/umasim/src/game/traits.rs-663-/// 支援卡效果计算的契约侧实现（与 `Game` 同模块，避免 `support_card` 反向依赖契约；见 ADR-0008）。
umaai_next/crates/umasim/src/game/traits.rs-664-impl SupportCard {
umaai_next/crates/umasim/src/game/traits.rs-665-    /// 计算支援卡当前 buff（基础面板 + 已触发的 unique_effect 词条）
umaai_next/crates/umasim/src/game/traits.rs-666-    ///
umaai_next/crates/umasim/src/game/traits.rs-667-    /// 每次从面板与当前羁绊/训练位重新计算，不读写 `effect` 缓存：
umaai_next/crates/umasim/src/game/traits.rs-668-    /// 训练预览、结算与灵感判定各自按调用时的羁绊取值。
umaai_next/crates/umasim/src/game/traits.rs-669-    pub fn calc_training_effect<G: Game>(&self, game: &G, train: i32) -> CardTrainingEffect {
umaai_next/crates/umasim/src/game/traits.rs-670-        let mut ret = self.calc_threshold_effect(game.deck());
umaai_next/crates/umasim/src/game/traits.rs-671-        if self.data.unique_effect_type == 13 && game.shining_count(train as usize) > 0 {
umaai_next/crates/umasim/src/game/traits.rs-672-            let param = &self.data.unique_effect_param;
umaai_next/crates/umasim/src/game/traits.rs-673-            ret.add_effect_line(param[1], param[2]);
umaai_next/crates/umasim/src/game/traits.rs-674-        }
umaai_next/crates/umasim/src/game/traits.rs-675-        ret
umaai_next/crates/umasim/src/game/traits.rs-676-    }
umaai_next/crates/umasim/src/game/traits.rs-677-}
umaai_next/crates/umasim/src/game/traits.rs-678-
umaai_next/crates/umasim/src/game/traits.rs-679-/// 决策侧契约：训练员在动作与事件选项间选择
umaai_next/crates/umasim/src/game/traits.rs-680-pub trait Trainer<G: Game> {
umaai_next/crates/umasim/src/game/traits.rs-681-    /// 选择动作
umaai_next/crates/umasim/src/game/traits.rs-682-    fn select_action(&self, game: &G, actions: &[<G as Game>::Action], rng: &mut StdRng) -> Result<usize>;
umaai_next/crates/umasim/src/game/traits.rs-683-    /// 选择事件选项（旧接口，保留向后兼容）
umaai_next/crates/umasim/src/game/traits.rs-684-    fn select_choice(&self, game: &G, choices: &[Vec<EventChoice>], rng: &mut StdRng) -> Result<usize>;
umaai_next/crates/umasim/src/game/traits.rs-685-    /// 选择事件选项（携带完整 EventData 的新接口；默认回退 select_choice）
umaai_next/crates/umasim/src/game/traits.rs-686-    fn select_event_choice(
umaai_next/crates/umasim/src/game/traits.rs-687-        &self,
umaai_next/crates/umasim/src/game/traits.rs-688-        game: &G,
umaai_next/crates/umasim/src/game/tr
```
