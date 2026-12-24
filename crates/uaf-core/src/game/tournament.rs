//! UAF 三色 50 级 Buff 激活与 5 届运动会结算

use anyhow::{Result, ensure};
use umasim::game::PersonType;

use super::{Color, UafGame};

impl UafGame {
    /// 检查三色等级总和是否跨过 50 的整数倍，每跨过 1 档增加 2 回合对应色 Buff
    pub(crate) fn check_new_buff_after_level_gain(&mut self) {
        for color in Color::ALL {
            let ci = color.as_index();
            let tier = (self.uaf.color_level_total(color) / 50) as u8;
            if tier > self.uaf.buff_activated[ci] {
                let delta = tier - self.uaf.buff_activated[ci];
                self.uaf.buff_num[ci] =
                    self.uaf.buff_num[ci].saturating_add(delta.saturating_mul(2));
                self.uaf.buff_activated[ci] = tier;
            }
        }
    }

    /// 结算第 `comp_idx`（`0..5`）届 UAF 运动会，返回本届胜场数（`0..=15`）
    ///
    /// 对应旧 `UmaAi/Game.cpp:1195-1235`：
    /// - 15 项竞技等级 `>= competition_level_req[comp_idx]` 判胜并写入 `win_history`；
    /// - 相谈次数重置为 3；
    /// - `< 12` 胜 / `>= 12` 胜（综合优胜）/ `== 15` 胜（单届全胜）按规格发放属性、PT、理事长羁绊与体力干劲。
    pub(crate) fn run_competition(&mut self, comp_idx: usize) -> Result<u8> {
        ensure!(comp_idx < 5, "UAF 运动会届数越界: {comp_idx}");
        let req = self.data.competition_level_req[comp_idx] as u8;
        let mut win_count: u8 = 0;

        for c in 0..3 {
            for t in 0..5 {
                let won = self.uaf.training_level[c][t] >= req;
                self.uaf.win_history[comp_idx][c][t] = won;
                if won {
                    win_count += 1;
                }
            }
        }

        // 每届运动会重置相谈为 3 次
        self.uaf.xiangtan_remain = 3;

        let link_bonus = if self.uaf.is_link_uma { 3 } else { 0 };
        let n = comp_idx as i32;

        if win_count < 12 {
            // 未达综合优胜：不触发育成马 Link 属性加成
            let stat = if n == 0 { 3 } else { 5 * n };
            self.add_all_uaf_status(stat);
            self.base.uma.skill_pt += 30 + 10 * n;
        } else {
            // 12 胜及以上综合优胜：理事长羁绊 +5、Link 属性 +3、体力 +15、干劲 +1
            if let Some(yayoi_idx) = self
                .persons
                .iter()
                .position(|p| p.person_type == PersonType::Yayoi)
            {
                self.add_jiban(yayoi_idx, 5);
            }
            let stat = (5 + 5 * n) + link_bonus;
            self.add_all_uaf_status(stat);
            self.base.uma.skill_pt += 40 + 10 * n;
            self.base.uma.add_motivation(1);
            self.add_vital(15);

            // 第 4 届（バーニングソウル Lv1）与第 5 届（全身全霊 Lv1）综合优胜固定剧本 Hint
            if comp_idx == 3 || comp_idx == 4 {
                self.base.uma.total_hints += 1;
            }
        }

        Ok(win_count)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::game::{Stage, UafGame, UafState};
    use crate::{UafData, testing};

    fn make_comp_game(level: u8, is_link_uma: bool) -> UafGame {
        let data = Arc::new(UafData::load(testing::data_dir()).expect("加载 UafData 失败"));
        let mut game = UafGame {
            base: Default::default(),
            persons: Vec::new(),
            stage: Stage::End,
            uaf: UafState {
                training_level: [[level; 5]; 3],
                is_link_uma,
                ..UafState::default()
            },
            strategy: None,
            data,
        };
        game.base.uma.max_vital = 100;
        game.base.uma.vital = 50;
        game.base.uma.motivation = 3;
        game.base.uma.five_status = [100; 5];
        game.base.uma.five_status_limit = game.data.basic_five_status_limit;
        game
    }

    #[test]
    fn twelve_wins_grants_vital_motivation_link_and_hint() {
        let mut game = make_comp_game(40, true);
        // 第 4 届（comp_idx=3，胜线 40）：设 12 胜 3 负
        game.uaf.training_level[2][2] = 10;
        game.uaf.training_level[2][3] = 10;
        game.uaf.training_level[2][4] = 10;
        let wins = game.run_competition(3).expect("结算第 4 届运动会");
        assert_eq!(wins, 12);
        assert_eq!(game.base.uma.vital, 65, "12 胜综合优胜应回复 15 体力");
        assert_eq!(game.base.uma.motivation, 4, "12 胜综合优胜应提升 1 档干劲");
        assert_eq!(
            game.base.uma.five_status[0], 123,
            "12 胜 Link 育成马应获 20+3 属性"
        );
        assert_eq!(
            game.base.uma.total_hints, 1,
            "第 4 届综合优胜应计入 1 级固定剧本 Hint"
        );
    }

    #[test]
    fn under_twelve_wins_does_not_grant_link_bonus_or_vital() {
        let mut game = make_comp_game(10, true);
        // 第 2 届（comp_idx=1，胜线 20）：0 胜
        let wins = game.run_competition(1).expect("结算第 2 届运动会");
        assert_eq!(wins, 0);
        assert_eq!(game.base.uma.vital, 50);
        assert_eq!(game.base.uma.motivation, 3);
        assert_eq!(
            game.base.uma.five_status[0], 105,
            "败场不应发放 Link +3 属性"
        );
    }
}
