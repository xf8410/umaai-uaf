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
            let stat = if n == 0 { 3 } else { 5 * n } + link_bonus;
            self.add_all_uaf_status(stat);
            self.base.uma.skill_pt += 30 + 10 * n;
        } else {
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
        }

        if win_count == 15 {
            self.base.uma.add_motivation(1);
            self.add_vital(15);
        }

        Ok(win_count)
    }
}
