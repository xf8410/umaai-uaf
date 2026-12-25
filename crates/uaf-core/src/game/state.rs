//! UAF 剧本状态账本（三色训练、等级、相谈、Buff、运动会胜负、凉花与只读 `UafView`）

use std::fmt::Display;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

use super::xiangtan::Xiangtan;
use crate::skill_eval::{DeckPoolPrior, OnlineSkillSnapshot};

/// UAF 三色训练类别
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Color {
    /// 蓝（Sphere）
    #[default]
    Blue = 0,
    /// 红（Heat）
    Red = 1,
    /// 黄（Active）
    Yellow = 2,
}

impl Color {
    /// 三色固定顺序
    pub const ALL: [Self; 3] = [Self::Blue, Self::Red, Self::Yellow];

    /// 从 0..=2 构造颜色
    pub fn from_index(idx: usize) -> Result<Self> {
        match idx {
            0 => Ok(Self::Blue),
            1 => Ok(Self::Red),
            2 => Ok(Self::Yellow),
            _ => bail!("UAF 颜色下标越界: {idx}（应为 0..=2）"),
        }
    }

    /// 转为数组下标（0..=2）
    #[must_use]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

impl Display for Color {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Blue => write!(f, "蓝"),
            Self::Red => write!(f, "红"),
            Self::Yellow => write!(f, "黄"),
        }
    }
}

/// 凉花友人卡类型
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RyokaKind {
    /// 未携带凉花支援卡（启用非卡凉花人头）
    #[default]
    None,
    /// SSR 凉花
    Ssr,
    /// R 凉花
    R,
}

/// 凉花友人卡状态
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RyokaState {
    /// 卡类型
    pub kind: RyokaKind,
    /// 在 `persons` 中的下标（未携带时为 `None`）
    pub person_index: Option<usize>,
    /// 出行阶段：`0 = 未点击`、`1 = 已点击待解锁`、`2 = 已解锁出行`
    pub stage: u8,
    /// 已使用出行次数（0..=5）
    pub outgoing_used: u8,
    /// 回复加成倍率
    pub vital_bonus: f64,
    /// 事件属性加成倍率
    pub status_bonus: f64,
    /// SSR 固有（羁绊 ≥ 60 不在率减半）是否已生效
    pub guyou_effective: bool,
}

impl Default for RyokaState {
    fn default() -> Self {
        Self {
            kind: RyokaKind::None,
            person_index: None,
            stage: 0,
            outgoing_used: 0,
            vital_bonus: 1.0,
            status_bonus: 1.0,
            guyou_effective: false,
        }
    }
}

/// UAF 剧本资源快照（纯数据只读 View，不进契约 trait）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct UafView {
    /// 当前 5 个训练位的颜色
    pub training_color: [Color; 5],
    /// 三色 × 5 训练当前竞技等级（1..=100）
    pub training_level: [[u8; 5]; 3],
    /// 三色各自总等级
    pub color_level_total: [u16; 3],
    /// 剩余相谈次数
    pub xiangtan_remain: u8,
    /// 三色 Buff 剩余回合数
    pub buff_num: [u8; 3],
    /// 三色已累计胜场数
    pub color_win_count: [u8; 3],
    /// 截至当前是否已有败场
    pub have_lose: bool,
    /// 上回合是否未训练
    pub last_turn_not_train: bool,
    /// 凉花出行阶段（0/1/2）
    pub ryoka_stage: u8,
    /// 凉花已用出行次数
    pub ryoka_outgoing_used: u8,
}

/// UAF 剧本专属状态账本
#[derive(Debug, Clone, PartialEq)]
pub struct UafState {
    /// 当前 5 个训练位颜色
    pub training_color: [Color; 5],
    /// 三色 × 5 训练竞技等级（初值 1，上限 100）
    pub training_level: [[u8; 5]; 3],
    /// 5 届运动会 × 三色 × 5 训练胜负记录
    pub win_history: [[[bool; 5]; 3]; 5],
    /// 上回合是否未训练（休息/出行/比赛）
    pub last_turn_not_train: bool,
    /// 当前剩余相谈次数（开局 3，出道战与每届运动会重置为 3）
    pub xiangtan_remain: u8,
    /// 三色已触发的 50 级 Buff 档数
    pub buff_activated: [u8; 3],
    /// 三色当前剩余 Buff 回合数
    pub buff_num: [u8; 3],
    /// 凉花友人卡状态
    pub ryoka: RyokaState,
    /// 当前育成马娘是否为 Link 角色
    pub is_link_uma: bool,
    /// 当回合训练限制（`Some(0..5)` 时仅允许执行该训练且不触发同色 Link 训练；回合推进自动清零）
    pub locked_training: Option<u8>,
    /// 离线动态卡组技能池先验（建局/还原时算一次，rollout 零分配拷贝）
    pub skill_pool_prior: Option<DeckPoolPrior>,
    /// 在线帧实测技能池快照（还原时由 `skillHints` 算一次，rollout 零分配拷贝）
    pub online_skill_snapshot: Option<OnlineSkillSnapshot>,
    /// 灵感效率折算的小数进位余量（`hint_efficiency = 0.92`，不消耗随机流）
    pub hint_carry: f32,
}

impl Default for UafState {
    fn default() -> Self {
        Self {
            training_color: [
                Color::Blue,
                Color::Red,
                Color::Yellow,
                Color::Blue,
                Color::Red,
            ],
            training_level: [[1; 5]; 3],
            win_history: [[[false; 5]; 3]; 5],
            last_turn_not_train: false,
            xiangtan_remain: 3,
            buff_activated: [0; 3],
            buff_num: [0; 3],
            ryoka: RyokaState::default(),
            is_link_uma: false,
            locked_training: None,
            skill_pool_prior: None,
            online_skill_snapshot: None,
            hint_carry: 0.0,
        }
    }
}

impl UafState {
    /// 判断指定回合是否为夏合宿（`36..=39` 或 `60..=63`）
    #[must_use]
    pub const fn is_xiahesu(turn: i32) -> bool {
        (turn >= 36 && turn <= 39) || (turn >= 60 && turn <= 63)
    }

    /// 截至指定回合已完成的 UAF 运动会届数（0..=5）
    #[must_use]
    pub const fn competition_finished_num(turn: i32) -> usize {
        if turn < 24 {
            0
        } else if turn < 36 {
            1
        } else if turn < 48 {
            2
        } else if turn < 60 {
            3
        } else if turn < 72 {
            4
        } else {
            5
        }
    }

    /// 竞技等级（1..=100）映射为设施档位下标（0..=4，对应 Lv1..=Lv5）
    #[must_use]
    pub const fn convert_training_level(level: u8) -> usize {
        if level < 20 {
            0
        } else if level < 30 {
            1
        } else if level < 40 {
            2
        } else if level < 50 {
            3
        } else {
            4
        }
    }

    /// 取指定训练位当前的设施档位下标（0..=4；夏合宿固定为 4）
    #[must_use]
    pub fn training_facility_level(&self, turn: i32, train: usize) -> usize {
        if Self::is_xiahesu(turn) {
            return 4;
        }
        let color = self.training_color[train].as_index();
        Self::convert_training_level(self.training_level[color][train])
    }

    /// 单色 5 项竞技等级总和
    #[must_use]
    pub fn color_level_total(&self, color: Color) -> u16 {
        self.training_level[color.as_index()]
            .iter()
            .map(|&v| u16::from(v))
            .sum()
    }

    /// 全部 15 项竞技等级总和
    #[must_use]
    pub fn total_level(&self) -> u16 {
        Color::ALL.iter().map(|&c| self.color_level_total(c)).sum()
    }

    /// 统计已完成届数内指定颜色的胜场数与是否失利
    #[must_use]
    pub fn color_win_stats(&self, color: Color, finished: usize) -> (u8, bool) {
        let mut wins: u8 = 0;
        let mut has_lose = false;
        let c = color.as_index();
        for comp in self.win_history.iter().take(finished.min(5)) {
            for &won in &comp[c] {
                if won {
                    wins += 1;
                } else {
                    has_lose = true;
                }
            }
        }
        (wins, has_lose)
    }

    /// 统计当回合 5 个训练位中三色各自的数量
    #[must_use]
    pub fn color_counts(&self) -> [u8; 3] {
        let mut counts = [0u8; 3];
        for c in self.training_color {
            counts[c.as_index()] += 1;
        }
        counts
    }

    /// 执行一次相谈并扣除对应相谈次数（要求已合法）
    pub fn apply_xiangtan(&mut self, xiangtan: Xiangtan) -> Result<()> {
        if xiangtan == Xiangtan::None {
            return Ok(());
        }
        let cost = xiangtan.cost();
        ensure!(
            xiangtan.is_legal(self.training_color, self.xiangtan_remain),
            "非法相谈: {xiangtan}（剩余相谈 {}，当前颜色 {:?}）",
            self.xiangtan_remain,
            self.training_color
        );
        self.training_color = xiangtan.apply_to_colors(self.training_color);
        self.xiangtan_remain -= cost;
        Ok(())
    }

    /// 当前是否可执行凉花友人出行（已携带、已解锁且未满 5 段）
    #[must_use]
    pub const fn can_ryoka_outgoing(&self) -> bool {
        !matches!(self.ryoka.kind, RyokaKind::None)
            && self.ryoka.stage >= 2
            && self.ryoka.outgoing_used < 5
    }

    /// 生成只读快照 [`UafView`]
    #[must_use]
    pub fn to_view(&self, turn: i32) -> UafView {
        let finished = Self::competition_finished_num(turn);
        let mut color_win_count = [0u8; 3];
        let mut have_lose = false;
        for c in Color::ALL {
            let (wins, lose) = self.color_win_stats(c, finished);
            color_win_count[c.as_index()] = wins;
            have_lose |= lose;
        }
        UafView {
            training_color: self.training_color,
            training_level: self.training_level,
            color_level_total: [
                self.color_level_total(Color::Blue),
                self.color_level_total(Color::Red),
                self.color_level_total(Color::Yellow),
            ],
            xiangtan_remain: self.xiangtan_remain,
            buff_num: self.buff_num,
            color_win_count,
            have_lose,
            last_turn_not_train: self.last_turn_not_train,
            ryoka_stage: self.ryoka.stage,
            ryoka_outgoing_used: self.ryoka.outgoing_used,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facility_level_and_xiahesu_boundaries() {
        let mut st = UafState::default();
        st.training_color[0] = Color::Blue;
        st.training_level[0][0] = 19;
        assert_eq!(st.training_facility_level(10, 0), 0);
        st.training_level[0][0] = 20;
        assert_eq!(st.training_facility_level(10, 0), 1);
        st.training_level[0][0] = 50;
        assert_eq!(st.training_facility_level(10, 0), 4);
        st.training_level[0][0] = 1;
        assert_eq!(st.training_facility_level(36, 0), 4);
        assert_eq!(st.training_facility_level(63, 0), 4);
    }

    #[test]
    fn apply_xiangtan_updates_colors_and_remain() -> Result<()> {
        let mut st = UafState {
            training_color: [
                Color::Blue,
                Color::Red,
                Color::Yellow,
                Color::Blue,
                Color::Red,
            ],
            xiangtan_remain: 3,
            ..UafState::default()
        };
        st.apply_xiangtan(Xiangtan::BlueToRed)?;
        assert_eq!(st.xiangtan_remain, 2);
        assert_eq!(
            st.training_color,
            [
                Color::Red,
                Color::Red,
                Color::Yellow,
                Color::Red,
                Color::Red
            ]
        );
        Ok(())
    }
}
