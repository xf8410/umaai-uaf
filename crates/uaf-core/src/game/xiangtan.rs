//! UAF 相谈枚举、合法性过滤与颜色变换（逐行对齐旧仓 `Action.cpp` / `Game.cpp`）

use std::fmt::Display;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use super::state::Color;

/// 10 种相谈方式（0 = 不谈，1..=6 = 单色互转，7..=9 = 全色转）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Xiangtan {
    /// 不相谈（耗 0）
    #[default]
    None = 0,
    /// 蓝 → 红（耗 1）
    BlueToRed = 1,
    /// 蓝 → 黄（耗 1）
    BlueToYellow = 2,
    /// 红 → 蓝（耗 1）
    RedToBlue = 3,
    /// 红 → 黄（耗 1）
    RedToYellow = 4,
    /// 黄 → 蓝（耗 1）
    YellowToBlue = 5,
    /// 黄 → 红（耗 1）
    YellowToRed = 6,
    /// 全转蓝（耗 2）
    AllBlue = 7,
    /// 全转红（耗 2）
    AllRed = 8,
    /// 全转黄（耗 2）
    AllYellow = 9,
}

impl Xiangtan {
    /// 全部 10 种相谈的固定枚举顺序（与动作编码一致）
    pub const ALL: [Self; 10] = [
        Self::None,
        Self::BlueToRed,
        Self::BlueToYellow,
        Self::RedToBlue,
        Self::RedToYellow,
        Self::YellowToBlue,
        Self::YellowToRed,
        Self::AllBlue,
        Self::AllRed,
        Self::AllYellow,
    ];

    /// 从 `0..=9` 构造相谈类型
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::BlueToRed),
            2 => Ok(Self::BlueToYellow),
            3 => Ok(Self::RedToBlue),
            4 => Ok(Self::RedToYellow),
            5 => Ok(Self::YellowToBlue),
            6 => Ok(Self::YellowToRed),
            7 => Ok(Self::AllBlue),
            8 => Ok(Self::AllRed),
            9 => Ok(Self::AllYellow),
            _ => bail!("相谈编码越界: {v}（应为 0..=9）"),
        }
    }

    /// 转为 `0..=9` 编码
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// 相谈次数消耗（0 / 1 / 2）
    #[must_use]
    pub const fn cost(self) -> u8 {
        match self {
            Self::None => 0,
            Self::BlueToRed
            | Self::BlueToYellow
            | Self::RedToBlue
            | Self::RedToYellow
            | Self::YellowToBlue
            | Self::YellowToRed => 1,
            Self::AllBlue | Self::AllRed | Self::AllYellow => 2,
        }
    }

    /// 源颜色（仅单色互转有值）
    #[must_use]
    pub const fn from_color(self) -> Option<Color> {
        match self {
            Self::BlueToRed | Self::BlueToYellow => Some(Color::Blue),
            Self::RedToBlue | Self::RedToYellow => Some(Color::Red),
            Self::YellowToBlue | Self::YellowToRed => Some(Color::Yellow),
            Self::None | Self::AllBlue | Self::AllRed | Self::AllYellow => None,
        }
    }

    /// 目标颜色（不相谈为 `None`）
    #[must_use]
    pub const fn to_color(self) -> Option<Color> {
        match self {
            Self::None => None,
            Self::RedToBlue | Self::YellowToBlue | Self::AllBlue => Some(Color::Blue),
            Self::BlueToRed | Self::YellowToRed | Self::AllRed => Some(Color::Red),
            Self::BlueToYellow | Self::RedToYellow | Self::AllYellow => Some(Color::Yellow),
        }
    }

    /// 判断相谈本身在当前盘面与剩余次数下是否合法（对齐 `Game::isXiangtanLegal`）
    #[must_use]
    pub fn is_legal(self, colors: [Color; 5], remain: u8) -> bool {
        if self == Self::None {
            return true;
        }
        if self.cost() > remain {
            return false;
        }
        let mut has = [false; 3];
        for c in colors {
            has[c.as_index()] = true;
        }
        match self {
            Self::None => true,
            Self::BlueToRed | Self::BlueToYellow => has[Color::Blue.as_index()],
            Self::RedToBlue | Self::RedToYellow => has[Color::Red.as_index()],
            Self::YellowToBlue | Self::YellowToRed => has[Color::Yellow.as_index()],
            Self::AllBlue => has[Color::Red.as_index()] && has[Color::Yellow.as_index()],
            Self::AllRed => has[Color::Blue.as_index()] && has[Color::Yellow.as_index()],
            Self::AllYellow => has[Color::Blue.as_index()] && has[Color::Red.as_index()],
        }
    }

    /// 判断相谈搭配指定训练 `train (0..5)` 是否合法（对齐 `Game::isLegal`）
    #[must_use]
    pub fn is_legal_for_train(self, colors: [Color; 5], remain: u8, train: usize) -> bool {
        if train >= 5 || !self.is_legal(colors, remain) {
            return false;
        }
        if let (Some(from), Some(to)) = (self.from_color(), self.to_color()) {
            let cur = colors[train];
            if cur != from && cur != to {
                return false;
            }
        }
        true
    }

    /// 计算相谈后的新 5 训练位颜色分布
    #[must_use]
    pub fn apply_to_colors(self, mut colors: [Color; 5]) -> [Color; 5] {
        let Some(target) = self.to_color() else {
            return colors;
        };
        let source = self.from_color();
        for c in &mut colors {
            if source.is_none() || source == Some(*c) {
                *c = target;
            }
        }
        colors
    }
}

impl Display for Xiangtan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "无"),
            Self::BlueToRed => write!(f, "蓝->红"),
            Self::BlueToYellow => write!(f, "蓝->黄"),
            Self::RedToBlue => write!(f, "红->蓝"),
            Self::RedToYellow => write!(f, "红->黄"),
            Self::YellowToBlue => write!(f, "黄->蓝"),
            Self::YellowToRed => write!(f, "黄->红"),
            Self::AllBlue => write!(f, "全蓝"),
            Self::AllRed => write!(f, "全红"),
            Self::AllYellow => write!(f, "全黄"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_color_never_duplicates_single_color_when_legal() {
        let two_colors = [
            Color::Blue,
            Color::Blue,
            Color::Red,
            Color::Red,
            Color::Blue,
        ];
        assert!(!Xiangtan::AllBlue.is_legal(two_colors, 3));
        assert!(!Xiangtan::AllRed.is_legal(two_colors, 3));
        assert!(Xiangtan::AllYellow.is_legal(two_colors, 3));

        let three_colors = [
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Blue,
            Color::Red,
        ];
        for xt in [Xiangtan::AllBlue, Xiangtan::AllRed, Xiangtan::AllYellow] {
            assert!(xt.is_legal(three_colors, 2));
            assert!(!xt.is_legal(three_colors, 1));
            let after_all = xt.apply_to_colors(three_colors);
            for single in &Xiangtan::ALL[1..=6] {
                assert_ne!(after_all, single.apply_to_colors(three_colors));
            }
        }
    }

    #[test]
    fn single_xiangtan_rejects_unrelated_third_color_train() {
        let colors = [
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Blue,
            Color::Red,
        ];
        assert!(Xiangtan::BlueToRed.is_legal_for_train(colors, 3, 0));
        assert!(Xiangtan::BlueToRed.is_legal_for_train(colors, 3, 1));
        assert!(!Xiangtan::BlueToRed.is_legal_for_train(colors, 3, 2));
    }
}
