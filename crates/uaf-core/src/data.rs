//! UAF 剧本资产（`scenario_uaf.json`）：完整静态数值表、载入与严格校验
//!
//! 根目录由宿主注入，本模块不写死任何路径。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use umasim::game::TrainingBasicTable;

use crate::skill_eval::{CARD_SKILL_POOL_FILE, CardSkillPool};

/// 剧本数据文件名
pub const UAF_DATA_FILE: &str = "scenario_uaf.json";

/// UAF 剧本静态数据
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafData {
    /// 剧本 ID（UAF = 7）
    pub scenario_id: i32,
    /// 初始五维上限（1200 以上翻倍口径）
    pub basic_five_status_limit: [i32; 5],
    /// 失败率基准值（504 → x0 = 50.4）
    pub fail_rate_basic: i32,
    /// Link 角色 ID 表
    pub link_charas: Vec<u32>,
    /// 5 届运动会举办回合（0 基）
    pub competition_turns: [i32; 5],
    /// 5 届运动会单项胜线等级
    pub competition_level_req: [i32; 5],
    /// 单色累计胜场（0..=25）对应的剧本训练加成（%）
    pub win_num_training_bonus: [i32; 26],
    /// 红 Buff 按同色数（0..=5）对应的主属性额外倍率（%）
    pub red_buff_bonus: [i32; 6],
    /// 常规回合按同色数（0..=5）对应的连击训练加成（%）
    pub link_num_bonus: [i32; 6],
    /// 夏合宿按同色数（0..=5）对应的连击训练加成（%）
    pub link_num_bonus_xiahesu: [i32; 6],
    /// 支援卡人数（0..=5）对应的训练等级增量基础加成
    pub card_num_level_bonus: [i32; 6],
    /// 凉花羁绊 < 60 时每回合解锁出行概率
    pub friend_unlock_prob_low: f64,
    /// 凉花羁绊 >= 60 时每回合解锁出行概率
    pub friend_unlock_prob_high: f64,
    /// SSR 凉花（0..=4 破）回复倍率
    pub friend_vital_bonus_ssr: [f64; 5],
    /// R 凉花（0..=4 破）回复倍率
    pub friend_vital_bonus_r: [f64; 5],
    /// SSR 凉花（0..=4 破）事件属性倍率
    pub friend_status_bonus_ssr: [f64; 5],
    /// R 凉花（0..=4 破）事件属性倍率
    pub friend_status_bonus_r: [f64; 5],
    /// 三色 × 五项训练 × 五档设施等级 → `[速 耐 力 根 智 PT 体力变化]`
    pub training_basic_value: [[[[i32; 7]; 5]; 5]; 3],
    /// 仅供 `TrainingValueSource` 契约返回的 2D 视图缓存（取蓝表 `color = 0`）
    #[serde(skip)]
    default_training_table: TrainingBasicTable,
    /// 可选静态技能池资产（`cardSkillPool.json`；缺失时回退为空池并启用配置先验）
    #[serde(skip)]
    skill_pool: CardSkillPool,
}

impl UafData {
    /// 从宿主注入的数据根载入 `scenario_uaf.json`（同目录若存在 `cardSkillPool.json` 则一并载入）
    pub fn load(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        let path = root.join(UAF_DATA_FILE);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("读取剧本数据失败: {}", path.display()))?;
        let mut data =
            Self::parse(&text).with_context(|| format!("剧本数据来源: {}", path.display()))?;
        let pool_path = root.join(CARD_SKILL_POOL_FILE);
        if pool_path.is_file() {
            data.skill_pool = CardSkillPool::load(&pool_path)?;
        }
        Ok(data)
    }

    /// 解析、初始化缓存并校验
    pub fn parse(text: &str) -> Result<Self> {
        let mut data: Self = serde_json::from_str(text).context("解析 UAF 剧本数据失败")?;
        data.validate()?;
        data.default_training_table = data.training_basic_value[0]
            .iter()
            .map(|levels| levels.to_vec())
            .collect();
        data.skill_pool = CardSkillPool::empty();
        Ok(data)
    }

    /// 静态技能池资产只读访问
    #[must_use]
    pub fn skill_pool(&self) -> &CardSkillPool {
        &self.skill_pool
    }

    /// 供引擎 `TrainingValueSource` 契约使用的 2D 训练表（UAF 内部计算请直接读 `training_basic_value[color]`）
    #[must_use]
    pub fn default_training_table(&self) -> &TrainingBasicTable {
        &self.default_training_table
    }

    /// 判断角色或育成马 ID（支持 4 位 charaId 与 6 位 card/umaId）是否为 UAF Link 角色
    #[must_use]
    pub fn is_link_chara(&self, id: u32) -> bool {
        let chara = if id > 100_000 { id / 100 } else { id };
        self.link_charas.contains(&chara)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.scenario_id == 7,
            "UAF scenario_id 应为 7，实际 {}",
            self.scenario_id
        );
        ensure!(self.fail_rate_basic > 0, "fail_rate_basic 必须为正");
        ensure!(
            self.basic_five_status_limit.iter().all(|&v| v >= 1200),
            "basic_five_status_limit 各项不能低于 1200"
        );
        ensure!(
            (0.0..=1.0).contains(&self.friend_unlock_prob_low)
                && (0.0..=1.0).contains(&self.friend_unlock_prob_high),
            "凉花解锁概率必须在 [0, 1]"
        );
        ensure!(
            self.competition_turns.windows(2).all(|w| w[0] < w[1]),
            "competition_turns 必须严格递增"
        );
        ensure!(
            self.competition_level_req.windows(2).all(|w| w[0] < w[1]),
            "competition_level_req 必须严格递增"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing;

    #[test]
    fn load_repo_scenario_uaf_ok() -> Result<()> {
        let data = UafData::load(testing::data_dir())?;
        assert_eq!(data.scenario_id, 7);
        assert_eq!(data.basic_five_status_limit, [2200, 1800, 1800, 1800, 1400]);
        assert_eq!(data.training_basic_value[0][0][0], [12, 0, 1, 0, 0, 6, -15]);
        assert_eq!(data.training_basic_value[2][4][4], [5, 0, 0, 0, 14, 5, -15]);
        assert_eq!(data.default_training_table().len(), 5);
        assert!(data.is_link_chara(1027));
        assert!(data.is_link_chara(102701));
        assert!(!data.is_link_chara(1001));
        Ok(())
    }

    #[test]
    fn reject_unknown_field() {
        let text =
            std::fs::read_to_string(testing::data_dir().join(UAF_DATA_FILE)).expect("读取资产");
        let bad = text.replacen(
            "\"scenario_id\": 7,",
            "\"scenario_id\": 7, \"extra\": 1,",
            1,
        );
        assert!(UafData::parse(&bad).is_err(), "未知键必须报错");
    }
}
