//! UAF 剧本局面（`UafGame`）、资源快照与装配
//!
//! 状态底座复用引擎 `BaseGame`；契约 impl 集中在 [`traits`]，本文件只放 inherent 方法与阶段编排。

pub mod action;
pub mod distribute;
pub mod event;
pub mod restore;
pub mod stage;
pub mod state;
pub mod tournament;
pub mod train;
pub mod traits;
pub mod xiangtan;

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use anyhow::{Result, ensure};
use rand::Rng;
use rand::rngs::StdRng;
use umaai::Config;
use umaai_core::rng::StrategyRng;
use umasim::game::base::{BaseGame, BasePerson, RuleStreams};
use umasim::game::{Game, InheritInfo, Trainer};

pub use action::{Action, MAX_ACTION_TYPE};
pub use stage::Stage;
pub use state::{Color, RyokaKind, RyokaState, UafState, UafView};
pub use train::TrainingPreview;
pub use xiangtan::Xiangtan;

use crate::data::UafData;

/// UAF 剧本局面
#[derive(Debug, Clone, PartialEq)]
pub struct UafGame {
    /// 引擎状态底座（经 `Deref` 取用；底座方法名不得与契约方法同名）
    pub base: BaseGame,
    /// 人头列表
    pub persons: Vec<BasePerson>,
    /// 剧本自持阶段机
    pub stage: Stage,
    /// UAF 剧本状态账本（三色/等级/相谈/buff/运动会/凉花）
    pub uaf: UafState,
    /// 剧本自持策略流（从规则主种子派生）
    pub strategy: Option<StrategyRng>,
    /// 剧本自持资产
    pub data: Arc<UafData>,
}

impl Deref for UafGame {
    type Target = BaseGame;

    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

impl DerefMut for UafGame {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.base
    }
}

impl UafGame {
    /// 建一局 UAF（要求宿主已调用 `umaai_core::Data::init`）
    pub fn newgame(
        uma_id: u32,
        deck_ids: &[u32],
        inherit: InheritInfo,
        race_grades: &[i32],
        data: Arc<UafData>,
    ) -> Result<Self> {
        let skill_pool_prior = data.skill_pool().build_deck_prior(
            uma_id,
            deck_ids,
            &crate::config::SkillEvalConfig::default(),
        );
        let uaf = UafState {
            is_link_uma: data.is_link_chara(uma_id),
            skill_pool_prior,
            ..UafState::default()
        };
        let mut game = Self {
            base: BaseGame::new(
                uma_id,
                deck_ids,
                inherit,
                data.basic_five_status_limit,
                race_grades,
            )?,
            persons: Vec::new(),
            stage: Stage::Begin,
            uaf,
            strategy: None,
            data,
        };
        game.init_persons()?;
        Ok(game)
    }

    /// 追加一个人头
    pub fn add_person(&mut self, mut person: BasePerson) {
        person.person_index = self.persons.len() as i32;
        self.persons.push(person);
    }

    /// 取剧本资源快照（单一取数口）
    #[must_use]
    pub fn view(&self) -> UafView {
        self.uaf.to_view(self.base.turn)
    }

    /// 当前是否处于可治病的异常状态（练习下手或任意生病位）
    #[must_use]
    pub fn is_ill(&self) -> bool {
        self.base.uma.flags.bad_trainer || !self.base.uma.flags.ill.is_empty()
    }

    /// 判断动作在当前局面下是否合法
    #[must_use]
    pub fn is_action_legal(&self, action: Action) -> bool {
        if self.base.uma.is_race_turn(self.base.turn) {
            return false;
        }
        match action {
            Action::Train { train, xiangtan } => {
                if let Some(locked) = self.uaf.locked_training
                    && train != locked
                {
                    return false;
                }
                xiangtan.is_legal_for_train(
                    self.uaf.training_color,
                    self.uaf.xiangtan_remain,
                    usize::from(train),
                )
            }
            Action::Rest => true,
            Action::Outgoing => !UafState::is_xiahesu(self.base.turn),
            Action::Race => {
                if self.base.race_grades.is_empty() {
                    self.base.turn > 12 && self.base.turn < 72
                } else {
                    self.base.can_self_race()
                }
            }
            Action::Clinic => self.is_ill() && !UafState::is_xiahesu(self.base.turn),
        }
    }

    /// 训练结算（委托给 [`train`]）
    pub(crate) fn do_train(
        &mut self,
        train: usize,
        xiangtan: Xiangtan,
        rng: &mut impl Rng,
    ) -> Result<()> {
        self.execute_train(train, xiangtan, rng)
    }

    /// 休息结算（对齐 `Game.cpp:861-879`，含熬夜档 20% 触发夜ふかし気味）
    pub(crate) fn do_rest(&mut self, rng: &mut impl Rng) -> Result<()> {
        if UafState::is_xiahesu(self.base.turn) {
            self.add_vital(40);
            self.base.uma.add_motivation(1);
        } else {
            let r = rng.random_range(0..100);
            let gain = if r < 25 {
                70
            } else if r < 82 {
                50
            } else {
                if rng.random_range(0..5) == 0 {
                    self.base.uma.flags.ill.insert(umaai_core::Ill::NIGHT);
                }
                30
            };
            self.add_vital(gain);
        }
        self.uaf.last_turn_not_train = true;
        Ok(())
    }

    /// 保健室治病结算（+20 体力，80% 概率清除全部异常状态）
    pub(crate) fn do_clinic(&mut self, rng: &mut impl Rng) -> Result<()> {
        ensure!(
            self.is_ill() && !UafState::is_xiahesu(self.base.turn),
            "当前局面不能执行治病（is_ill={}, turn={}）",
            self.is_ill(),
            self.base.turn
        );
        self.add_vital(20);
        if rng.random_range(0..100) < 80 {
            self.base.uma.flags.bad_trainer = false;
            self.base.uma.flags.ill = umaai_core::Ill::NONE;
        }
        self.uaf.last_turn_not_train = true;
        Ok(())
    }

    /// 出行结算（凉花已解锁且未满 5 段时优先走凉花出行，否则普通出行）
    pub(crate) fn do_outgoing(&mut self, rng: &mut impl Rng) -> Result<()> {
        ensure!(!UafState::is_xiahesu(self.base.turn), "夏合宿期间不能出行");
        if self.uaf.can_ryoka_outgoing() {
            self.handle_ryoka_outgoing(rng)?;
        } else if rng.random_range(0..2) == 0 {
            self.base.uma.add_motivation(2);
        } else {
            self.base.uma.add_motivation(1);
            self.add_vital(10);
        }
        self.uaf.last_turn_not_train = true;
        Ok(())
    }

    /// 自选比赛结算（按赛程等级表区分 G1/G2-3/OP 奖励、体力消耗与干劲概率提升）
    pub(crate) fn do_race(&mut self, rng: &mut impl Rng) -> Result<()> {
        let can_race = if self.base.race_grades.is_empty() {
            self.base.turn > 12 && self.base.turn < 72
        } else {
            self.base.can_self_race()
        };
        ensure!(can_race, "当前回合 {} 不能自选比赛", self.base.turn);
        if let Some(grade) = self.base.race_grade() {
            let (rand_stat, basic_pt) = match grade {
                1 => (10, 45),
                2 | 3 => (8, 35),
                _ => (5, 30),
            };
            let mul = 1.0 + 0.01 * f64::from(self.base.uma.race_bonus);
            let stat = (f64::from(rand_stat) * mul).floor() as i32;
            let pt = (f64::from(basic_pt) * mul).floor() as i32;
            let idx = rng.random_range(0..5);
            self.add_uaf_status(idx, stat);
            self.base.uma.skill_pt += pt;
        } else {
            self.run_race_reward(2, 35);
        }
        self.add_vital(-15);
        if rng.random_range(0..10) == 0 {
            self.base.uma.add_motivation(1);
        }
        self.base.uma.set_race(self.base.turn);
        self.uaf.last_turn_not_train = true;
        Ok(())
    }

    /// 派生本局面自持的策略流
    pub(crate) fn reset_strategy_stream(&mut self) {
        self.strategy = StrategyRng::for_turn(self.base.master(), self.base.turn as u64);
    }

    /// 将当前局面的全部合法动作写入固定栈缓冲，返回写入条数（零堆分配）
    #[must_use]
    pub(crate) fn list_actions_into(&self, buf: &mut [Action; MAX_ACTION_TYPE]) -> usize {
        if self.base.uma.is_race_turn(self.base.turn) {
            return 0;
        }
        let mut len = 0usize;
        for xiangtan in Xiangtan::ALL {
            for train in 0..5u8 {
                let act = Action::Train { train, xiangtan };
                if self.is_action_legal(act) {
                    buf[len] = act;
                    len += 1;
                }
            }
        }
        for act in [Action::Rest, Action::Outgoing, Action::Race, Action::Clinic] {
            if self.is_action_legal(act) {
                buf[len] = act;
                len += 1;
            }
        }
        len
    }

    /// 单阶段推进
    pub(crate) fn stage_body<T: Trainer<Self>>(
        &mut self,
        trainer: &T,
        decision: &mut StdRng,
        streams: &mut RuleStreams,
        strategy: &mut StrategyRng,
    ) -> Result<()> {
        match self.stage {
            Stage::Begin => {
                self.distribute_turn(&mut streams.turn_fixed)?;
                self.run_begin_events(trainer, decision, &mut streams.event)?;
            }
            Stage::Train => {
                // 生涯 / URA 比赛回合跳过训练决策，由 Stage::End 固定事件结算
                if !self.base.uma.is_race_turn(self.base.turn) {
                    let mut actions = [Action::Rest; MAX_ACTION_TYPE];
                    let len = self.list_actions_into(&mut actions);
                    let selection = trainer.select_action(self, &actions[..len], decision)?;
                    self.apply_action(&actions[selection], strategy)?;
                }
            }
            Stage::End => {
                self.check_fixed_events(&mut streams.event)?;
                self.check_random_events(&mut streams.event);
            }
        }
        Ok(())
    }
}

/// 从引擎配置与剧本资产装配一局 UAF 局面
pub fn build_game(cfg: &Config, data: Arc<UafData>) -> Result<UafGame> {
    UafGame::newgame(
        cfg.sim.uma,
        &cfg.sim.cards,
        cfg.inherit(),
        cfg.race_grades()?,
        data,
    )
}
