//! UAF 剧本核心机制集成测试（训练公式、失败率、Buff、运动会、凉花、78 回合确定性）

use std::sync::Arc;

use anyhow::Result;
use rand::SeedableRng;
use rand::rngs::StdRng;
use umasim::game::base::BasePerson;
use umasim::game::{Game, PersonType};
use umasim::search::FlatSearchGame;
use umasim::trainer::RandomTrainer;

use uaf_core::game::{Action, Color, RyokaKind, RyokaState, Stage, UafGame, UafState, Xiangtan};
use uaf_core::{MAX_TURN, UafData, testing};

fn make_blank_game() -> Result<UafGame> {
    let data = Arc::new(UafData::load(testing::data_dir())?);
    let mut game = UafGame {
        base: Default::default(),
        persons: vec![BasePerson::yayoi(), BasePerson::reporter()],
        stage: Stage::Train,
        uaf: UafState::default(),
        strategy: None,
        data,
    };
    game.base.uma.max_vital = 100;
    game.base.uma.vital = 100;
    game.base.uma.motivation = 3;
    game.base.uma.five_status = [120, 120, 120, 120, 120];
    game.base.uma.five_status_limit = game.data.basic_five_status_limit;
    game.base.distribution = vec![Vec::new(); 5];
    game.set_rule_master(12345);
    Ok(game)
}

#[test]
fn training_preview_reflects_link_red_blue_buff_and_xiahesu() -> Result<()> {
    let mut game = make_blank_game()?;
    // 盘面设为 3 蓝 1 红 1 黄：速/耐/力为蓝，根为红，智为黄
    game.uaf.training_color = [
        Color::Blue,
        Color::Blue,
        Color::Blue,
        Color::Red,
        Color::Yellow,
    ];
    let base_preview = game.preview_training();
    // 3 蓝连击：速训(0)基础 [12,0,1,0,0,6]，连击 +1 耐 +1 力 +2 PT，主属性 ×1.20
    assert_eq!(base_preview.train_value_lower[0], [12, 0, 1, 0, 0, 6]);
    assert_eq!(base_preview.train_value[0][0], 14); // floor(12 * 1.20)
    assert_eq!(base_preview.train_value[0][1], 1);
    assert_eq!(base_preview.train_value[0][2], 2);
    assert_eq!(base_preview.train_value[0][5], 8);
    // 体力消耗：15 + (3 - 1) = 17
    assert_eq!(base_preview.vital_change[0], -17);
    assert_eq!(base_preview.fail_rate[0], 0);

    // 激活红 Buff（3 同色 +45% 主属性）
    game.uaf.buff_num[1] = 2;
    let red_preview = game.preview_training();
    assert_eq!(
        red_preview.train_value[0][0],
        (14.0 * 1.45_f64).floor() as i32
    );

    // 激活蓝 Buff（五维 + floor(level_gain/2)+1，PT +20；空人头 level_gain=3 → +2）
    game.uaf.buff_num[1] = 0;
    game.uaf.buff_num[0] = 2;
    let blue_preview = game.preview_training();
    assert_eq!(blue_preview.train_value[0][0], 14 + 2);
    assert_eq!(blue_preview.train_value[0][5], 8 + 20);

    // 夏合宿（turn=36）：设施强制 Lv5，3 同色连击倍率 +30%（非夏合宿 +20%）
    game.uaf.buff_num = [0; 3];
    game.base.turn = 36;
    let xhs_preview = game.preview_training();
    assert!(xhs_preview.train_value[0][0] > base_preview.train_value[0][0]);
    Ok(())
}

#[test]
fn fail_rate_quadratic_and_trainer_flags() -> Result<()> {
    let mut game = make_blank_game()?;
    game.base.uma.vital = 60;
    assert_eq!(game.preview_training().fail_rate[0], 0);

    // vital = 30 -> dif = 20.4 -> 0.025*416.16 + 1.25*20.4 = 10.404 + 25.5 = 35.904 -> 36%
    game.base.uma.vital = 30;
    let normal = game.preview_training().fail_rate[0];
    assert_eq!(normal, 36);

    game.base.uma.flags.good_trainer = true;
    assert_eq!(game.preview_training().fail_rate[0], 34);

    game.base.uma.flags.good_trainer = false;
    game.base.uma.flags.bad_trainer = true;
    assert_eq!(game.preview_training().fail_rate[0], 38);
    Ok(())
}

#[test]
fn buff_activates_every_50_levels_and_decrements_on_train() -> Result<()> {
    let mut game = make_blank_game()?;
    // 蓝色 5 项合计 105 级 -> 跨越 2 档(50, 100) -> 蓝 Buff +4 回合
    game.uaf.training_level[0] = [21, 21, 21, 21, 21];
    let mut rng = StdRng::seed_from_u64(1);
    game.stage = Stage::End;
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(game.uaf.buff_activated[0], 2);
    assert_eq!(game.uaf.buff_num[0], 4);

    // 执行 1 次训练后，生效中的蓝 Buff 减 1
    game.stage = Stage::Train;
    let mut decision = StdRng::seed_from_u64(2);
    game.apply_root_action(
        &Action::Train {
            train: 0,
            xiangtan: Xiangtan::None,
        },
        &mut decision,
    )?;
    assert_eq!(game.uaf.buff_num[0], 3);
    Ok(())
}

#[test]
fn five_tournaments_and_turn_77_all_win_settlement() -> Result<()> {
    let mut game = make_blank_game()?;
    // 全 15 项 80 级（每届全胜且总等级 1200）
    game.uaf.training_level = [[80; 5]; 3];
    game.uaf.xiangtan_remain = 0;

    let mut decision = StdRng::seed_from_u64(99);
    for (idx, &turn) in game.data.competition_turns.clone().iter().enumerate() {
        game.base.turn = turn;
        game.stage = Stage::End;
        game.set_rule_master(1000 + idx as u64);
        game.run_stage(&RandomTrainer, &mut decision)?;
        assert_eq!(
            game.uaf.xiangtan_remain,
            3,
            "第 {} 届运动会后应重置相谈为 3",
            idx + 1
        );
    }

    // 5 届均 15 胜 -> 终局 turn 77 发放全胜奖励（+55 全属性 +140 PT + 爆熱のキラメキ！Lv3）+ 1200 级（+60 PT）
    let pt_before_77 = game.base.uma.skill_pt;
    let hints_before_77 = game.base.uma.total_hints;
    game.base.turn = MAX_TURN;
    game.stage = Stage::End;
    game.set_rule_master(7777);
    game.run_stage(&RandomTrainer, &mut decision)?;
    // URA3(80) + 记者<40(5) + 全胜(140) + 1200级(60) + 结尾基础(30) = +315 PT
    assert_eq!(game.base.uma.skill_pt - pt_before_77, 315);
    assert_eq!(game.base.uma.total_hints - hints_before_77, 3);
    assert_eq!(game.view().color_win_count, [25, 25, 25]);
    assert!(!game.view().have_lose);
    Ok(())
}

#[test]
fn ryoka_outgoing_raises_all_15_training_levels() -> Result<()> {
    let mut game = make_blank_game()?;
    game.persons.insert(
        0,
        BasePerson {
            person_index: 0,
            person_type: PersonType::ScenarioCard,
            train_type: 5,
            chara_id: 9044,
            friendship: 50,
            is_hint: false,
            card_id: Some(30188),
        },
    );
    game.uaf.ryoka = RyokaState {
        kind: RyokaKind::Ssr,
        person_index: Some(0),
        stage: 2,
        outgoing_used: 0,
        vital_bonus: 1.4,
        status_bonus: 1.4,
        guyou_effective: false,
    };
    game.base.uma.vital = 40;
    let mut decision = StdRng::seed_from_u64(7);

    // 连续执行 5 段凉花出行
    for step in 0..5u8 {
        game.base.turn = 15 + i32::from(step);
        game.stage = Stage::Train;
        game.apply_root_action(&Action::Outgoing, &mut decision)?;
        assert_eq!(game.uaf.ryoka.outgoing_used, step + 1);
    }
    // 初始 1 级，5 段出行后全 15 项均为 6 级
    assert_eq!(game.uaf.training_level, [[6; 5]; 3]);
    Ok(())
}

#[test]
fn full_78_turn_fixed_seed_is_bit_deterministic() -> Result<()> {
    let run_once = |seed: u64| -> Result<UafGame> {
        let mut game = make_blank_game()?;
        game.base.turn = 0;
        game.stage = Stage::Begin;
        game.set_rule_master(seed);
        let mut decision = StdRng::seed_from_u64(seed ^ 0xA5A5);
        loop {
            game.run_stage(&RandomTrainer, &mut decision)?;
            if !game.next() {
                break;
            }
        }
        Ok(game)
    };

    let g1 = run_once(20261223)?;
    let g2 = run_once(20261223)?;
    assert_eq!(g1, g2, "同一种子两局 78 回合推进必须逐位一致");
    assert_eq!(g1.turn(), MAX_TURN);
    assert_eq!(g1.stage, Stage::End);
    assert!(
        g1.uaf.total_level() > 15,
        "整局训练后竞技总等级应高于初值 15"
    );
    Ok(())
}
