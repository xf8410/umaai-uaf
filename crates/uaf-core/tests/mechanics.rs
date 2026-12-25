//! UAF 剧本核心机制集成测试（训练公式、失败率、Buff、运动会、凉花、78 回合确定性）

use std::sync::Arc;

use anyhow::Result;
use rand::SeedableRng;
use rand::rngs::StdRng;
use umaai::BaseParams;
use umaai::protocol::parse_base_status;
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
    // 3 蓝连击：速训(0)基础 [12,0,1,0,0,6]，连击 +1 耐 +1 力 +3 PT（リンク数×1），主属性 ×1.20
    assert_eq!(base_preview.train_value_lower[0], [12, 0, 1, 0, 0, 6]);
    assert_eq!(base_preview.train_value[0][0], 14); // floor(12 * 1.20)
    assert_eq!(base_preview.train_value[0][1], 1);
    assert_eq!(base_preview.train_value[0][2], 2);
    assert_eq!(base_preview.train_value[0][5], 9);
    // 体力消耗：15 + (3 - 1) = 17
    assert_eq!(base_preview.vital_change[0], -17);
    assert_eq!(base_preview.fail_rate[0], 0);

    // 激活红 Buff（3 同色 +45% 主属性）
    game.uaf.buff_num[1] = 2;
    let red_preview = game.preview_training();
    assert_eq!(
        red_preview.train_value[0][0],
        (12.0 * 1.20 * 1.45_f64).floor() as i32
    );

    // 激活蓝 Buff（五维 + floor(level_gain/2)+1，PT +20；空人头 level_gain=3 → +2）
    game.uaf.buff_num[1] = 0;
    game.uaf.buff_num[0] = 2;
    let blue_preview = game.preview_training();
    assert_eq!(blue_preview.train_value[0][0], 14 + 2);
    assert_eq!(blue_preview.train_value[0][5], 9 + 20);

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

    // 5 届均 15 胜 -> 终局 turn 77 发放全胜奖励（+55 全属性 +140 PT + 爆熱のキラメキ！Lv3，无重复 1200 级 PT 折算）
    let pt_before_77 = game.base.uma.skill_pt;
    let hints_before_77 = game.base.uma.total_hints;
    game.base.turn = MAX_TURN;
    game.stage = Stage::End;
    game.set_rule_master(7777);
    game.run_stage(&RandomTrainer, &mut decision)?;
    // URA3(80) + 记者<40(5) + 全胜(140) + 结尾基础(30) = +255 PT
    assert_eq!(game.base.uma.skill_pt - pt_before_77, 255);
    assert_eq!(game.base.uma.total_hints - hints_before_77, 3);
    assert_eq!(game.view().color_win_count, [25, 25, 25]);
    assert!(!game.view().have_lose);
    Ok(())
}

#[test]
fn turn_23_and_47_do_not_double_grant_new_year_rewards() -> Result<()> {
    let mut game = make_blank_game()?;
    // 设全 15 项 1 级（0 胜，运动会不回体），体力 50（若误触发新年回体就会变 70/80）
    game.uaf.training_level = [[1; 5]; 3];
    game.base.uma.vital = 50;
    game.base.turn = 23;
    game.stage = Stage::End;
    game.set_rule_master(23);
    let mut rng = StdRng::seed_from_u64(23);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(
        game.base.uma.vital, 50,
        "turn=23 End 不应硬编码发放经典年新年回体"
    );

    game.base.turn = 47;
    game.stage = Stage::End;
    game.set_rule_master(47);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(
        game.base.uma.vital, 50,
        "turn=47 End 不应硬编码发放古马年新年回体"
    );
    Ok(())
}

#[test]
fn restore_preserves_base_status_fields_and_infers_buff_activated() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    let race_grades = cfg.race_grades()?.to_vec();
    let params = umaai::protocol::BaseParams {
        extra_count: cfg.inherit().extra_count,
        race_grades: &race_grades,
        friend_chara_id: uaf_core::game::distribute::RYOKA_CHARA_ID,
        friend_first_event: 0,
    };
    let data = Arc::new(UafData::load(testing::data_dir())?);
    // 仅在 baseGame 提供理事长/记者羁绊、personDistribution(102/103/111)、persons.isHint，并省略 uaf_buffActivated
    let frame = r#"{
        "baseGame": {
            "scenarioId": 7,
            "umaId": 101901,
            "umaStar": 3,
            "turn": 30,
            "vital": 80,
            "maxVital": 100,
            "motivation": 3,
            "fiveStatus": [300, 200, 150, 100, 100],
            "fiveStatusLimit": [2200, 1800, 1800, 1800, 1400],
            "skillPt": 100,
            "skillScore": 0,
            "totalHints": 21,
            "trainLevelCount": [0, 0, 0, 0, 0],
            "failureRateBias": 0,
            "isIll": false,
            "isQieZhe": false,
            "isAiJiao": false,
            "zhongMaBlueCount": [1, 0, 0, 0, 0],
            "isRacing": false,
            "cardId": [302424],
            "persons": [{"friendship": 85, "isHint": true}],
            "personDistribution": [[0, 102], [103], [111], [], []],
            "lockedTrainingId": -1,
            "friendship_noncard_yayoi": 65,
            "friendship_noncard_reporter": 45,
            "friend_stage": 0,
            "friend_outgoingUsed": 0,
            "playing_state": 1
        },
        "uaf_trainingColor": [1, 1, 2, 2, 3],
        "uaf_trainingLevel": [20, 20, 20, 20, 20, 15, 15, 15, 15, 15, 10, 10, 10, 10, 10]
    }"#;
    let status = umaai::protocol::parse_base_status(frame)?;
    let (mut game, _) = UafGame::from_frame_json(frame, &status, &params, data)?;
    assert!(game.persons[0].is_hint, "应保留 baseGame.persons[].isHint");
    let yayoi = game
        .persons
        .iter()
        .find(|p| p.person_type == PersonType::Yayoi)
        .expect("理事长人头");
    let reporter = game
        .persons
        .iter()
        .find(|p| p.person_type == PersonType::Reporter)
        .expect("记者人头");
    assert_eq!(yayoi.friendship, 65, "应保留理事长羁绊");
    assert_eq!(reporter.friendship, 45, "应保留记者羁绊");
    assert_eq!(
        game.base.distribution[0].len(),
        2,
        "应保留并映射 baseGame.personDistribution"
    );
    assert_eq!(game.base.distribution[1].len(), 1);
    assert_eq!(game.base.distribution[2].len(), 1);
    // 蓝=100(2档), 红=75(1档), 黄=50(1档) -> 缺省 uaf_buffActivated 时应推导为 [2, 1, 1]，End 不重发 Buff
    assert_eq!(game.uaf.buff_activated, [2, 1, 1]);
    game.stage = Stage::End;
    game.set_rule_master(30);
    let mut rng = StdRng::seed_from_u64(30);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(
        game.uaf.buff_num,
        [0, 0, 0],
        "不应重复补发历史 50 级档位 Buff"
    );
    Ok(())
}

#[test]
fn locked_training_restricts_actions_and_disables_link_training() -> Result<()> {
    let mut game = make_blank_game()?;
    game.uaf.training_color = [Color::Blue; 5];
    game.uaf.xiangtan_remain = 0;
    game.uaf.locked_training = Some(0);

    // 仅允许锁定训练 0（及非训练动作），不允许其他训练 1..=4
    assert!(game.is_action_legal(Action::Train {
        train: 0,
        xiangtan: Xiangtan::None
    }));
    assert!(!game.is_action_legal(Action::Train {
        train: 1,
        xiangtan: Xiangtan::None
    }));

    // 即使 5 槽全蓝，训练限制下不触发 Link：主属性不吃 +30% 倍率、无副属性连击、体耗为单训 -15
    let preview = game.preview_training();
    assert_eq!(preview.train_value[0], [12, 0, 1, 0, 0, 6]);
    assert_eq!(preview.vital_change[0], -15);

    // 执行训练 0 仅提升训练 0 的竞技等级，同色其他槽不变
    let mut rng = StdRng::seed_from_u64(5);
    game.apply_root_action(
        &Action::Train {
            train: 0,
            xiangtan: Xiangtan::None,
        },
        &mut rng,
    )?;
    assert_eq!(game.uaf.training_level[0], [4, 1, 1, 1, 1]);

    // 推进到下一回合自动清除训练限制
    game.stage = Stage::End;
    assert!(game.next());
    assert_eq!(game.uaf.locked_training, None);
    Ok(())
}

#[test]
fn race_turn_costs_vital_and_respects_race_grades() -> Result<()> {
    let mut game = make_blank_game()?;
    // URA1 (turn 73) 恒为比赛回合：list_actions 为空，End 扣 15 体力
    game.base.turn = 73;
    game.base.uma.vital = 80;
    assert!(game.list_actions()?.is_empty());
    game.stage = Stage::End;
    game.set_rule_master(73);
    let mut rng = StdRng::seed_from_u64(73);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(game.base.uma.vital, 65, "URA 比赛回合应扣除 15 体力");

    // 注入赛程等级表：turn 14 等级 0（无比赛）禁自选赛，turn 15 等级 1（G1）允许自选赛
    let mut grades = vec![0; 72];
    grades[15] = 1;
    game.base.race_grades = Arc::new(grades);
    game.base.turn = 14;
    game.stage = Stage::Train;
    assert!(!game.is_action_legal(Action::Race));
    game.base.turn = 15;
    assert!(game.is_action_legal(Action::Race));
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

#[test]
fn turn_65_kesshi_hint_requires_four_comp_wins_and_no_virtual_pt() -> Result<()> {
    // 未达前 4 届综合优胜：仅干劲 +1，不发 Hint 且不发旧版虚拟 +5 PT
    let mut game_miss = make_blank_game()?;
    game_miss.base.turn = 65;
    game_miss.base.uma.motivation = 3;
    game_miss.base.uma.skill_pt = 100;
    game_miss.base.uma.total_hints = 0;
    game_miss.stage = Stage::End;
    game_miss.set_rule_master(65);
    let mut rng = StdRng::seed_from_u64(65);
    game_miss.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(game_miss.base.uma.motivation, 4);
    assert_eq!(
        game_miss.base.uma.skill_pt, 100,
        "turn=65 不应发旧版虚拟 +5 PT"
    );
    assert_eq!(
        game_miss.base.uma.total_hints, 0,
        "前 4 届未全综合优胜不应发放決死の覚悟 Hint"
    );

    // 前 4 届均 >= 12 胜：发放 1 级決死の覚悟 Hint
    let mut game_hit = make_blank_game()?;
    for comp in &mut game_hit.uaf.win_history[..4] {
        *comp = [[true; 5]; 3];
    }
    game_hit.base.turn = 65;
    game_hit.base.uma.motivation = 3;
    game_hit.base.uma.skill_pt = 100;
    game_hit.base.uma.total_hints = 0;
    game_hit.stage = Stage::End;
    game_hit.set_rule_master(65);
    let mut rng2 = StdRng::seed_from_u64(65);
    game_hit.run_stage(&RandomTrainer, &mut rng2)?;
    assert_eq!(game_hit.base.uma.motivation, 4);
    assert_eq!(game_hit.base.uma.skill_pt, 100);
    assert_eq!(game_hit.base.uma.total_hints, 1);
    Ok(())
}

#[test]
fn restore_does_not_zero_out_noncard_friendship_from_status_persons() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    let race_grades = cfg.race_grades()?.to_vec();
    let params = BaseParams {
        extra_count: cfg.inherit().extra_count,
        race_grades: &race_grades,
        friend_chara_id: 9044,
        friend_first_event: 0,
    };
    let data = Arc::new(UafData::load(testing::data_dir())?);
    // 验证 data/cardSkillPool.json 已被自动加载且包含 UAF 固定技能
    assert!(
        !data.skill_pool().is_empty(),
        "仓库 data/cardSkillPool.json 应已加载"
    );

    // 9 人头数组里槽 6（理事长）=65、槽 7（记者）=70，而顶层 friendship_noncard_* 为 0
    let frame = r#"{
        "baseGame": {
            "scenarioId": 7,
            "umaId": 100101,
            "umaStar": 3,
            "turn": 25,
            "vital": 80,
            "maxVital": 100,
            "motivation": 3,
            "fiveStatus": [400, 300, 300, 200, 200],
            "fiveStatusLimit": [2200, 1800, 1800, 1800, 1400],
            "skillPt": 200,
            "skillScore": 0,
            "totalHints": 10,
            "trainLevelCount": [0, 0, 0, 0, 0],
            "failureRateBias": 0,
            "isIll": false,
            "isQieZhe": false,
            "isAiJiao": false,
            "zhongMaBlueCount": [15, 3, 0, 0, 0],
            "isRacing": false,
            "cardId": [302424, 302464, 302484, 302564, 301884, 302644],
            "lockedTrainingId": -1,
            "friendship_noncard_yayoi": 0,
            "friendship_noncard_reporter": 0,
            "friend_stage": 1,
            "friend_outgoingUsed": 0,
            "playing_state": 1,
            "persons": [
                {"friendship": 60, "isHint": false},
                {"friendship": 60, "isHint": false},
                {"friendship": 60, "isHint": false},
                {"friendship": 60, "isHint": false},
                {"friendship": 60, "isHint": false},
                {"friendship": 60, "isHint": false},
                {"friendship": 65, "isHint": false},
                {"friendship": 70, "isHint": false}
            ]
        }
    }"#;
    let status = parse_base_status(frame)?;
    let (game, _) = UafGame::from_frame_json(frame, &status, &params, data)?;
    let yayoi = game
        .persons
        .iter()
        .find(|p| p.person_type == PersonType::Yayoi)
        .expect("应含理事长人头");
    let reporter = game
        .persons
        .iter()
        .find(|p| p.person_type == PersonType::Reporter)
        .expect("应含记者人头");
    assert_eq!(yayoi.friendship, 65, "槽 6 理事长羁绊不应被 0 覆写");
    assert_eq!(reporter.friendship, 70, "槽 7 记者羁绊不应被 0 覆写");
    assert!(
        game.uaf.skill_pool_prior.is_some(),
        "接入 cardSkillPool.json 后应构造动态卡组技能池先验"
    );
    Ok(())
}

#[test]
fn accompaniment_yayoi_reporter_and_noncard_ryoka_grant_real_bonus_and_friendship() -> Result<()> {
    let mut game = make_blank_game()?;
    game.base.turn = 36; // 夏合宿不触发追加训练，精确校验陪同收益
    game.base.uma.vital = 100;
    game.base.uma.five_status = [200; 5];
    game.base.uma.skill_pt = 0;
    game.persons = vec![
        BasePerson {
            person_index: 0,
            person_type: PersonType::Yayoi,
            train_type: -1,
            chara_id: 9001,
            friendship: 60, // 60..80 档 → +4 PT, 羁绊 +7
            is_hint: false,
            card_id: None,
        },
        BasePerson {
            person_index: 1,
            person_type: PersonType::Reporter,
            train_type: -1,
            chara_id: 9002,
            friendship: 80, // >=80 档 → +5 属性, 羁绊 +9
            is_hint: false,
            card_id: None,
        },
        BasePerson {
            person_index: 2,
            person_type: PersonType::Npc,
            train_type: -1,
            chara_id: 9044, // 编成外凉花，<40 档 → +2 PT, 羁绊 +7
            friendship: 20,
            is_hint: false,
            card_id: None,
        },
    ];
    game.base.distribution = vec![vec![0, 1, 2], vec![], vec![], vec![], vec![]];
    let preview = game.preview_training();
    let expected_spd = 200 + preview.train_value[0][0] + 5;
    let expected_pt = preview.train_value[0][5] + 4 + 2;

    let mut decision = StdRng::seed_from_u64(42);
    game.apply_root_action(
        &Action::Train {
            train: 0,
            xiangtan: Xiangtan::None,
        },
        &mut decision,
    )?;

    assert_eq!(
        game.base.uma.five_status[0], expected_spd,
        "记者陪同应加对应训练属性"
    );
    assert_eq!(
        game.base.uma.skill_pt, expected_pt,
        "理事长与编成外凉花陪同应加真实 PT"
    );
    assert_eq!(game.persons[0].friendship, 67);
    assert_eq!(game.persons[1].friendship, 89);
    assert_eq!(game.persons[2].friendship, 27);
    Ok(())
}

#[test]
fn hint_strictly_separates_skill_hints_from_real_pt() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    let data = Arc::new(UafData::load(testing::data_dir())?);

    // 多次独立种子触发红点：无论抽中技能 Hint 还是属性 Hint，都不允许从旧 card.hintBonus[5] 混入虚拟 PT
    let mut saw_skill_hint = false;
    let mut saw_attr_hint = false;
    for seed in 1u64..=40 {
        let mut game = uaf_core::build_game(&cfg, data.clone())?;
        game.base.turn = 36; // 夏合宿不触发追加训练，精确隔离红点技能/属性分支
        game.stage = Stage::Train;
        game.base.uma.vital = 100;
        game.base.uma.skill_pt = 0;
        game.base.uma.total_hints = 0;
        game.base.uma.five_status = [200; 5];
        game.uaf.training_color = [
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Red,
            Color::Yellow,
        ];
        game.persons[0].is_hint = true;
        game.base.distribution = vec![vec![0], vec![], vec![], vec![], vec![]];
        game.set_rule_master(seed);
        let preview = game.preview_training();
        let mut decision = StdRng::seed_from_u64(seed);
        game.apply_root_action(
            &Action::Train {
                train: 0,
                xiangtan: Xiangtan::None,
            },
            &mut decision,
        )?;
        assert_eq!(
            game.base.uma.skill_pt, preview.train_value[0][5],
            "seed={seed}: Hint 不得将旧版 card.hintBonus[5] 虚拟 PT 混入真实 skill_pt"
        );
        if game.base.uma.total_hints > 0 {
            saw_skill_hint = true;
        } else if game.base.uma.five_status[0] > 200 + preview.train_value[0][0] {
            saw_attr_hint = true;
        }
    }
    assert!(
        saw_skill_hint && saw_attr_hint,
        "40 局内应同时覆盖技能 Hint 与真实属性 Hint 分支"
    );
    Ok(())
}

#[test]
fn game_score_parts_uses_concave_skill_eval_not_legacy_total_pt() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    let data = Arc::new(UafData::load(testing::data_dir())?);
    let mut game = uaf_core::build_game(&cfg, data)?;
    game.base.uma.five_status = [1200; 5];
    game.base.uma.skill_pt = 4000;
    game.base.uma.total_hints = 120;

    let parts = game.score_parts()?;
    let terminal =
        uaf_core::skill_eval::terminal_score(&game, &uaf_core::config::SkillEvalConfig::default())?;
    assert!(
        (f64::from(parts.total()) - terminal).abs() <= 1.0,
        "Game::score_parts 应与 skill_eval::terminal_score 一致（parts={}, terminal={}）",
        parts.total(),
        terminal
    );
    let legacy = game.uma().score_parts()?;
    assert_ne!(
        parts.pt, legacy.pt,
        "UafGame::score_parts 不应退回旧版 Uma::total_pt 线性折算"
    );
    Ok(())
}

#[test]
fn unique_effect_type_16_applies_progressive_power_bonus() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let mut cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    // 槽 0 放 301754 [力]目白高峰（uniqueEffectType = 16，最高 +3 力量 Bonus）
    cfg.sim.cards = [301754, 301614, 301784, 301734, 301874, 301884].to_vec();
    let data = Arc::new(UafData::load(testing::data_dir())?);
    let mut game = uaf_core::build_game(&cfg, data)?;
    game.base.uma.motivation = 3;
    game.base.uma.five_status = [200; 5];
    game.uaf.training_color = [
        Color::Blue,
        Color::Red,
        Color::Yellow,
        Color::Blue,
        Color::Red,
    ];
    game.base.distribution = vec![vec![], vec![], vec![0], vec![], vec![]];

    game.base.turn = 10;
    let p_early = game.preview_training().train_value[2][2];
    game.base.turn = 15;
    let p_mid1 = game.preview_training().train_value[2][2];
    game.base.turn = 20;
    let p_mid2 = game.preview_training().train_value[2][2];
    game.base.turn = 30;
    let p_full = game.preview_training().train_value[2][2];

    assert!(
        p_early < p_mid1 && p_mid1 < p_mid2 && p_mid2 < p_full,
        "301754 固有 16 应按回合渐进提升力量训练值: T10={p_early}, T15={p_mid1}, T20={p_mid2}, T30={p_full}"
    );
    Ok(())
}

#[test]
fn ryoka_newyear_fires_on_turn_24_and_inherit_grants_white_factor_hints() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    let data = Arc::new(UafData::load(testing::data_dir())?);

    let mut game = uaf_core::build_game(&cfg, data)?;
    game.base.uma.race_bonus = 0;
    game.base.uma.five_status = [200; 5];
    game.base.uma.skill_pt = 0;
    // 生涯目标赛保持基础 (3, 45) 口径
    let career_turn = (12..72)
        .find(|&t| game.base.uma.is_race_turn(t))
        .expect("默认马娘应有生涯目标赛");
    game.base.turn = career_turn;
    game.stage = Stage::End;
    game.set_rule_master(career_turn as u64);
    let mut rng = StdRng::seed_from_u64(career_turn as u64);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(game.base.uma.skill_pt, 45);
    assert_eq!(game.base.uma.five_status[0], 203);

    // 凉花 C 新年应在 turn=24 Stage::Begin 触发（turn=23 End 不触发）
    game.uaf.ryoka.stage = 2;
    game.base.uma.max_vital = 100;
    game.base.uma.total_hints = 10;
    game.base.turn = 23;
    game.stage = Stage::End;
    game.set_rule_master(23);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(
        game.base.uma.max_vital, 100,
        "turn=23 End 不应提前触发凉花 C 新年"
    );

    game.base.turn = 24;
    game.stage = Stage::Begin;
    game.set_rule_master(24);
    game.run_stage(&RandomTrainer, &mut rng)?;
    assert_eq!(
        game.base.uma.max_vital, 104,
        "turn=24 Begin 应触发凉花 C 新年"
    );
    assert!(
        game.base.uma.total_hints >= 13,
        "凉花 C 新年应给 3 级末脚 Hint"
    );

    // 继承回合 turn=29 应同步给白因子折扣 Hint
    let hints_before_inherit = game.base.uma.total_hints;
    let mut gained_any = false;
    for s in 1u64..=10 {
        let mut g = game.clone();
        g.base.turn = 29;
        g.stage = Stage::End;
        g.set_rule_master(s);
        let mut d = StdRng::seed_from_u64(s);
        g.run_stage(&RandomTrainer, &mut d)?;
        if g.base.uma.total_hints > hints_before_inherit {
            gained_any = true;
            break;
        }
    }
    assert!(gained_any, "继承回合应写入白因子折扣 Hint");
    Ok(())
}

#[test]
fn extra_train_triggers_after_non_xiahesu_training() -> Result<()> {
    let Some(engine_dir) = testing::static_data_dir() else {
        return Ok(());
    };
    umaai_core::Data::init(&engine_dir)?;
    let cfg = umaai::Config::load_from_data_root(&engine_dir, None)?;
    let data = Arc::new(UafData::load(testing::data_dir())?);

    let mut saw_high_vital_extra = false;
    let mut saw_low_vital_heal = false;
    for seed in 1u64..=60 {
        // 高体力（80）：加练选上项 (+5 主属性, -5 体力)
        let mut g_hi = uaf_core::build_game(&cfg, data.clone())?;
        g_hi.base.turn = 10;
        g_hi.stage = Stage::Train;
        g_hi.base.uma.vital = 80;
        g_hi.base.uma.five_status = [200; 5];
        g_hi.base.distribution = vec![vec![]; 5];
        g_hi.uaf.training_color = [
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Red,
            Color::Yellow,
        ];
        g_hi.set_rule_master(seed);
        let expected_spd = 200 + g_hi.preview_training().train_value[0][0];
        let mut d = StdRng::seed_from_u64(seed);
        g_hi.apply_root_action(
            &Action::Train {
                train: 0,
                xiangtan: Xiangtan::None,
            },
            &mut d,
        )?;
        if g_hi.base.uma.five_status[0] == expected_spd + 5 {
            saw_high_vital_extra = true;
        }

        // 低体力（65，训练后 50 < 55）：加练选下项 (+5 体力)
        let mut g_lo = uaf_core::build_game(&cfg, data.clone())?;
        g_lo.base.turn = 10;
        g_lo.stage = Stage::Train;
        g_lo.base.uma.vital = 65;
        g_lo.base.distribution = vec![vec![]; 5];
        g_lo.uaf.training_color = [
            Color::Blue,
            Color::Red,
            Color::Yellow,
            Color::Red,
            Color::Yellow,
        ];
        g_lo.set_rule_master(seed);
        let expected_vital = 65 + g_lo.preview_training().vital_change[0];
        g_lo.apply_root_action(
            &Action::Train {
                train: 0,
                xiangtan: Xiangtan::None,
            },
            &mut d,
        )?;
        if g_lo.base.uma.vital == expected_vital + 5 {
            saw_low_vital_heal = true;
        }
    }
    assert!(
        saw_high_vital_extra,
        "高体力训练后应可触发上项加练 (+5 属性)"
    );
    assert!(saw_low_vital_heal, "低体力训练后应可触发下项加练 (+5 体力)");
    Ok(())
}
