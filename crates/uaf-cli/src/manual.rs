//! 手动训练员（机制核对面板，消费只读 `UafView` 与 `TrainingPreview`）

use std::io::{self, Write};

use anyhow::{Context, Result, anyhow};
use rand::rngs::StdRng;
use uaf_core::game::{Action, UafGame, UafState};
use uaf_core::{UafConfig, UafTrainer};
use umaai_core::Data;
use umaai_core::gamedata::{EventChoice, EventData};
use umasim::game::{Game, Trainer};

/// 手动训练员：打印 UAF 局面、训练预览与启发式参考，从标准输入读取编号
pub struct ManualTrainer;

impl ManualTrainer {
    fn read_index(prompt: &str, len: usize) -> Result<usize> {
        let stdin = io::stdin();
        loop {
            print!("{prompt}");
            io::stdout().flush().context("刷新标准输出失败")?;
            let mut line = String::new();
            if stdin.read_line(&mut line).context("读取标准输入失败")? == 0 {
                return Err(anyhow!("标准输入已关闭"));
            }
            let text = line.trim();
            if text.is_empty() {
                continue;
            }
            if text.eq_ignore_ascii_case("q") {
                return Err(anyhow!("手动训练员退出"));
            }
            match text.parse::<usize>() {
                Ok(idx) if idx < len => return Ok(idx),
                _ => println!(
                    "无效输入：请输入 0..{} 之间的编号（q 退出）",
                    len.saturating_sub(1)
                ),
            }
        }
    }

    fn show_board(game: &UafGame, actions: &[Action]) -> Result<String> {
        let consts = &Data::get()?.consts;
        let uma = game.uma();
        let view = game.view();
        let preview = game.preview_training();
        let xhs_tag = if UafState::is_xiahesu(game.turn()) {
            " [夏合宿]"
        } else {
            ""
        };

        let mut out = String::new();
        out.push_str(&format!(
            "回合 {}/{}{}  相谈={}  蓄力={}  凉花阶段={}(已出{}/5)\n",
            game.turn(),
            game.max_turn(),
            xhs_tag,
            view.xiangtan_remain,
            if view.last_turn_not_train { "+3" } else { "0" },
            view.ryoka_stage,
            view.ryoka_outgoing_used
        ));
        out.push_str(&format!(
            "三色总级 蓝{}/红{}/黄{}  Buff回合 蓝{}/红{}/黄{}  胜场 蓝{}/红{}/黄{}(训练+{preview_bonus}%)\n",
            view.color_level_total[0],
            view.color_level_total[1],
            view.color_level_total[2],
            view.buff_num[0],
            view.buff_num[1],
            view.buff_num[2],
            view.color_win_count[0],
            view.color_win_count[1],
            view.color_win_count[2],
            preview_bonus = preview.uaf_training_bonus
        ));
        out.push_str(&format!(
            "体力 {}/{}  干劲 {}  PT {}  五维 速{} 耐{} 力{} 根{} 智{}\n",
            uma.vital,
            uma.max_vital,
            uma.motivation,
            uma.skill_pt,
            uma.five_status[0],
            uma.five_status[1],
            uma.five_status[2],
            uma.five_status[3],
            uma.five_status[4]
        ));

        out.push_str("训练预览:\n");
        for train in 0..5 {
            let color = view.training_color[train];
            let lv = view.training_level[color.as_index()][train];
            let val = preview.train_value[train];
            out.push_str(&format!(
                "  {}[{} Lv{:>2}] 人{}(彩{}) 收益[{:>2},{:>2},{:>2},{:>2},{:>2}|PT{:>2}] 体{:>3} 败{:>2}% 等+{}\n",
                consts.train_name(train),
                color,
                lv,
                game.count_training_persons(train),
                preview.shining_num[train],
                val[0],
                val[1],
                val[2],
                val[3],
                val[4],
                val[5],
                preview.vital_change[train],
                preview.fail_rate[train],
                preview.level_gain[train]
            ));
        }

        // 启发式前 5 推荐参考
        let trainer = UafTrainer::new(UafConfig::default());
        let scores = trainer.score_actions(game, actions);
        let mut ranked: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.push_str("启发式参考 Top5:\n");
        for (idx, score) in ranked.into_iter().take(5) {
            out.push_str(&format!(
                "  [{idx:>2}] {:<12} 分={score:>7.1}\n",
                actions[idx]
            ));
        }

        out.push_str("全部可选动作:\n");
        for (idx, action) in actions.iter().enumerate() {
            out.push_str(&format!("  [{idx:>2}] {action}\n"));
        }
        Ok(out)
    }

    fn show_choices(choices: &[Vec<EventChoice>]) -> String {
        let mut out = String::from("事件选项:\n");
        for (idx, group) in choices.iter().enumerate() {
            out.push_str(&format!("  [{idx}]"));
            if group.is_empty() {
                out.push_str(" （空组）");
            }
            for choice in group {
                out.push_str(&format!("  概率{}% {}", choice.prob, choice.value));
            }
            out.push('\n');
        }
        out
    }
}

impl Trainer<UafGame> for ManualTrainer {
    fn select_action(
        &self,
        game: &UafGame,
        actions: &[Action],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        println!("{}", Self::show_board(game, actions)?);
        Self::read_index("> 选择动作编号: ", actions.len())
    }

    fn select_choice(
        &self,
        _game: &UafGame,
        choices: &[Vec<EventChoice>],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        println!("{}", Self::show_choices(choices));
        Self::read_index("> 选择事件选项编号: ", choices.len())
    }

    fn select_event_choice(
        &self,
        game: &UafGame,
        event: &EventData,
        choices: &[Vec<EventChoice>],
        rng: &mut StdRng,
    ) -> Result<usize> {
        println!("事件 #{} {}", event.id, event.name);
        self.select_choice(game, choices, rng)
    }
}
