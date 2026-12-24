# UAF 蒸馏重训 2026-12-24

CI run 51541661407（分支 distill/retrain-20261224，基线 master cb6c7d7 上游同步后）。
两轮 ExIt：每轮 32 局 x teacher search_n=2048（16 分片 x2 局并行），第1轮 --no-distilled seed 20261223+，fit epochs350；第2轮带第1轮头 seed 20261323+，合并 4352 样本/64 局 fit epochs350。
fit2 OOF KL 0.169（base 0.458），OOF regret 37.0（delta -74.5），OOF top1 0.592（+24.5pp），health w_state_norm 16.67 active rows 32/32，guardrail_errors []。
权重 data/distilled_apex.toml 18558 B sha256 42ae2e4542f803f11b69267e4f0a61982a6548852720a9c7dbda772834577ae0。
bench A/B 同 seed：200 vs 200 局 search_n=512，默认卡组含凉花 301884。on mean 46561.3 apex_ce 47118.2 all_win 98.5%；off mean 45066.8 apex_ce 45820.5 all_win 88.5%；delta_mean +1494.5 delta_apex_ce +1297.7，gate_pass=true，权重落仓 use_distilled=true。
口径：代理分教师，无技能购入，非官方评价点；数据未与日服 master 对账。
五配卡新口径重跑 run 51541555756 见 docs/bench-5decks-20261224.md。
