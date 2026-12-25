#!/usr/bin/env python3
"""UAF 单头纯栈 DistilledPolicy (v4) 离线拟合脚本（完整对齐 umaai-matsuri 范式）。

特性：
- 27 维全局状态 + 21 维候选特征 + 10 动作组偏置 → ReLU(32) → clamp(±1500)
- 支持 `--target-key target_ce`（APEX CE 头）与 `--target-key target_mean`（低方差均值热启头）
- 特征 z-score 标准化 + 导出时精确线性融合进 (w_state, w_cand, b1)
- He 初始化 + 零初始化输出层 + 全批量 Adam + 余弦退火
- `top1 - top2` 决策分歧 stakes 加权 ListNet 损失（与 matsuri 同口径）
- 按局 `(file_idx, deck, seed)` 分组 K 折 CV + 固定评估温度 `eval_tau = 200`
- 总体 OOF Regret/KL 护栏 + 逐卡组 OOF KL 护栏 + 权重健康度护栏

用法：
    python scripts/fit_distilled.py --input data/distill_r1.jsonl data/distill_r2.jsonl --output data/distilled_apex.toml
    python scripts/fit_distilled.py --input data/distill_r1.jsonl data/distill_r2.jsonl --target-key target_mean --output data/distilled_mean.toml
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

VERSION = 4
STATE_DIM = 27
CAND_DIM = 21
GROUPS = 10
HIDDEN = 32
RESIDUAL_CLAMP = 1500.0
EVAL_TAU = 200.0


def load_samples(
    paths: list[Path],
    target_key: str = "target_ce",
    min_cand_n: int = 0,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for file_idx, path in enumerate(paths):
        if not path.exists():
            raise FileNotFoundError(f"输入样本文件不存在: {path}")
        with path.open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                cands = row.get("candidates", [])
                if min_cand_n > 0:
                    filtered = [
                        c for c in cands if c.get("sample_n") is None or int(c["sample_n"]) >= min_cand_n
                    ]
                    if len(filtered) >= 2:
                        cands = filtered
                if len(cands) < 2:
                    continue
                if any(target_key not in c for c in cands):
                    raise ValueError(f"输入样本缺少目标字段 {target_key!r}: {path}")
                target = np.asarray([c[target_key] for c in cands], dtype=np.float64)
                base_score = np.asarray([c["base_score"] for c in cands], dtype=np.float64)
                if not (np.all(np.isfinite(target)) and np.all(np.isfinite(base_score))):
                    continue
                state = np.asarray(row["state"], dtype=np.float64)
                cand = np.asarray([c["cand"] for c in cands], dtype=np.float64)
                group = np.asarray([c["group"] for c in cands], dtype=np.int64)
                if state.shape != (STATE_DIM,) or cand.shape[1] != CAND_DIM:
                    raise ValueError(
                        f"特征维度不匹配: state={state.shape} (期望 {STATE_DIM}), "
                        f"cand={cand.shape} (期望 (*, {CAND_DIM}))"
                    )
                if not (np.all(np.isfinite(state)) and np.all(np.isfinite(cand))):
                    continue
                deck = str(row.get("deck", "default"))
                seed = int(row.get("seed", 0))
                samples.append(
                    {
                        "game_key": f"{file_idx}:{deck}:{seed}",
                        "deck": deck,
                        "seed": seed,
                        "turn": int(row.get("turn", 0)),
                        "state": state,
                        "cand": cand,
                        "group": group,
                        "base": base_score,
                        "target": target,
                    }
                )
    if not samples:
        raise RuntimeError(f"未读取到有效蒸馏样本: {[str(p) for p in paths]}")
    return samples


def pack_dataset(samples: list[dict[str, Any]]) -> dict[str, Any]:
    n_dec = len(samples)
    counts = np.asarray([len(s["base"]) for s in samples], dtype=np.int64)
    starts = np.zeros(n_dec, dtype=np.int64)
    if n_dec > 1:
        starts[1:] = np.cumsum(counts[:-1])
    total_rows = int(np.sum(counts))

    states = np.stack([s["state"] for s in samples], axis=0).astype(np.float64)
    cands = np.concatenate([s["cand"] for s in samples], axis=0).astype(np.float64)
    groups = np.concatenate([s["group"] for s in samples], axis=0).astype(np.int64)
    base = np.concatenate([s["base"] for s in samples], axis=0).astype(np.float64)
    target = np.concatenate([s["target"] for s in samples], axis=0).astype(np.float64)
    dec_idx = np.repeat(np.arange(n_dec, dtype=np.int64), counts)
    decks = [str(s["deck"]) for s in samples]

    # 对齐 umaai-matsuri：stakes 权重按最优与次优（top1 - top2）差距加权，归一化到均值 1.0
    gaps = np.empty(n_dec, dtype=np.float64)
    best_idx = np.empty(n_dec, dtype=np.int64)
    for i in range(n_dec):
        lo = int(starts[i])
        hi = lo + int(counts[i])
        seg = target[lo:hi]
        best_local = int(np.argmax(seg))
        best_idx[i] = lo + best_local
        seg_sorted = np.sort(seg)
        gaps[i] = float(seg_sorted[-1] - seg_sorted[-2])

    stakes = np.clip(gaps / 100.0, 0.2, 3.0)
    stakes /= max(float(np.mean(stakes)), 1e-12)
    row_stakes = stakes[dec_idx]

    return {
        "n_dec": np.asarray(n_dec, dtype=np.int64),
        "total_rows": np.asarray(total_rows, dtype=np.int64),
        "starts": starts,
        "counts": counts,
        "dec_idx": dec_idx,
        "states": states,
        "cands": cands,
        "groups": groups,
        "base": base,
        "target": target,
        "best_idx": best_idx,
        "stakes": stakes,
        "row_stakes": row_stakes,
        "decks": decks,
    }


def segmented_softmax(
    values: np.ndarray,
    starts: np.ndarray,
    dec_idx: np.ndarray,
) -> np.ndarray:
    seg_max = np.maximum.reduceat(values, starts)
    shifted = np.clip(values - seg_max[dec_idx], -60.0, 60.0)
    exp_v = np.exp(shifted)
    seg_sum = np.add.reduceat(exp_v, starts)
    return exp_v / seg_sum[dec_idx]


def compute_norm_stats(packed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_mean = np.mean(packed["states"], axis=0)
    s_std = np.std(packed["states"], axis=0)
    s_std = np.where(s_std > 1e-5, s_std, 1.0)

    c_mean = np.mean(packed["cands"], axis=0)
    c_std = np.std(packed["cands"], axis=0)
    c_std = np.where(c_std > 1e-5, c_std, 1.0)
    return s_mean, s_std, c_mean, c_std


def fuse_standardization(
    params: dict[str, np.ndarray],
    s_mean: np.ndarray,
    s_std: np.ndarray,
    c_mean: np.ndarray,
    c_std: np.ndarray,
    out_scale: float,
) -> dict[str, Any]:
    w_state_fused = params["w_state"] / s_std[None, :]
    w_cand_fused = params["w_cand"] / c_std[None, :]
    b1_fused = params["b1"] - w_state_fused @ s_mean - w_cand_fused @ c_mean
    w2_fused = params["w2"] * out_scale
    b2_arr = np.asarray(params["b2"], dtype=np.float64).reshape(-1)
    b2_fused = float(b2_arr[0]) * out_scale
    return {
        "w_state": w_state_fused,
        "w_cand": w_cand_fused,
        "group_bias": params["group_bias"].copy(),
        "b1": b1_fused,
        "w2": w2_fused,
        "b2": b2_fused,
    }


def predict_residuals_fused(packed: dict[str, Any], weights: dict[str, Any]) -> np.ndarray:
    h_state = weights["b1"][None, :] + packed["states"] @ weights["w_state"].T
    pre = (
        h_state[packed["dec_idx"]]
        + weights["group_bias"][packed["groups"]]
        + packed["cands"] @ weights["w_cand"].T
    )
    act = np.maximum(pre, 0.0)
    raw_res = act @ weights["w2"] + float(weights["b2"])
    return np.clip(raw_res, -RESIDUAL_CLAMP, RESIDUAL_CLAMP)


def predict_residuals_flat(
    states_rows: np.ndarray,
    cands_rows: np.ndarray,
    groups: np.ndarray,
    weights: dict[str, Any],
) -> np.ndarray:
    """按展平候选行直接前向推理（供 PKPO 训练脚本复用）。"""
    pre = (
        weights["b1"][None, :]
        + states_rows @ weights["w_state"].T
        + cands_rows @ weights["w_cand"].T
        + weights["group_bias"][groups]
    )
    act = np.maximum(pre, 0.0)
    raw_res = act @ weights["w2"] + float(weights["b2"])
    return np.clip(raw_res, -RESIDUAL_CLAMP, RESIDUAL_CLAMP)


def evaluate_packed(
    packed: dict[str, Any],
    residuals: np.ndarray,
    eval_tau: float = EVAL_TAU,
) -> dict[str, Any]:
    starts = packed["starts"]
    counts = packed["counts"]
    dec_idx = packed["dec_idx"]
    target = packed["target"]
    pred_scores = packed["base"] + residuals

    p_target = segmented_softmax(target / eval_tau, starts, dec_idx)
    p_pred = segmented_softmax(pred_scores / eval_tau, starts, dec_idx)

    kl_terms = p_target * (
        np.log(np.clip(p_target, 1e-12, 1.0)) - np.log(np.clip(p_pred, 1e-12, 1.0))
    )
    per_dec_kl = np.add.reduceat(kl_terms, starts)

    n_dec = int(packed["n_dec"])
    decks = packed["decks"]
    deck_hits: dict[str, int] = defaultdict(int)
    deck_regret: dict[str, float] = defaultdict(float)
    deck_kl: dict[str, float] = defaultdict(float)
    deck_n: dict[str, int] = defaultdict(int)

    hits = 0
    regret_sum = 0.0
    for i in range(n_dec):
        lo = int(starts[i])
        hi = lo + int(counts[i])
        seg_pred = pred_scores[lo:hi]
        seg_t = target[lo:hi]
        chosen = int(np.argmax(seg_pred))
        best = int(np.argmax(seg_t))
        hit = 1 if chosen == best else 0
        reg = max(0.0, float(seg_t[best] - seg_t[chosen]))
        hits += hit
        regret_sum += reg
        dk = decks[i]
        deck_hits[dk] += hit
        deck_regret[dk] += reg
        deck_kl[dk] += float(per_dec_kl[i])
        deck_n[dk] += 1

    per_deck = {
        dk: {
            "n_dec": deck_n[dk],
            "top1_match": deck_hits[dk] / max(deck_n[dk], 1),
            "mean_regret": deck_regret[dk] / max(deck_n[dk], 1),
            "mean_kl": deck_kl[dk] / max(deck_n[dk], 1),
        }
        for dk in sorted(deck_n.keys())
    }

    return {
        "top1_match": hits / max(n_dec, 1),
        "mean_regret": regret_sum / max(n_dec, 1),
        "mean_kl": float(np.mean(per_dec_kl)),
        "per_deck": per_deck,
    }


def fit_packed(
    packed: dict[str, Any],
    epochs: int,
    lr: float,
    l2: float,
    res_l2: float,
    tau: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    s_mean, s_std, c_mean, c_std = compute_norm_stats(packed)
    states_n = (packed["states"] - s_mean[None, :]) / s_std[None, :]
    cands_n = (packed["cands"] - c_mean[None, :]) / c_std[None, :]

    starts = packed["starts"]
    dec_idx = packed["dec_idx"]
    groups = packed["groups"]
    base = packed["base"]
    target = packed["target"]
    row_stakes = packed["row_stakes"]
    n_dec = int(packed["n_dec"])
    total_rows = int(packed["total_rows"])

    p_target = segmented_softmax(target / tau, starts, dec_idx)

    rng = np.random.default_rng(seed)
    scale1 = math.sqrt(2.0 / (STATE_DIM + CAND_DIM + 4))
    params: dict[str, np.ndarray] = {
        "w_state": rng.normal(0.0, scale1, size=(HIDDEN, STATE_DIM)),
        "w_cand": rng.normal(0.0, scale1, size=(HIDDEN, CAND_DIM)),
        "group_bias": rng.normal(0.0, 0.1, size=(GROUPS, HIDDEN)),
        "b1": np.zeros(HIDDEN, dtype=np.float64),
        "w2": np.zeros(HIDDEN, dtype=np.float64),
        "b2": np.zeros(1, dtype=np.float64),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for ep in range(1, epochs + 1):
        lr_t = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(epochs, 1))))

        h_state = params["b1"][None, :] + states_n @ params["w_state"].T
        pre = h_state[dec_idx] + params["group_bias"][groups] + cands_n @ params["w_cand"].T
        act = np.maximum(pre, 0.0)
        raw_res = act @ params["w2"] + params["b2"][0]
        scaled_res = raw_res * tau
        res = np.clip(scaled_res, -RESIDUAL_CLAMP, RESIDUAL_CLAMP)
        logits = (base + res) / tau
        q = segmented_softmax(logits, starts, dec_idx)

        in_clamp = (np.abs(scaled_res) < RESIDUAL_CLAMP).astype(np.float64)
        d_raw = row_stakes * (q - p_target) * in_clamp / n_dec + (res_l2 / total_rows) * raw_res

        g_w2 = act.T @ d_raw + l2 * params["w2"]
        g_b2 = np.asarray([np.sum(d_raw)], dtype=np.float64)

        d_pre = (d_raw[:, None] * params["w2"][None, :]) * (pre > 0.0)
        d_h_state = np.zeros((n_dec, HIDDEN), dtype=np.float64)
        np.add.at(d_h_state, dec_idx, d_pre)

        g_b1 = np.sum(d_h_state, axis=0)
        g_w_state = d_h_state.T @ states_n + l2 * params["w_state"]
        g_w_cand = d_pre.T @ cands_n + l2 * params["w_cand"]
        g_gb = np.zeros_like(params["group_bias"])
        np.add.at(g_gb, groups, d_pre)
        g_gb += l2 * params["group_bias"]

        grads = {
            "w_state": g_w_state,
            "w_cand": g_w_cand,
            "group_bias": g_gb,
            "b1": g_b1,
            "w2": g_w2,
            "b2": g_b2,
        }
        b1_corr = 1.0 - beta1**ep
        b2_corr = 1.0 - beta2**ep
        for k, g in grads.items():
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            m_hat = m[k] / b1_corr
            v_hat = v[k] / b2_corr
            params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

    fused = fuse_standardization(params, s_mean, s_std, c_mean, c_std, tau)

    h_n = params["b1"][None, :] + states_n @ params["w_state"].T
    pre_n = h_n[dec_idx] + params["group_bias"][groups] + cands_n @ params["w_cand"].T
    res_n = np.clip((np.maximum(pre_n, 0.0) @ params["w2"] + params["b2"][0]) * tau, -RESIDUAL_CLAMP, RESIDUAL_CLAMP)
    res_f = predict_residuals_fused(packed, fused)
    max_diff = float(np.max(np.abs(res_n - res_f)))
    if max_diff > 1e-4:
        raise RuntimeError(f"标准化线性融合校验失败: max_diff={max_diff:.6e}")

    return fused, params


def make_game_folds(samples: list[dict[str, Any]], k: int) -> list[tuple[list[int], list[int]]]:
    game_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(samples):
        game_to_indices[str(s["game_key"])].append(idx)

    unique_games = sorted(game_to_indices.keys())
    if len(unique_games) < 2:
        raise RuntimeError(f"至少需要 2 局不同样本才能执行按局分组交叉验证，当前仅 {len(unique_games)} 局")
    actual_k = min(k, len(unique_games))
    fold_games: list[list[str]] = [[] for _ in range(actual_k)]
    for i, gk in enumerate(unique_games):
        fold_games[i % actual_k].append(gk)

    folds: list[tuple[list[int], list[int]]] = []
    for f in range(actual_k):
        val_set = set(fold_games[f])
        train_idx: list[int] = []
        val_idx: list[int] = []
        for idx, s in enumerate(samples):
            if str(s["game_key"]) in val_set:
                val_idx.append(idx)
            else:
                train_idx.append(idx)
        folds.append((train_idx, val_idx))
    return folds


def effective_rank(mat: np.ndarray) -> float:
    s = np.linalg.svd(mat, compute_uv=False)
    energy = s * s
    total = float(np.sum(energy))
    if total <= 1e-18:
        return 0.0
    p = energy / total
    p = p[p > 1e-15]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def inspect_weight_health(
    fused: dict[str, Any],
    norm_params: dict[str, np.ndarray],
) -> dict[str, Any]:
    w_state_n = norm_params["w_state"]
    w_cand_n = norm_params["w_cand"]
    w2_n = norm_params["w2"]
    b1_f = fused["b1"]

    ws_row_norms = np.linalg.norm(w_state_n, axis=1)
    wc_row_norms = np.linalg.norm(w_cand_n, axis=1)
    active_state_rows = int(np.sum(ws_row_norms > 1e-4))
    active_hidden = int(np.sum((wc_row_norms > 1e-4) & (np.abs(w2_n) > 1e-4)))

    return {
        "w_state_norm": float(np.linalg.norm(fused["w_state"])),
        "w_state_norm_z": float(np.linalg.norm(w_state_n)),
        "w_cand_norm": float(np.linalg.norm(fused["w_cand"])),
        "w_cand_norm_z": float(np.linalg.norm(w_cand_n)),
        "w2_norm": float(np.linalg.norm(fused["w2"])),
        "active_state_rows": active_state_rows,
        "active_hidden_neurons": active_hidden,
        "w_state_eff_rank": effective_rank(w_state_n),
        "w_cand_eff_rank": effective_rank(w_cand_n),
        "b1_min": float(np.min(b1_f)),
        "b1_max": float(np.max(b1_f)),
    }


def fmt_vec(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):.6f}" for x in arr) + "]"


def fmt_mat(mat: np.ndarray) -> str:
    rows = ",\n".join("  " + fmt_vec(row) for row in mat)
    return "[\n" + rows + "\n]"


def format_toml(weights: dict[str, Any], header: str = "") -> str:
    body = (
        f"version = {VERSION}\n"
        f"hidden = {HIDDEN}\n"
        f"w_state = {fmt_mat(weights['w_state'])}\n"
        f"w_cand = {fmt_mat(weights['w_cand'])}\n"
        f"group_bias = {fmt_mat(weights['group_bias'])}\n"
        f"b1 = {fmt_vec(weights['b1'])}\n"
        f"w2 = {fmt_vec(weights['w2'])}\n"
        f"b2 = {float(weights['b2']):.6f}\n"
    )
    return (header + body) if header else body


def export_toml(weights: dict[str, Any], out_path: Path, header: str = "") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_toml(weights, header=header), encoding="utf-8", newline="\n")
    print(f"已导出蒸馏权重: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="拟合 UAF DistilledPolicy (v4)（对齐 umaai-matsuri）")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[Path("data/distill_samples.jsonl")],
        help="一个或多个 JSONL 蒸馏样本文件",
    )
    parser.add_argument(
        "--target-key",
        type=str,
        default="target_ce",
        choices=["target_ce", "target_mean"],
        help="拟合目标字段（target_ce = APEX CE 头；target_mean = 低方差均值热启头）",
    )
    parser.add_argument("--output", type=Path, default=Path("data/distilled_apex.toml"))
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--lr", type=float, default=1.5e-2)
    parser.add_argument("--res-l2", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--eval-tau", type=float, default=EVAL_TAU)
    parser.add_argument("--tau", type=float, nargs="+", default=None)
    parser.add_argument("--l2", type=float, nargs="+", default=None)
    parser.add_argument("--min-cand-n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args()

    samples = load_samples(args.input, target_key=args.target_key, min_cand_n=args.min_cand_n)
    unique_games = len({str(s["game_key"]) for s in samples})
    full_packed = pack_dataset(samples)
    print(
        f"载入有效决策样本: {len(samples)}（来自 {unique_games} 局，总候选行 {int(full_packed['total_rows'])}，target={args.target_key}）"
    )

    folds = make_game_folds(samples, args.folds)
    fold_packs = [
        (pack_dataset([samples[i] for i in tr]), pack_dataset([samples[i] for i in va]), va)
        for tr, va in folds
    ]
    print(f"按局分组 {len(folds)} 折交叉验证（零同局泄漏，eval_tau={args.eval_tau:.0f}）")

    taus = args.tau if args.tau is not None else [100.0, 150.0, 200.0, 300.0]
    l2s = args.l2 if args.l2 is not None else [3e-4, 1e-3, 3e-3, 1e-2]

    zero_res = np.zeros(int(full_packed["total_rows"]), dtype=np.float64)
    base_m = evaluate_packed(full_packed, zero_res, eval_tau=args.eval_tau)
    print(
        f"纯手写基线: top1={base_m['top1_match'] * 100:.2f}%  "
        f"regret={base_m['mean_regret']:.2f}  KL={base_m['mean_kl']:.4f}"
    )

    grid_results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None

    for tau in taus:
        for l2 in l2s:
            oof_res = np.zeros(int(full_packed["total_rows"]), dtype=np.float64)
            for fold_id, (tr_pack, va_pack, va_indices) in enumerate(fold_packs):
                fused_f, _ = fit_packed(
                    tr_pack,
                    epochs=args.epochs,
                    lr=args.lr,
                    l2=l2,
                    res_l2=args.res_l2,
                    tau=tau,
                    seed=args.seed + fold_id * 1009,
                )
                va_res = predict_residuals_fused(va_pack, fused_f)
                va_starts = va_pack["starts"]
                va_counts = va_pack["counts"]
                full_starts = full_packed["starts"]
                for local_i, orig_i in enumerate(va_indices):
                    lo_v = int(va_starts[local_i])
                    cnt = int(va_counts[local_i])
                    lo_f = int(full_starts[orig_i])
                    oof_res[lo_f : lo_f + cnt] = va_res[lo_v : lo_v + cnt]

            oof_m = evaluate_packed(full_packed, oof_res, eval_tau=args.eval_tau)
            kl_delta = oof_m["mean_kl"] - base_m["mean_kl"]
            regret_delta = oof_m["mean_regret"] - base_m["mean_regret"]
            top1_delta = (oof_m["top1_match"] - base_m["top1_match"]) * 100.0
            per_deck_kl_ok = all(
                oof_m["per_deck"][dk]["mean_kl"] < base_m["per_deck"][dk]["mean_kl"]
                for dk in base_m["per_deck"]
            )
            row = {
                "tau": tau,
                "l2": l2,
                "base_kl": base_m["mean_kl"],
                "oof_kl": oof_m["mean_kl"],
                "kl_delta": kl_delta,
                "oof_regret": oof_m["mean_regret"],
                "regret_delta": regret_delta,
                "oof_top1": oof_m["top1_match"],
                "top1_delta_pp": top1_delta,
                "per_deck_kl_ok": per_deck_kl_ok,
                "per_deck": oof_m["per_deck"],
            }
            grid_results.append(row)
            print(
                f"  tau={tau:>5.0f}  l2={l2:<7.1e} | "
                f"OOF top1={oof_m['top1_match'] * 100:5.2f}% ({top1_delta:+5.2f}pp)  "
                f"regret={oof_m['mean_regret']:6.2f} ({regret_delta:+6.2f})  "
                f"KL={oof_m['mean_kl']:.4f} ({kl_delta:+.4f}) deck_kl_ok={per_deck_kl_ok}",
                flush=True,
            )
            # 优先选满足全卡组 KL 护栏且 OOF Regret 最低的配置
            key_now = (0 if per_deck_kl_ok else 1, row["oof_regret"], row["kl_delta"])
            if best_cfg is None or key_now < (
                0 if best_cfg["per_deck_kl_ok"] else 1,
                best_cfg["oof_regret"],
                best_cfg["kl_delta"],
            ):
                best_cfg = row

    assert best_cfg is not None
    print(
        f"\n最佳 OOF 超参: tau={best_cfg['tau']:.0f}, l2={best_cfg['l2']:.1e} | "
        f"top1={best_cfg['oof_top1'] * 100:.2f}% ({best_cfg['top1_delta_pp']:+.2f}pp), "
        f"regret={best_cfg['oof_regret']:.2f} ({best_cfg['regret_delta']:+.2f}), "
        f"KL={best_cfg['oof_kl']:.4f} ({best_cfg['kl_delta']:+.4f})"
    )
    for dk, dm in best_cfg["per_deck"].items():
        bm = base_m["per_deck"][dk]
        print(
            f"  [deck {dk}] n={dm['n_dec']} "
            f"top1={dm['top1_match']*100:.2f}% ({(dm['top1_match']-bm['top1_match'])*100:+.2f}pp) "
            f"regret={dm['mean_regret']:.2f} ({dm['mean_regret']-bm['mean_regret']:+.2f}) "
            f"KL={dm['mean_kl']:.4f} ({dm['mean_kl']-bm['mean_kl']:+.4f})"
        )

    fused_full, norm_full = fit_packed(
        full_packed,
        epochs=args.epochs,
        lr=args.lr,
        l2=float(best_cfg["l2"]),
        res_l2=args.res_l2,
        tau=float(best_cfg["tau"]),
        seed=args.seed,
    )
    train_res = predict_residuals_fused(full_packed, fused_full)
    train_m = evaluate_packed(full_packed, train_res, eval_tau=args.eval_tau)
    health = inspect_weight_health(fused_full, norm_full)
    print(
        f"全量拟合: top1={train_m['top1_match'] * 100:.2f}%  "
        f"regret={train_m['mean_regret']:.2f}  KL={train_m['mean_kl']:.4f}"
    )
    print(
        f"权重健康: ||w_state||_z={health['w_state_norm_z']:.3f} (eff_rank={health['w_state_eff_rank']:.1f}, "
        f"active_rows={health['active_state_rows']}/{HIDDEN}), "
        f"||w_cand||_z={health['w_cand_norm_z']:.3f} (eff_rank={health['w_cand_eff_rank']:.1f}), "
        f"active_hidden={health['active_hidden_neurons']}/{HIDDEN}, "
        f"b1=[{health['b1_min']:.2f}, {health['b1_max']:.2f}]"
    )

    guardrail_errors: list[str] = []
    if best_cfg["kl_delta"] >= 0.0:
        guardrail_errors.append(
            f"OOF KL 未优于纯手写基线 (oof_kl={best_cfg['oof_kl']:.4f} >= base_kl={best_cfg['base_kl']:.4f})"
        )
    if best_cfg["regret_delta"] >= 0.0:
        guardrail_errors.append(
            f"OOF Regret 未优于纯手写基线 (delta={best_cfg['regret_delta']:+.2f})"
        )
    for dk, dm in best_cfg["per_deck"].items():
        bm = base_m["per_deck"][dk]
        if dm["mean_kl"] >= bm["mean_kl"]:
            guardrail_errors.append(
                f"卡组 {dk} OOF KL 劣化 ({dm['mean_kl']:.4f} >= base {bm['mean_kl']:.4f})"
            )
    if health["w_state_norm_z"] <= 1e-4 or health["active_state_rows"] < HIDDEN // 4:
        guardrail_errors.append(
            f"w_state 发生塌缩/状态失明 (norm_z={health['w_state_norm_z']:.6f}, "
            f"active_rows={health['active_state_rows']}/{HIDDEN})"
        )
    if health["active_hidden_neurons"] < HIDDEN // 4:
        guardrail_errors.append(
            f"隐层存活神经元过少 ({health['active_hidden_neurons']}/{HIDDEN})"
        )

    if args.report_json is not None:
        report = {
            "target_key": args.target_key,
            "samples": len(samples),
            "unique_games": unique_games,
            "base": base_m,
            "best": best_cfg,
            "train": train_m,
            "health": health,
            "grid": grid_results,
            "guardrail_errors": guardrail_errors,
        }
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if guardrail_errors:
        print("\n[护栏拦截] 检测到以下异常：", file=sys.stderr)
        for msg in guardrail_errors:
            print(f"  - {msg}", file=sys.stderr)
        if not args.force:
            print("已拒绝覆盖导出权重（如确需强制导出请加 --force）。", file=sys.stderr)
            sys.exit(2)

    export_toml(fused_full, args.output)


if __name__ == "__main__":
    main()
