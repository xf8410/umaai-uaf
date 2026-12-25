#!/usr/bin/env python3
"""纯 NumPy PKPO (max@K LOO) + PPO-Clip + 反向 KL 锚定闭环训练脚本（完整对齐 umaai-matsuri）。

针对 UAF `DistilledPolicy` v4（`State 27 + Cand 21 + GroupBias[10] → ReLU(32) → clamp(±1500)`）：
1. 从低方差 ExIt 均值头（如 `data/distilled_mean.toml`）无损反融标准化后热启；
2. 每轮在 4 套 UAF 主卡组（`21101 / 21011 / 21110 / 20111`）上调用 `target/release/rl_sample.exe`
   并行采样紧凑 `.rlsamp` 轨迹；
3. 按卡组独立计算精确无偏连续 `max@K` 留一优势（`lgamma` O(M) 前缀/后缀和），
   执行纯高 K PKPO（或自定义 CeSoR K 表）+ PPO-Clip + 反向 KL 锚定 + 参考权重 L2 更新；
4. 导出 `version = 4` TOML（复用 `scripts/fit_distilled.py` 的标准化融合与格式化逻辑）。

用法示例（Matsuri 同源纯高 K 配置：均值头热启 + K=16, temp=50, beta_kl=0.005, 20 轮）：
    python scripts/train_peak_rollout.py \
        --init-policy data/distilled_mean.toml \
        --target-k 16 --pure-high-k --iters 20 --games 512 \
        --temp 50 --beta-kl 0.005 --out-dir data/pkpo_k16
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
import tomllib
from typing import Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fit_distilled import (  # noqa: E402
    CAND_DIM,
    GROUPS,
    HIDDEN,
    RESIDUAL_CLAMP,
    STATE_DIM,
    VERSION,
    format_toml,
    fuse_standardization,
    predict_residuals_flat,
)

RLSAMP_MAGIC = b"URLSAM01"
RLSAMP_VERSION = 1
HEADER_FMT = "<8sIIIfQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 48

GAME_DTYPE = np.dtype(
    [
        ("seed", "<u8"),
        ("score", "<i4"),
        ("pt", "<i4"),
        ("turn", "<i4"),
        ("all_win", "<u4"),
    ]
)
DEC_DTYPE = np.dtype(
    [
        ("game_idx", "<u4"),
        ("row_start", "<u4"),
        ("n_cands", "<u2"),
        ("chosen_local", "<u2"),
        ("beh_logp", "<f4"),
        ("state", "<f4", (STATE_DIM,)),
    ]
)
CAND_DTYPE = np.dtype(
    [
        ("group", "<u4"),
        ("hand_base", "<f4"),
        ("cand", "<f4", (CAND_DIM,)),
    ]
)

VALID_DECKS = ("21101", "21011", "21110", "20111")


def load_v4_toml(path: Path) -> dict:
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    ver = int(raw["version"])
    if ver != VERSION:
        raise ValueError(f"不支持的权重版本 version={ver}（期望 {VERSION}）")
    hidden = int(raw["hidden"])
    if hidden != HIDDEN:
        raise ValueError(f"不支持的隐藏层宽度 hidden={hidden}（期望 {HIDDEN}）")
    w_state = np.asarray(raw["w_state"], dtype=np.float64)
    w_cand = np.asarray(raw["w_cand"], dtype=np.float64)
    group_bias = np.asarray(raw["group_bias"], dtype=np.float64)
    b1 = np.asarray(raw["b1"], dtype=np.float64)
    w2 = np.asarray(raw["w2"], dtype=np.float64)
    b2 = float(raw["b2"])
    if w_state.shape != (HIDDEN, STATE_DIM):
        raise ValueError(f"w_state 形状非法: {w_state.shape}")
    if w_cand.shape != (HIDDEN, CAND_DIM):
        raise ValueError(f"w_cand 形状非法: {w_cand.shape}")
    if group_bias.shape != (GROUPS, HIDDEN):
        raise ValueError(f"group_bias 形状非法: {group_bias.shape}")
    if b1.shape != (HIDDEN,) or w2.shape != (HIDDEN,):
        raise ValueError(f"b1/w2 形状非法: {b1.shape} / {w2.shape}")
    return {
        "w_state": w_state,
        "w_cand": w_cand,
        "group_bias": group_bias,
        "b1": b1,
        "w2": w2,
        "b2": b2,
    }


def unfuse_standardization(
    fused: dict,
    stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    out_scale: float,
) -> dict:
    s_mean, s_std, c_mean, c_std = stats
    w_state_std = fused["w_state"] * s_std[None, :]
    w_cand_std = fused["w_cand"] * c_std[None, :]
    b1_std = fused["b1"] + fused["w_state"] @ s_mean + fused["w_cand"] @ c_mean
    return {
        "w_state": w_state_std.astype(np.float64).copy(),
        "w_cand": w_cand_std.astype(np.float64).copy(),
        "group_bias": fused["group_bias"].astype(np.float64).copy(),
        "b1": b1_std.astype(np.float64).copy(),
        "w2": (fused["w2"] / out_scale).astype(np.float64).copy(),
        "b2": np.array([float(fused["b2"]) / out_scale], dtype=np.float64),
    }


def load_rlsamp(path: Path) -> dict:
    buf = path.read_bytes()
    if len(buf) < HEADER_SIZE:
        raise ValueError(f".rlsamp 文件过短 ({len(buf)} < {HEADER_SIZE}): {path}")
    magic, version, state_dim, cand_dim, temp_f32, n_games, n_decs, n_rows = struct.unpack_from(
        HEADER_FMT, buf, 0
    )
    if magic != RLSAMP_MAGIC or version != RLSAMP_VERSION:
        raise ValueError(f".rlsamp 头不匹配: magic={magic!r}, version={version}")
    if state_dim != STATE_DIM or cand_dim != CAND_DIM:
        raise ValueError(f".rlsamp 维度不匹配: ({state_dim}, {cand_dim}) vs ({STATE_DIM}, {CAND_DIM})")

    expected = (
        HEADER_SIZE
        + n_games * GAME_DTYPE.itemsize
        + n_decs * DEC_DTYPE.itemsize
        + n_rows * CAND_DTYPE.itemsize
    )
    if len(buf) != expected:
        raise ValueError(f".rlsamp 字节数不匹配: 实得 {len(buf)}, 期望 {expected}")

    off = HEADER_SIZE
    games = np.frombuffer(buf, dtype=GAME_DTYPE, count=n_games, offset=off).copy()
    off += n_games * GAME_DTYPE.itemsize
    decs = np.frombuffer(buf, dtype=DEC_DTYPE, count=n_decs, offset=off).copy()
    off += n_decs * DEC_DTYPE.itemsize
    cands = np.frombuffer(buf, dtype=CAND_DTYPE, count=n_rows, offset=off).copy()
    return {"temp": float(temp_f32), "games": games, "decs": decs, "cands": cands}


def _log_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def exact_bon_k(scores: np.ndarray, k: int) -> float:
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    m = len(arr)
    if m == 0:
        return 0.0
    k_eff = max(1, min(int(k), m))
    if k_eff == 1:
        return float(np.mean(arr))
    log_denom = _log_binom(m, k_eff)
    total = 0.0
    for j in range(k_eff - 1, m):
        w = math.exp(_log_binom(j, k_eff - 1) - log_denom)
        total += w * float(arr[j])
    return total


def pkpo_max_k_loo_advantages(scores: Sequence[float] | np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if m < 2:
        return np.zeros(m, dtype=np.float64)
    k_eff = max(1, min(int(k), m - 1))
    order = np.argsort(arr, kind="mergesort")
    r_sorted = arr[order]

    if k_eff == 1:
        total = float(np.sum(r_sorted))
        e_in = r_sorted
        e_out = (total - r_sorted) / float(m - 1)
        adv_sorted = e_in - e_out
    else:
        log_denom_in = _log_binom(m - 1, k_eff - 1)
        log_denom_out = _log_binom(m - 1, k_eff)
        w_self = np.zeros(m, dtype=np.float64)
        w_gt_in = np.zeros(m, dtype=np.float64)
        for j in range(k_eff - 1, m):
            w_self[j] = math.exp(_log_binom(j, k_eff - 1) - log_denom_in)
            w_gt_in[j] = math.exp(_log_binom(j - 1, k_eff - 2) - log_denom_in)
        suffix_in = np.zeros(m + 1, dtype=np.float64)
        suffix_in[:m] = np.cumsum((w_gt_in * r_sorted)[::-1])[::-1]
        e_in = w_self * r_sorted + suffix_in[1:]

        w_lt_out = np.zeros(m, dtype=np.float64)
        w_gt_out = np.zeros(m, dtype=np.float64)
        for j in range(k_eff - 1, m):
            w_lt_out[j] = math.exp(_log_binom(j, k_eff - 1) - log_denom_out)
        for j in range(k_eff, m):
            w_gt_out[j] = math.exp(_log_binom(j - 1, k_eff - 1) - log_denom_out)
        prefix_out = np.zeros(m + 1, dtype=np.float64)
        prefix_out[1:] = np.cumsum(w_lt_out * r_sorted)
        suffix_out = np.zeros(m + 1, dtype=np.float64)
        suffix_out[:m] = np.cumsum((w_gt_out * r_sorted)[::-1])[::-1]
        e_out = prefix_out[:m] + suffix_out[1:]

        adv_sorted = float(k_eff) * (e_in - e_out)

    i = 0
    while i < m:
        j = i + 1
        while j < m and r_sorted[j] == r_sorted[i]:
            j += 1
        if j - i > 1:
            adv_sorted[i:j] = float(np.mean(adv_sorted[i:j]))
        i = j

    adv = np.empty(m, dtype=np.float64)
    adv[order] = adv_sorted
    return adv


def _segmented_log_softmax(
    logits: np.ndarray, starts: np.ndarray, dec_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    max_per_dec = np.maximum.reduceat(logits, starts)
    shifted = np.clip(logits - max_per_dec[dec_ids], -60.0, 60.0)
    exps = np.exp(shifted)
    sum_per_dec = np.add.reduceat(exps, starts)
    log_z = np.log(sum_per_dec)
    log_q = shifted - log_z[dec_ids]
    q = exps / sum_per_dec[dec_ids]
    return log_q, q


def pack_rl_batch(
    deck_samples: list[tuple[str, dict]],
    k_val: int,
    ref_fused: dict,
    temp: float,
    stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict]:
    n_decks = len(deck_samples)
    states_parts, cands_parts, groups_parts, hb_parts = [], [], [], []
    starts_parts, counts_parts, chosen_row_parts = [], [], []
    beh_logp_parts, adv_parts, dec_weight_parts = [], [], []
    deck_metrics: dict[str, dict] = {}
    row_offset = 0

    for deck_name, samp in deck_samples:
        games = samp["games"]
        decs = samp["decs"]
        cands = samp["cands"]
        n_decs = len(decs)
        n_rows = len(cands)
        if n_decs == 0 or n_rows == 0:
            raise ValueError(f"卡组 {deck_name} 未采样到有效普通决策")

        scores = games["score"].astype(np.float64)
        raw_adv = pkpo_max_k_loo_advantages(scores, k_val)
        norm_adv = raw_adv / (float(np.std(raw_adv)) + 1e-8)

        counts = decs["n_cands"].astype(np.int64)
        starts = decs["row_start"].astype(np.int64) + row_offset
        chosen_row = starts + decs["chosen_local"].astype(np.int64)
        dec_game_idx = decs["game_idx"].astype(np.int64)
        row_states = np.repeat(decs["state"].astype(np.float64), counts, axis=0)

        states_parts.append(row_states)
        cands_parts.append(cands["cand"].astype(np.float64))
        groups_parts.append(cands["group"].astype(np.int64))
        hb_parts.append(cands["hand_base"].astype(np.float64))
        starts_parts.append(starts)
        counts_parts.append(counts)
        chosen_row_parts.append(chosen_row)
        beh_logp_parts.append(decs["beh_logp"].astype(np.float64))
        adv_parts.append(norm_adv[dec_game_idx])
        dec_weight_parts.append(np.full(n_decs, 1.0 / (n_decks * n_decs), dtype=np.float64))

        deck_metrics[deck_name] = {
            "games": int(len(games)),
            "decisions": int(n_decs),
            "all_win_rate": float(np.mean(games["all_win"].astype(np.float64))),
            "mean": float(np.mean(scores)),
            "p50": float(np.percentile(scores, 50)),
            "p90": float(np.percentile(scores, 90)),
            "p95": float(np.percentile(scores, 95)),
            "bon_k": exact_bon_k(scores, k_val),
            "bon_20": exact_bon_k(scores, 20),
            "pt_mean": float(np.mean(games["pt"].astype(np.float64))),
        }
        row_offset += n_rows

    states_raw = np.concatenate(states_parts, axis=0)
    cands_raw = np.concatenate(cands_parts, axis=0)
    groups = np.concatenate(groups_parts, axis=0)
    hand_base = np.concatenate(hb_parts, axis=0)
    starts = np.concatenate(starts_parts, axis=0)
    counts = np.concatenate(counts_parts, axis=0)
    n_dec = len(starts)
    dec_ids = np.repeat(np.arange(n_dec, dtype=np.int64), counts)
    chosen_row = np.concatenate(chosen_row_parts, axis=0)
    beh_logp = np.concatenate(beh_logp_parts, axis=0)
    adv = np.concatenate(adv_parts, axis=0)
    dec_weights = np.concatenate(dec_weight_parts, axis=0)

    if stats is None:
        s_mean = np.mean(states_raw, axis=0)
        s_std = np.std(states_raw, axis=0)
        s_std = np.where(s_std > 1e-5, s_std, 1.0)
        c_mean = np.mean(cands_raw, axis=0)
        c_std = np.std(cands_raw, axis=0)
        c_std = np.where(c_std > 1e-5, c_std, 1.0)
        stats = (s_mean, s_std, c_mean, c_std)

    s_mean, s_std, c_mean, c_std = stats
    S = (states_raw - s_mean[None, :]) / s_std[None, :]
    C = (cands_raw - c_mean[None, :]) / c_std[None, :]

    ref_res = predict_residuals_flat(states_raw, cands_raw, groups, ref_fused)
    ref_logits = (hand_base + ref_res) / temp
    log_q_ref, _ = _segmented_log_softmax(ref_logits, starts, dec_ids)

    batch = {
        "n_dec": n_dec,
        "total_rows": len(groups),
        "S": S,
        "C": C,
        "G": groups,
        "hand_base": hand_base,
        "starts": starts,
        "counts": counts,
        "dec_ids": dec_ids,
        "chosen_row": chosen_row,
        "beh_logp": beh_logp,
        "adv": adv,
        "dec_weights": dec_weights,
        "log_q_ref": log_q_ref,
        "ref_scores": hand_base + ref_res,
    }
    return batch, stats, deck_metrics


def ppo_kl_loss_and_grads(
    params: dict,
    ref_params: dict,
    batch: dict,
    temp: float,
    out_scale: float,
    clip_eps: float,
    beta_kl: float,
    l2_anchor: float,
) -> tuple[float, dict, dict]:
    S, C, G = batch["S"], batch["C"], batch["G"]
    hb = batch["hand_base"]
    starts, dec_ids = batch["starts"], batch["dec_ids"]
    chosen_row, beh_logp = batch["chosen_row"], batch["beh_logp"]
    adv, dec_w, log_q_ref = batch["adv"], batch["dec_weights"], batch["log_q_ref"]

    pre = (
        params["b1"][None, :]
        + S @ params["w_state"].T
        + C @ params["w_cand"].T
        + params["group_bias"][G]
    )
    mask = pre > 0.0
    h = np.where(mask, pre, 0.0)
    raw_res = h @ params["w2"] + float(params["b2"][0])
    res_unclipped = raw_res * out_scale
    in_range = (res_unclipped > -RESIDUAL_CLAMP) & (res_unclipped < RESIDUAL_CLAMP)
    res = np.clip(res_unclipped, -RESIDUAL_CLAMP, RESIDUAL_CLAMP)

    logits = (hb + res) / temp
    log_q, q = _segmented_log_softmax(logits, starts, dec_ids)

    log_ratio = np.clip(log_q[chosen_row] - beh_logp, -20.0, 20.0)
    ratio = np.exp(log_ratio)
    ratio_clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * adv
    surr2 = ratio_clipped * adv
    ppo_loss = float(-np.sum(dec_w * np.minimum(surr1, surr2)))

    active = np.where(adv >= 0.0, ratio <= (1.0 + clip_eps), ratio >= (1.0 - clip_eps))
    clip_frac = float(np.mean(~active))
    w_ppo_dec = np.where(active, -dec_w * ratio * adv, 0.0)

    d_logit_ppo = -w_ppo_dec[dec_ids] * q
    d_logit_ppo[chosen_row] += w_ppo_dec

    log_diff = log_q - log_q_ref
    kl_per_dec = np.add.reduceat(q * log_diff, starts)
    mean_kl = float(np.sum(dec_w * kl_per_dec))
    kl_loss = beta_kl * mean_kl
    d_logit_kl = (beta_kl * dec_w[dec_ids]) * q * (log_diff - kl_per_dec[dec_ids])

    d_logit = d_logit_ppo + d_logit_kl
    d_raw = np.where(in_range, d_logit * (out_scale / temp), 0.0)

    l2_loss = sum(0.5 * l2_anchor * float(np.sum((params[k] - ref_params[k]) ** 2)) for k in params)

    g_w2 = h.T @ d_raw + l2_anchor * (params["w2"] - ref_params["w2"])
    g_b2 = np.array([float(np.sum(d_raw))], dtype=np.float64) + l2_anchor * (params["b2"] - ref_params["b2"])
    d_pre = np.where(mask, d_raw[:, None] * params["w2"][None, :], 0.0)

    g_w_state = d_pre.T @ S + l2_anchor * (params["w_state"] - ref_params["w_state"])
    g_w_cand = d_pre.T @ C + l2_anchor * (params["w_cand"] - ref_params["w_cand"])
    g_b1 = np.sum(d_pre, axis=0) + l2_anchor * (params["b1"] - ref_params["b1"])
    g_gb = np.zeros_like(params["group_bias"])
    np.add.at(g_gb, G, d_pre)
    g_gb += l2_anchor * (params["group_bias"] - ref_params["group_bias"])

    grads = {
        "w_state": g_w_state,
        "w_cand": g_w_cand,
        "group_bias": g_gb,
        "b1": g_b1,
        "w2": g_w2,
        "b2": g_b2,
    }
    total_loss = ppo_loss + kl_loss + l2_loss

    cur_scores = hb + res
    ref_scores = batch["ref_scores"]
    n_dec = batch["n_dec"]
    counts = batch["counts"]
    agree = 0
    for i in range(n_dec):
        st = int(starts[i])
        ed = st + int(counts[i])
        if int(np.argmax(cur_scores[st:ed])) == int(np.argmax(ref_scores[st:ed])):
            agree += 1

    info = {
        "total_loss": total_loss,
        "ppo_loss": ppo_loss,
        "kl_loss": kl_loss,
        "mean_kl": mean_kl,
        "clip_frac": clip_frac,
        "top1_agree_ref": agree / max(n_dec, 1),
        "res_abs_p99": float(np.percentile(np.abs(res), 99)),
        "res_max_abs": float(np.max(np.abs(res))),
    }
    return total_loss, grads, info


def clip_grad_norm(grads: dict, max_norm: float) -> float:
    norm = math.sqrt(sum(float(np.sum(v * v)) for v in grads.values()))
    if max_norm > 0.0 and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for k in grads:
            grads[k] = grads[k] * scale
    return norm


def run_rust_sampler(
    sampler_exe: Path,
    repo_root: Path,
    deck: str,
    games: int,
    seed: int,
    temp: float,
    policy_path: Path,
    out_path: Path,
) -> str:
    cmd = [
        str(sampler_exe),
        "--deck",
        deck,
        "--games",
        str(games),
        "--seed",
        str(seed),
        "--temp",
        f"{temp:.6g}",
        "--policy",
        str(policy_path),
        "--out",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd, cwd=str(repo_root), capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"rl_sample 失败 (rc={proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr[:2000]}"
        )
    return proc.stdout.strip()


def resolve_k_schedule(target_k: int, iters: int, pure_high_k: bool, custom: str | None) -> list[int]:
    if custom:
        vals = [int(x.strip()) for x in custom.split(",") if x.strip()]
        if len(vals) != iters or any(v < 1 for v in vals):
            raise ValueError(f"--k-schedule 非法（期望长度 {iters} 且全 >= 1）")
        return vals
    if pure_high_k or target_k <= 1 or iters <= 1:
        return [max(1, target_k)] * iters
    warmup = min(2, max(0, iters - 2))
    hold = min(3, max(1, iters // 4))
    ramp = max(1, iters - warmup - hold)
    sched = []
    for t in range(iters):
        if t < warmup:
            sched.append(1)
        elif t >= warmup + ramp:
            sched.append(target_k)
        else:
            frac = (t - warmup + 1) / ramp
            sched.append(max(1, int(round(1 + (target_k - 1) * frac))))
    return sched


def main() -> None:
    p = argparse.ArgumentParser(description="UAF 纯高 K PKPO (max@K LOO) + PPO-Clip 训练脚本")
    p.add_argument("--target-k", type=int, default=16)
    p.add_argument("--pure-high-k", action="store_true", help="无低-K 预热，全程恒定 target-k（Matsuri 终版范式）")
    p.add_argument("--k-schedule", type=str, default=None)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--games", type=int, default=512, help="每轮每卡组采样局数")
    p.add_argument("--seed", type=int, default=40_000_000)
    p.add_argument("--temp", type=float, default=50.0, help="Softmax 探索温度（Matsuri 终版 50）")
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--beta-kl", type=float, default=0.005, help="反向 KL 锚定权重（Matsuri 终版 0.005）")
    p.add_argument("--l2-anchor", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--decks", type=str, default="21101,21011,21110,20111")
    p.add_argument("--init-policy", type=Path, required=True, help="热启与 KL 锚定权重（推荐低方差均值头）")
    p.add_argument("--sampler-exe", type=Path, default=Path("target/release/rl_sample.exe"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None, help="可选：额外导出最终权重到指定路径（如 data/distilled_apex.toml）")
    args = p.parse_args()

    repo_root = Path.cwd().resolve()
    sampler_exe = args.sampler_exe if args.sampler_exe.is_absolute() else (repo_root / args.sampler_exe)
    init_path = args.init_policy if args.init_policy.is_absolute() else (repo_root / args.init_policy)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (repo_root / args.out_dir)

    if not sampler_exe.exists():
        sys.exit(f"ERROR: 找不到 {sampler_exe}（请先 cargo build -p uaf-tools --release --offline）")
    if not init_path.exists():
        sys.exit(f"ERROR: 找不到初始权重 {init_path}")

    deck_names = [d.strip() for d in args.decks.split(",") if d.strip()]
    for d in deck_names:
        if d not in VALID_DECKS:
            sys.exit(f"ERROR: 未知卡组预设 {d!r}（可选: {VALID_DECKS}）")

    k_schedule = resolve_k_schedule(args.target_k, args.iters, args.pure_high_k, args.k_schedule)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_samples"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ref_fused = load_v4_toml(init_path)
    out_scale = float(args.temp)
    current_policy_path = init_path

    stats = None
    params = None
    ref_params = None
    m_state: dict[str, np.ndarray] = {}
    v_state: dict[str, np.ndarray] = {}
    adam_step = 0
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    total_steps = args.iters * args.ppo_epochs

    history = []
    t0_all = time.time()
    print(
        f"Start UAF PKPO training: target_k={args.target_k}, iters={args.iters}, "
        f"games/deck={args.games}, decks={deck_names}, temp={args.temp:g}, "
        f"beta_kl={args.beta_kl:g}, lr={args.lr:g}",
        flush=True,
    )
    print(f"  k_schedule = {k_schedule}", flush=True)

    for it in range(1, args.iters + 1):
        t0_it = time.time()
        k_val = k_schedule[it - 1]
        deck_samples = []
        for d_idx, deck_name in enumerate(deck_names):
            iter_seed = args.seed + (it - 1) * 100_000 + d_idx * 10_000
            samp_path = tmp_dir / f"cur_{deck_name}.rlsamp"
            run_rust_sampler(
                sampler_exe=sampler_exe,
                repo_root=repo_root,
                deck=deck_name,
                games=args.games,
                seed=iter_seed,
                temp=args.temp,
                policy_path=current_policy_path,
                out_path=samp_path,
            )
            deck_samples.append((deck_name, load_rlsamp(samp_path)))
            if samp_path.exists():
                samp_path.unlink()

        t_samp = time.time() - t0_it
        batch, stats, deck_metrics = pack_rl_batch(
            deck_samples, k_val=k_val, ref_fused=ref_fused, temp=args.temp, stats=stats
        )
        if params is None:
            ref_params = unfuse_standardization(ref_fused, stats, out_scale=out_scale)
            params = {k: v.copy() for k, v in ref_params.items()}
            m_state = {k: np.zeros_like(v) for k, v in params.items()}
            v_state = {k: np.zeros_like(v) for k, v in params.items()}

        assert ref_params is not None
        last_info: dict = {}
        last_gnorm = 0.0
        for _ in range(args.ppo_epochs):
            adam_step += 1
            _, grads, last_info = ppo_kl_loss_and_grads(
                params=params,
                ref_params=ref_params,
                batch=batch,
                temp=args.temp,
                out_scale=out_scale,
                clip_eps=args.clip_eps,
                beta_kl=args.beta_kl,
                l2_anchor=args.l2_anchor,
            )
            last_gnorm = clip_grad_norm(grads, args.max_grad_norm)
            step_lr = args.lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * adam_step / total_steps)))
            bc1 = 1.0 - beta1**adam_step
            bc2 = 1.0 - beta2**adam_step
            for k in params:
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * grads[k]
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (grads[k] * grads[k])
                params[k] -= step_lr * (m_state[k] / bc1) / (np.sqrt(v_state[k] / bc2) + adam_eps)

        fused_now = fuse_standardization(params, *stats, out_scale=out_scale)
        for key in ("w_state", "w_cand", "group_bias", "b1", "w2"):
            if not np.all(np.isfinite(fused_now[key])):
                sys.exit(f"ERROR: iter {it} 权重 {key} 出现 NaN/Inf")
        if not math.isfinite(fused_now["b2"]):
            sys.exit(f"ERROR: iter {it} b2 出现 NaN/Inf")

        header = (
            f"# UAF PKPO max@K LOO 冲顶权重 v{VERSION}（由 scripts/train_peak_rollout.py 训练）\n"
            f"# target_k={args.target_k}, iter={it}/{args.iters}, temp={args.temp:g}, "
            f"beta_kl={args.beta_kl:g}, kl={last_info['mean_kl']:.4f}, agree_ref={last_info['top1_agree_ref']*100:.2f}%\n"
        )
        iter_toml = out_dir / f"iter_{it:02d}.toml"
        iter_toml.write_text(format_toml(fused_now, header=header), encoding="utf-8", newline="\n")
        current_policy_path = iter_toml

        macro_mean = float(np.mean([m["mean"] for m in deck_metrics.values()]))
        macro_p90 = float(np.mean([m["p90"] for m in deck_metrics.values()]))
        macro_p95 = float(np.mean([m["p95"] for m in deck_metrics.values()]))
        macro_bon20 = float(np.mean([m["bon_20"] for m in deck_metrics.values()]))
        macro_win = float(np.mean([m["all_win_rate"] for m in deck_metrics.values()])) * 100.0
        elapsed_it = time.time() - t0_it

        history.append(
            {
                "iter": it,
                "k": k_val,
                "sample_s": round(t_samp, 2),
                "total_s": round(elapsed_it, 2),
                "macro_mean": round(macro_mean, 1),
                "macro_p90": round(macro_p90, 1),
                "macro_p95": round(macro_p95, 1),
                "macro_bon20": round(macro_bon20, 1),
                "all_win_pct": round(macro_win, 2),
                "grad_norm": round(last_gnorm, 4),
                **{k: round(float(v), 6) for k, v in last_info.items()},
                "per_deck": deck_metrics,
            }
        )
        print(
            f"[iter {it:02d}/{args.iters:02d} K={k_val:2d}] "
            f"mean={macro_mean:7.1f} p90={macro_p90:7.1f} p95={macro_p95:7.1f} BoN20={macro_bon20:7.1f} "
            f"win={macro_win:5.1f}% | kl={last_info['mean_kl']:.4f} agree={last_info['top1_agree_ref']*100:5.1f}% "
            f"clip={last_info['clip_frac']*100:4.1f}% res99={last_info['res_abs_p99']:5.1f} "
            f"({t_samp:.1f}s/{elapsed_it:.1f}s)",
            flush=True,
        )

    final_text = current_policy_path.read_text(encoding="utf-8")
    final_toml = out_dir / "final.toml"
    final_toml.write_text(final_text, encoding="utf-8", newline="\n")
    if args.output is not None:
        out_p = args.output if args.output.is_absolute() else (repo_root / args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(final_text, encoding="utf-8", newline="\n")
        print(f"已同步导出最终权重至: {out_p}", flush=True)

    (out_dir / "history.json").write_text(
        json.dumps(
            {
                "config": {
                    "target_k": args.target_k,
                    "pure_high_k": args.pure_high_k,
                    "iters": args.iters,
                    "k_schedule": k_schedule,
                    "games_per_deck": args.games,
                    "seed": args.seed,
                    "temp": args.temp,
                    "ppo_epochs": args.ppo_epochs,
                    "clip_eps": args.clip_eps,
                    "beta_kl": args.beta_kl,
                    "l2_anchor": args.l2_anchor,
                    "lr": args.lr,
                    "decks": deck_names,
                    "init_policy": str(init_path),
                },
                "elapsed_s": round(time.time() - t0_all, 2),
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    if tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
    print(f"DONE in {time.time() - t0_all:.1f}s -> {final_toml}", flush=True)


if __name__ == "__main__":
    main()
