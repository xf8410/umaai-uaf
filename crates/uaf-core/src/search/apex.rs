//! APEX 指数效用（ADR-0013）：log-sum-exp 确定性等价（CE）、Delta 法标准误、Kish ESS 与 CRN 配对检验

use crate::config::ApexConfig;

/// 单局终局分对应的 APEX 指数效用值 $U(R) = \exp((R - R_{\text{ref}}) / T)$
///
/// 当 `apex.enabled == false` 时退化为恒等映射 $U(R) = R$。
#[must_use]
pub fn utility(score: f64, apex: &ApexConfig) -> f64 {
    if !apex.enabled {
        return score;
    }
    let z = ((score - apex.ref_score) / apex.temperature).clamp(-60.0, 60.0);
    z.exp()
}

/// 由一组终局分计算 APEX 确定性等价分（Certainty Equivalent，与原分数同量纲）
///
/// $$\text{CE} = R_{\text{ref}} + T \cdot \ln\left(\frac{1}{N}\sum_{i=1}^{N} \exp\left(\frac{R_i - R_{\text{ref}}}{T}\right)\right)$$
/// 使用 log-sum-exp 平移避免大分数溢出；`apex.enabled == false` 时退化为算术均值。
#[must_use]
pub fn certainty_equivalent(scores: &[f64], apex: &ApexConfig) -> f64 {
    if scores.is_empty() {
        return f64::NEG_INFINITY;
    }
    if !apex.enabled {
        return scores.iter().sum::<f64>() / scores.len() as f64;
    }
    let t = apex.temperature;
    let r_ref = apex.ref_score;
    let max_z = scores
        .iter()
        .map(|&r| (r - r_ref) / t)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = scores
        .iter()
        .map(|&r| (((r - r_ref) / t) - max_z).exp())
        .sum();
    r_ref + t * (max_z + (sum_exp / scores.len() as f64).ln())
}

/// APEX 确定性等价分（CE）的 Delta 法标准误（与 CE 同量纲，严格平移不变）
///
/// 对平移权重 $w_i = \exp((R_i - R_{\max})/T)$，$\text{SE}(\text{CE}) = T \cdot \frac{s_w}{\bar{w}\sqrt{N}}$。
/// 当分布右偏、少数高上限样本主导效用权重时，Delta 法 SE 自动放大，避免粗筛低估高上限动作的不确定性。
/// `apex.enabled == false` 时退化为算术均值标准误。
#[must_use]
pub fn ce_se(scores: &[f64], apex: &ApexConfig) -> f64 {
    if scores.len() < 2 {
        return 0.0;
    }
    let n = scores.len() as f64;
    if !apex.enabled {
        let mean = scores.iter().sum::<f64>() / n;
        let var = scores
            .iter()
            .map(|&s| {
                let d = s - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0);
        return (var / n).sqrt();
    }
    let t = apex.temperature;
    let max_r = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum_w = 0.0;
    let mut weights = Vec::with_capacity(scores.len());
    for &r in scores {
        let w = ((r - max_r) / t).clamp(-60.0, 0.0).exp();
        sum_w += w;
        weights.push(w);
    }
    let mean_w = sum_w / n;
    if mean_w <= 1e-18 {
        return 0.0;
    }
    let var_w = weights
        .iter()
        .map(|&w| {
            let d = w - mean_w;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    t * (var_w / n).sqrt() / mean_w
}

/// 粗筛乐观上界 `CE + ucb_z * SE_delta(CE)`（避免高上限高方差动作在低样本粗筛期被提前误杀）
#[must_use]
pub fn ce_ucb(scores: &[f64], apex: &ApexConfig, ucb_z: f64) -> f64 {
    let ce = certainty_equivalent(scores, apex);
    if scores.len() < 2 || ucb_z <= 0.0 || !ce.is_finite() {
        return ce;
    }
    ce + ucb_z * ce_se(scores, apex)
}

/// Kish 有效样本量 $\text{ESS} = (\sum w_i)^2 / \sum w_i^2 \in [1, N]$（监控 APEX 温度过低导致的权重塌缩）
///
/// `apex.enabled == false` 时恒等于样本数 `N`。
#[must_use]
pub fn kish_ess(scores: &[f64], apex: &ApexConfig) -> f64 {
    if scores.is_empty() {
        return 0.0;
    }
    if !apex.enabled {
        return scores.len() as f64;
    }
    let t = apex.temperature;
    let max_r = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    for &r in scores {
        let w = ((r - max_r) / t).clamp(-60.0, 0.0).exp();
        sum_w += w;
        sum_w2 += w * w;
    }
    if sum_w2 <= 1e-30 {
        return 0.0;
    }
    (sum_w * sum_w) / sum_w2
}

/// Kish 有效样本比例 $\text{ESS} / N \in [1/N, 1]$
#[must_use]
pub fn ess_ratio(scores: &[f64], apex: &ApexConfig) -> f64 {
    if scores.is_empty() {
        return 0.0;
    }
    (kish_ess(scores, apex) / scores.len() as f64).clamp(0.0, 1.0)
}

/// CRN 配对差值的单侧检验统计量 $z = \bar{d} / (s_d / \sqrt{n})$（`d_k = leader_u[k] - cand_u[k]`）
///
/// 样本数不足 2 或方差为 0 且均值非正时返回 `None`；当 `mean > 0` 且方差为 0（严格占优）时返回 `Some(f64::INFINITY)`。
#[must_use]
pub fn paired_z_stat(leader_u: &[f64], cand_u: &[f64]) -> Option<f64> {
    let n = leader_u.len().min(cand_u.len());
    if n < 2 {
        return None;
    }
    let mean = leader_u[..n]
        .iter()
        .zip(&cand_u[..n])
        .map(|(a, b)| a - b)
        .sum::<f64>()
        / n as f64;
    let var = leader_u[..n]
        .iter()
        .zip(&cand_u[..n])
        .map(|(a, b)| {
            let d = (a - b) - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1) as f64;
    if var <= 1e-18 {
        return (mean > 0.0).then_some(f64::INFINITY);
    }
    let se = (var / n as f64).sqrt();
    Some(mean / se)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apex_ce_prefers_higher_tail_at_equal_mean() {
        let apex = ApexConfig {
            enabled: true,
            temperature: 2500.0,
            ref_score: 35000.0,
            min_ess_ratio: 0.15,
        };
        let stable = [35000.0, 35000.0, 35000.0, 35000.0];
        let high_tail = [32000.0, 32000.0, 38000.0, 38000.0];
        let ce_stable = certainty_equivalent(&stable, &apex);
        let ce_tail = certainty_equivalent(&high_tail, &apex);
        assert!((ce_stable - 35000.0).abs() < 1e-9);
        assert!(
            ce_tail > ce_stable + 1000.0,
            "等均值下高上限分布应获得更高 APEX CE"
        );
    }

    #[test]
    fn apex_disabled_equals_arithmetic_mean() {
        let apex = ApexConfig {
            enabled: false,
            temperature: 2500.0,
            ref_score: 35000.0,
            min_ess_ratio: 0.15,
        };
        let scores = [30000.0, 35000.0, 40000.0];
        assert!((certainty_equivalent(&scores, &apex) - 35000.0).abs() < 1e-9);
        assert!((kish_ess(&scores, &apex) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn delta_ce_se_and_kish_ess_reflect_right_tail_skew() {
        let apex = ApexConfig {
            enabled: true,
            temperature: 1000.0,
            ref_score: 35000.0,
            min_ess_ratio: 0.15,
        };
        let mut skewed = vec![34000.0; 19];
        skewed.push(39000.0);

        // Delta 法 CE SE 应大于原始算术均值 SE，且对 ref_score 平移严格不变
        let raw_apex = ApexConfig {
            enabled: false,
            ..apex.clone()
        };
        let se_delta = ce_se(&skewed, &apex);
        let se_raw = ce_se(&skewed, &raw_apex);
        assert!(
            se_delta > se_raw * 2.0,
            "右偏分布下 Delta 法 SE({se_delta:.1}) 应显著大于算术均值 SE({se_raw:.1})"
        );
        let shifted = ApexConfig {
            ref_score: 99999.0,
            ..apex.clone()
        };
        assert!((se_delta - ce_se(&skewed, &shifted)).abs() < 1e-9);

        // 单极端值主导时 Kish ESS 显著低于样本数 N=20
        let ratio = ess_ratio(&skewed, &apex);
        assert!(
            ratio < 0.25,
            "单极端值主导时 ESS 比例应明显退化，实得 {ratio:.3}"
        );
    }

    #[test]
    fn log_sum_exp_handles_extreme_scores_without_overflow() {
        let apex = ApexConfig {
            enabled: true,
            temperature: 500.0,
            ref_score: 10000.0,
            min_ess_ratio: 0.15,
        };
        let scores = [900000.0, 901000.0];
        let ce = certainty_equivalent(&scores, &apex);
        assert!(ce.is_finite() && ce > 900500.0 && ce < 901000.0);
    }
}
