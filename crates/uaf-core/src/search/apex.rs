//! APEX 指数效用（ADR-0013）：log-sum-exp 数值稳定确定性等价（CE）与 CRN 配对显著性检验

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

/// 粗筛乐观上界 `CE + ucb_z * SE`（避免高上限高方差动作在低样本粗筛期被提前误杀）
#[must_use]
pub fn ce_ucb(scores: &[f64], apex: &ApexConfig, ucb_z: f64) -> f64 {
    let ce = certainty_equivalent(scores, apex);
    if scores.len() < 2 || ucb_z <= 0.0 || !ce.is_finite() {
        return ce;
    }
    let n = scores.len() as f64;
    let mean = scores.iter().sum::<f64>() / n;
    let var = scores
        .iter()
        .map(|&s| {
            let d = s - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    let se = (var / n).sqrt();
    ce + ucb_z * se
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
            ref_score: 45000.0,
        };
        let stable = [45000.0, 45000.0, 45000.0, 45000.0];
        let high_tail = [42000.0, 42000.0, 48000.0, 48000.0];
        let ce_stable = certainty_equivalent(&stable, &apex);
        let ce_tail = certainty_equivalent(&high_tail, &apex);
        assert!((ce_stable - 45000.0).abs() < 1e-9);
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
            ref_score: 45000.0,
        };
        let scores = [40000.0, 45000.0, 50000.0];
        assert!((certainty_equivalent(&scores, &apex) - 45000.0).abs() < 1e-9);
    }

    #[test]
    fn log_sum_exp_handles_extreme_scores_without_overflow() {
        let apex = ApexConfig {
            enabled: true,
            temperature: 500.0,
            ref_score: 10000.0,
        };
        let scores = [900000.0, 901000.0];
        let ce = certainty_equivalent(&scores, &apex);
        assert!(ce.is_finite() && ce > 900500.0 && ce < 901000.0);
    }
}
