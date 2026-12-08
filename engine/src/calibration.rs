use crate::config::Modality;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Corpus-skew-invariant calibration model for a single modality group.
///
/// Unlike DigUp's live-corpus z-score (which shifts whenever a user adds one long book
/// or 50k photos), this calibrator anchors raw cosine similarities to:
/// 1. A fixed reference-background empirical CDF (ECDF) estimated off-line on a balanced
///    reference query-document background distribution, producing a corpus-invariant
///    tail z-score.
/// 2. A Platt logistic map `sigmoid(a * score + b)` and optional isotonic regression (PAVA)
///    table trained on held-out relevance judgments to yield calibrated relevance probabilities
///    in `[0, 1]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModalityCalibrator {
    /// Sorted raw cosines from the fixed reference background distribution.
    pub bg_sorted_cosines: Vec<f64>,
    pub bg_mean: f64,
    pub bg_std: f64,
    /// Platt logistic parameters applied to background-standardized score `z_ref`.
    pub platt_a: f64,
    pub platt_b: f64,
    /// Optional non-parametric isotonic knots `(x_z_ref, y_prob)` fitted via PAVA.
    pub isotonic_knots: Vec<(f64, f64)>,
}

impl Default for ModalityCalibrator {
    fn default() -> Self {
        // Principled EmbeddingGemma 2 cross-modal defaults (overwritten by `fit_*` on held-out qrels).
        Self {
            bg_sorted_cosines: Vec::new(),
            bg_mean: 0.18,
            bg_std: 0.08,
            platt_a: 1.35,
            platt_b: -3.2,
            isotonic_knots: Vec::new(),
        }
    }
}

impl ModalityCalibrator {
    /// Convert raw cosine into a corpus-invariant standardized score `z_ref`
    /// using the fixed reference background distribution (ECDF quantile -> normal inverse
    /// when background samples exist, else fixed reference mean/std).
    pub fn reference_z(&self, cosine: f64) -> f64 {
        if self.bg_sorted_cosines.len() >= 32 {
            // Empirical CDF rank with Laplace smoothing to stay finite in the extreme tail.
            let n = self.bg_sorted_cosines.len();
            let idx = self
                .bg_sorted_cosines
                .partition_point(|&x| x <= cosine);
            let u = ((idx as f64) + 0.5) / ((n as f64) + 1.0);
            let z_ecdf = normal_inv_cdf(u);
            // Smoothly extrapolate beyond the max background sample using the background std
            // so strong true positives keep strictly monotone resolution in the far tail.
            let max_bg = *self.bg_sorted_cosines.last().unwrap();
            if cosine > max_bg {
                z_ecdf + (cosine - max_bg) / self.bg_std.max(0.02)
            } else {
                z_ecdf
            }
        } else {
            (cosine - self.bg_mean) / self.bg_std.max(0.02)
        }
    }

    /// Map raw cosine to a calibrated relevance probability in `[0, 1]`.
    pub fn probability(&self, cosine: f64) -> f64 {
        let z = self.reference_z(cosine);
        if !self.isotonic_knots.is_empty() {
            return eval_isotonic(&self.isotonic_knots, z);
        }
        sigmoid(self.platt_a * z + self.platt_b)
    }

    /// Fit background distribution + Platt logistic calibration via IRLS (Newton-Raphson)
    /// on held-out `(cosine, is_relevant)` pairs and fixed background negative cosines.
    pub fn fit_platt(mut bg_cosines: Vec<f64>, labeled: &[(f64, bool)]) -> Self {
        bg_cosines.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let (bg_mean, bg_std) = mean_std(&bg_cosines);
        let mut cal = Self {
            bg_sorted_cosines: bg_cosines,
            bg_mean,
            bg_std: bg_std.max(0.02),
            platt_a: 1.35,
            platt_b: -3.2,
            isotonic_knots: Vec::new(),
        };
        if labeled.len() < 8 {
            return cal;
        }
        let xs: Vec<f64> = labeled.iter().map(|&(c, _)| cal.reference_z(c)).collect();
        // Platt target smoothing to prevent overfitting on small calibration sets.
        let n_pos = labeled.iter().filter(|x| x.1).count() as f64;
        let n_neg = (labeled.len() as f64) - n_pos;
        if n_pos == 0.0 || n_neg == 0.0 {
            return cal;
        }
        let t_pos = (n_pos + 1.0) / (n_pos + 2.0);
        let t_neg = 1.0 / (n_neg + 2.0);
        let ys: Vec<f64> = labeled
            .iter()
            .map(|&(_, rel)| if rel { t_pos } else { t_neg })
            .collect();

        let mut a = 1.0f64;
        let mut b = -2.0f64;
        let reg = 1e-3;
        for _ in 0..35 {
            let mut g_a = reg * a;
            let mut g_b = reg * b;
            let mut h_aa = reg;
            let mut h_ab = 0.0;
            let mut h_bb = reg;
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                let p = sigmoid(a * x + b);
                let d = p - y;
                let w = (p * (1.0 - p)).max(1e-9);
                g_a += d * x;
                g_b += d;
                h_aa += w * x * x;
                h_ab += w * x;
                h_bb += w;
            }
            let det = h_aa * h_bb - h_ab * h_ab;
            if det.abs() < 1e-12 {
                break;
            }
            let step_a = (h_bb * g_a - h_ab * g_b) / det;
            let step_b = (-h_ab * g_a + h_aa * g_b) / det;
            a = (a - step_a).clamp(0.05, 10.0);
            b = (b - step_b).clamp(-20.0, 20.0);
            if step_a.abs() + step_b.abs() < 1e-7 {
                break;
            }
        }
        cal.platt_a = a;
        cal.platt_b = b;
        cal
    }

    /// Fit non-parametric isotonic regression via Pool Adjacent Violators Algorithm (PAVA).
    pub fn fit_isotonic(mut bg_cosines: Vec<f64>, labeled: &[(f64, bool)]) -> Self {
        let mut cal = Self::fit_platt(
            {
                bg_cosines.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                bg_cosines
            },
            labeled,
        );
        if labeled.len() < 12 {
            return cal;
        }
        let mut pts: Vec<(f64, f64)> = labeled
            .iter()
            .map(|&(c, rel)| (cal.reference_z(c), if rel { 1.0 } else { 0.0 }))
            .collect();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        cal.isotonic_knots = pava_isotonic(&pts);
        cal
    }
}

/// Collection of per-modality calibrators serialized into `meta` (`calibration_json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossModalCalibration {
    pub groups: HashMap<String, ModalityCalibrator>,
    pub default_calibrator: ModalityCalibrator,
    /// Saturation constant for BM25F score mapping `bm25 / (bm25 + k_sat * sqrt(n_terms))`.
    pub bm25_k_sat: f64,
}

impl Default for CrossModalCalibration {
    fn default() -> Self {
        let mut groups = HashMap::new();
        // Distinct per-modality priors for EmbeddingGemma 2's cross-modal cosine geometry:
        // text-text sits higher than text-image and text-audio.
        groups.insert(
            "text".to_string(),
            ModalityCalibrator {
                bg_mean: 0.24,
                bg_std: 0.075,
                platt_a: 1.35,
                platt_b: -3.2,
                ..Default::default()
            },
        );
        groups.insert(
            "pdf_visual".to_string(),
            ModalityCalibrator {
                bg_mean: 0.16,
                bg_std: 0.065,
                platt_a: 1.40,
                platt_b: -3.1,
                ..Default::default()
            },
        );
        groups.insert(
            "visual".to_string(),
            ModalityCalibrator {
                bg_mean: 0.14,
                bg_std: 0.060,
                platt_a: 1.45,
                platt_b: -3.0,
                ..Default::default()
            },
        );
        groups.insert(
            "audio".to_string(),
            ModalityCalibrator {
                bg_mean: 0.12,
                bg_std: 0.055,
                platt_a: 1.45,
                platt_b: -2.9,
                ..Default::default()
            },
        );
        groups.insert(
            "code".to_string(),
            ModalityCalibrator {
                bg_mean: 0.21,
                bg_std: 0.075,
                platt_a: 1.35,
                platt_b: -3.1,
                ..Default::default()
            },
        );
        Self {
            groups,
            default_calibrator: ModalityCalibrator::default(),
            bm25_k_sat: 8.5,
        }
    }
}

impl CrossModalCalibration {
    pub fn calibrator_for(&self, modality: Modality) -> &ModalityCalibrator {
        self.groups
            .get(modality.calibration_group())
            .unwrap_or(&self.default_calibrator)
    }

    pub fn dense_probability(&self, modality: Modality, cosine: f64) -> (f64, f64) {
        let cal = self.calibrator_for(modality);
        (cal.reference_z(cosine), cal.probability(cosine))
    }

    /// Map raw BM25F score into `[0, 1]` using query-length-scaled rational saturation.
    pub fn bm25f_probability(&self, bm25f: f64, query_terms: usize) -> f64 {
        if bm25f <= 0.0 {
            return 0.0;
        }
        let scale = self.bm25_k_sat * (query_terms.max(1) as f64).sqrt();
        bm25f / (bm25f + scale)
    }
}

/// Pool Adjacent Violators Algorithm (PAVA) for monotone non-decreasing isotonic regression.
pub fn pava_isotonic(sorted_pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    struct Block {
        x_min: f64,
        x_max: f64,
        sum_y: f64,
        count: usize,
    }
    impl Block {
        fn avg(&self) -> f64 {
            self.sum_y / self.count as f64
        }
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(sorted_pts.len());
    for &(x, y) in sorted_pts {
        blocks.push(Block {
            x_min: x,
            x_max: x,
            sum_y: y,
            count: 1,
        });
        while blocks.len() >= 2 {
            let n = blocks.len();
            if blocks[n - 2].avg() > blocks[n - 1].avg() {
                let last = blocks.pop().unwrap();
                let prev = blocks.last_mut().unwrap();
                prev.x_max = last.x_max;
                prev.sum_y += last.sum_y;
                prev.count += last.count;
            } else {
                break;
            }
        }
    }
    blocks
        .into_iter()
        .map(|b| (0.5 * (b.x_min + b.x_max), b.avg().clamp(0.001, 0.999)))
        .collect()
}

fn eval_isotonic(knots: &[(f64, f64)], x: f64) -> f64 {
    if x <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots.len() - 1;
    if x >= knots[last].0 {
        return knots[last].1;
    }
    let idx = knots.partition_point(|&(kx, _)| kx < x);
    let (x0, y0) = knots[idx - 1];
    let (x1, y1) = knots[idx];
    let t = if (x1 - x0).abs() < 1e-12 {
        0.5
    } else {
        (x - x0) / (x1 - x0)
    };
    (y0 + t * (y1 - y0)).clamp(0.0, 1.0)
}

/// Compute Expected Calibration Error (ECE) over `n_bins` equal-width probability bins.
pub fn expected_calibration_error(preds: &[(f64, bool)], n_bins: usize) -> f64 {
    if preds.is_empty() || n_bins == 0 {
        return 0.0;
    }
    let mut bin_sum_p = vec![0.0f64; n_bins];
    let mut bin_sum_y = vec![0.0f64; n_bins];
    let mut bin_cnt = vec![0usize; n_bins];
    for &(p, rel) in preds {
        let clamped = p.clamp(0.0, 0.999_999);
        let b = (clamped * n_bins as f64) as usize;
        bin_sum_p[b] += p;
        bin_sum_y[b] += if rel { 1.0 } else { 0.0 };
        bin_cnt[b] += 1;
    }
    let total = preds.len() as f64;
    let mut ece = 0.0;
    for b in 0..n_bins {
        if bin_cnt[b] > 0 {
            let avg_p = bin_sum_p[b] / bin_cnt[b] as f64;
            let avg_y = bin_sum_y[b] / bin_cnt[b] as f64;
            ece += (bin_cnt[b] as f64 / total) * (avg_p - avg_y).abs();
        }
    }
    ece
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.18, 0.08);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// Acklam's rational approximation to the inverse standard normal CDF (accuracy ~1e-9).
pub fn normal_inv_cdf(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}
