//! Linear probes: is a property readable from an activation by a straight line?
//!
//! Given one activation per prompt and a label per prompt (two labels), fit a linear classifier and say how
//! often it is right on prompts it was not fitted on. The classifier is ridge regression onto -1 and +1,
//! solved through the prompts' own dot products: there are far fewer prompts than dimensions.
//!
//! A probe that works shows the property is there to be read, not that the model reads it.

/// A fitted probe: `score(x) = weights . (x - mean) + bias`, positive for the second label.
#[derive(Debug, Clone)]
pub struct Probe {
    pub weights: Vec<f32>,
    pub mean: Vec<f32>,
    pub bias: f32,
}

impl Probe {
    pub fn score(&self, x: &[f32]) -> f32 {
        let dot: f64 = self
            .weights
            .iter()
            .zip(x.iter().zip(&self.mean))
            .map(|(w, (x, mean))| f64::from(*w) * (f64::from(*x) - f64::from(*mean)))
            .sum();
        dot as f32 + self.bias
    }
}

/// Solve `a x = b` for a symmetric positive definite `a` (`n x n`, row major), by Cholesky.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for j in 0..n {
        let mut diagonal = a[j * n + j];
        for k in 0..j {
            diagonal -= a[j * n + k] * a[j * n + k];
        }
        if diagonal <= 0.0 {
            return None;
        }
        let diagonal = diagonal.sqrt();
        a[j * n + j] = diagonal;
        for i in j + 1..n {
            let mut value = a[i * n + j];
            for k in 0..j {
                value -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = value / diagonal;
        }
    }
    for i in 0..n {
        for k in 0..i {
            b[i] -= a[i * n + k] * b[k];
        }
        b[i] /= a[i * n + i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            b[i] -= a[k * n + i] * b[k];
        }
        b[i] /= a[i * n + i];
    }
    Some(b)
}

/// Fit a probe on the rows named by `train`. `labels[i]` is true for the second label.
fn fit_on(rows: &[f32], width: usize, labels: &[bool], train: &[usize]) -> Probe {
    let n = train.len();
    let mut mean = vec![0.0f64; width];
    for index in train {
        for (sum, value) in mean.iter_mut().zip(&rows[index * width..][..width]) {
            *sum += f64::from(*value);
        }
    }
    for value in &mut mean {
        *value /= n as f64;
    }
    let centred: Vec<f64> = train
        .iter()
        .flat_map(|index| {
            rows[index * width..][..width]
                .iter()
                .zip(&mean)
                .map(|(value, mean)| f64::from(*value) - mean)
        })
        .collect();
    let mut gram = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let dot: f64 = centred[i * width..][..width]
                .iter()
                .zip(&centred[j * width..][..width])
                .map(|(x, y)| x * y)
                .sum();
            gram[i * n + j] = dot;
            gram[j * n + i] = dot;
        }
    }
    let targets: Vec<f64> = train
        .iter()
        .map(|index| if labels[*index] { 1.0 } else { -1.0 })
        .collect();
    let bias = targets.iter().sum::<f64>() / n as f64;
    // The ridge: a tenth of a prompt's typical squared size, so the fit does not chase single prompts.
    let ridge = 0.1 * (0..n).map(|i| gram[i * n + i]).sum::<f64>() / n as f64 + 1e-9;
    for i in 0..n {
        gram[i * n + i] += ridge;
    }
    let centred_targets: Vec<f64> = targets.iter().map(|target| target - bias).collect();
    let dual = solve(gram, centred_targets, n).unwrap_or_else(|| vec![0.0; n]);
    let mut weights = vec![0.0f64; width];
    for (row, coefficient) in centred.chunks_exact(width).zip(&dual) {
        for (weight, value) in weights.iter_mut().zip(row) {
            *weight += coefficient * value;
        }
    }
    Probe {
        weights: weights.into_iter().map(|weight| weight as f32).collect(),
        mean: mean.into_iter().map(|value| value as f32).collect(),
        bias: bias as f32,
    }
}

/// Fit a probe on every row.
pub fn fit(rows: &[f32], width: usize, labels: &[bool]) -> Probe {
    fit_on(rows, width, labels, &(0..labels.len()).collect::<Vec<_>>())
}

/// How many folds a set of labels allows: up to 5, and no more than the rarer label has prompts.
pub fn folds(labels: &[bool]) -> usize {
    let second = labels.iter().filter(|label| **label).count();
    second.min(labels.len() - second).min(5)
}

/// The share of prompts a probe gets right when it was fitted without them: every prompt is held out
/// once, in `folds` groups that each hold both labels in proportion.
pub fn held_out_accuracy(rows: &[f32], width: usize, labels: &[bool], folds: usize) -> f32 {
    // Deal each label's prompts round the folds in turn.
    let mut fold_of = vec![0usize; labels.len()];
    let mut dealt = [0usize; 2];
    for (index, label) in labels.iter().enumerate() {
        fold_of[index] = dealt[usize::from(*label)] % folds;
        dealt[usize::from(*label)] += 1;
    }
    let mut right = 0usize;
    for fold in 0..folds {
        let train: Vec<usize> = (0..labels.len())
            .filter(|index| fold_of[*index] != fold)
            .collect();
        let probe = fit_on(rows, width, labels, &train);
        for index in (0..labels.len()).filter(|index| fold_of[*index] == fold) {
            if (probe.score(&rows[index * width..][..width]) > 0.0) == labels[index] {
                right += 1;
            }
        }
    }
    right as f32 / labels.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows in 4 dimensions: the label is the sign of dimension 2, the rest is noise from a fixed sequence.
    fn data(count: usize, signal: f32) -> (Vec<f32>, Vec<bool>) {
        let mut seed = 12345u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for index in 0..count {
            let label = index % 2 == 1;
            labels.push(label);
            for dim in 0..4 {
                let lean = if dim == 2 {
                    if label {
                        signal
                    } else {
                        -signal
                    }
                } else {
                    0.0
                };
                rows.push(5.0 + lean + noise());
            }
        }
        (rows, labels)
    }

    #[test]
    fn a_property_that_is_there_is_found() {
        let (rows, labels) = data(40, 2.0);
        assert_eq!(folds(&labels), 5);
        assert_eq!(held_out_accuracy(&rows, 4, &labels, 5), 1.0);
        let probe = fit(&rows, 4, &labels);
        // The weight is on the dimension that carries the label.
        let heaviest =
            (0..4).max_by(|a, b| probe.weights[*a].abs().total_cmp(&probe.weights[*b].abs()));
        assert_eq!(heaviest, Some(2));
        assert!(probe.score(&[5.0, 5.0, 7.0, 5.0]) > 0.5);
        assert!(probe.score(&[5.0, 5.0, 3.0, 5.0]) < -0.5);
    }

    #[test]
    fn a_property_that_is_not_there_is_a_coin_toss() {
        let (rows, labels) = data(200, 0.0);
        let accuracy = held_out_accuracy(&rows, 4, &labels, 5);
        assert!((0.35..0.65).contains(&accuracy), "accuracy {accuracy}");
    }

    #[test]
    fn folds_follow_the_rarer_label() {
        assert_eq!(folds(&[true, false, false, false, true, false]), 2);
        assert_eq!(folds(&[true, false, false]), 1);
        assert_eq!(folds(&[false, false]), 0);
    }

    #[test]
    fn the_solver_solves() {
        // [[4, 2], [2, 3]] x = [10, 8]  ->  x = [1.75, 1.5]
        let x = solve(vec![4.0, 2.0, 2.0, 3.0], vec![10.0, 8.0], 2).unwrap();
        assert!((x[0] - 1.75).abs() < 1e-12 && (x[1] - 1.5).abs() < 1e-12);
        assert!(solve(vec![1.0, 2.0, 2.0, 1.0], vec![1.0, 1.0], 2).is_none());
    }
}
