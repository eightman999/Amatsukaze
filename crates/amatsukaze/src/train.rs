//! Deterministic topic-balanced binary relevance fitting. Split access is
//! confined to the two pinned synthetic training and development sets.
use crate::{
    evaluation::{Cases, measure},
    models::Models,
    retrieval::{self, FEATURES, Head, Row},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

fn solve(a: &mut [[f64; 18]; 17]) -> Result<[f64; 17]> {
    for i in 0..17 {
        let pivot = (i..17)
            .max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))
            .unwrap();
        a.swap(i, pivot);
        let denom = a[i][i];
        ensure!(denom.abs() > 1e-11, "singular covariance");
        for v in &mut a[i][i..] {
            *v /= denom;
        }
        let row = a[i];
        for (j, other) in a.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let factor = other[i];
            for (dst, src) in other[i..].iter_mut().zip(&row[i..]) {
                *dst -= factor * src;
            }
        }
    }
    Ok(std::array::from_fn(|i| a[i][17]))
}
fn fit(cases: &Cases) -> Result<Head> {
    let all = cases
        .rows
        .iter()
        .flat_map(|r| {
            r.matrix
                .iter()
                .enumerate()
                .map(|(i, x)| (x, f64::from(r.gold == Some(i))))
        })
        .collect::<Vec<_>>();
    let n = all.len() as f64;
    ensure!(n > 0., "empty training data");
    let mean: Row = std::array::from_fn(|j| all.iter().map(|(x, _)| x[j]).sum::<f64>() / n);
    let scale: Row = std::array::from_fn(|j| {
        (all.iter()
            .map(|(x, _)| (x[j] - mean[j]).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
            .max(0.03)
    });
    let mut weights = [0.; 17];
    for _ in 0..18 {
        let mut system = [[0.; 18]; 17];
        for &(x, y) in &all {
            let z: [f64; 17] = std::array::from_fn(|i| {
                if i == 16 {
                    1.
                } else {
                    (x[i] - mean[i]) / scale[i]
                }
            });
            let score = z.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
            let p = 1. / (1. + (-score).clamp(-35., 35.).exp());
            for i in 0..17 {
                for j in 0..17 {
                    system[i][j] += z[i] * p * (1. - p) * z[j];
                }
                system[i][17] += z[i] * (p - y);
            }
        }
        for i in 0..16 {
            system[i][i] += 2.;
            system[i][17] += 2. * weights[i];
        }
        let delta = solve(&mut system)?;
        for (w, d) in weights.iter_mut().zip(delta) {
            *w -= d;
        }
    }
    Ok(Head {
        features: FEATURES.map(String::from).into(),
        mean,
        scale,
        bias: weights[16],
        weights: std::array::from_fn(|i| weights[i]),
        guard: true,
        minimum: 0.,
        margin: 0.,
    })
}
pub fn reproduce(m: &mut Models, root: &Path) -> Result<Value> {
    let bundle = retrieval::heads()?;
    let train = Cases::load(m, root, "train")?;
    let dev = Cases::load(m, root, "dev")?;
    ensure!(
        train.digest == bundle.sha256["train"] && dev.digest == bundle.sha256["dev"],
        "input mismatch"
    );
    let mut candidate = fit(&train)?;
    let mut best = None;
    for s in [15, 25, 35, 45, 55, 65, 75, 85] {
        for gap in [2, 8, 15] {
            candidate.minimum = f64::from(s) / 100.;
            candidate.margin = f64::from(gap) / 100.;
            let r = measure(&candidate, &dev)?;
            let item = (std::cmp::Reverse(4 * r.wrong + r.miss), s, gap);
            best = Some(best.map_or(item, |prev| std::cmp::max(prev, item)));
        }
    }
    let (_, s, g) = best.expect("non-empty grid");
    candidate.minimum = f64::from(s) / 100.;
    candidate.margin = f64::from(g) / 100.;
    let dev_scores = measure(&candidate, &dev)?;
    let before = &bundle.arms["fusion"];
    let same = dev.rows.iter().all(|r| {
        let a = candidate.choose(&r.q, &dev.texts(), &r.matrix);
        let b = before.choose(&r.q, &dev.texts(), &r.matrix);
        matches!((a,b),(Ok(a),Ok(b)) if a.chosen==b.chosen)
    });
    let delta = candidate
        .weights
        .iter()
        .zip(before.weights)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    Ok(
        json!({"head":candidate,"train_sha256":train.digest,"dev_sha256":dev.digest,
        "n_pairs":train.rows.len()*train.statements.len(),"dev":dev_scores,"same_dev_choices":same,
        "max_abs_coefficient_delta":delta}),
    )
}
