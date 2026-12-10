//! A flat picture of a set of activations: their two directions of largest variance.
//!
//! Principal components, computed from the prompts' own dot products (there are far fewer prompts than
//! dimensions), by power iteration.

/// Project `count` rows of `width` values onto their first two principal components.
///
/// Returns each row's two coordinates and the share of the variance each direction holds. Fewer than two
/// rows, or rows that are all the same, give zeros.
pub fn principal_plane(values: &[f32], count: usize, width: usize) -> (Vec<[f32; 2]>, [f32; 2]) {
    let mut points = vec![[0.0f32; 2]; count];
    let mut explained = [0.0f32; 2];
    if count < 2 || width == 0 {
        return (points, explained);
    }
    let mut mean = vec![0.0f64; width];
    for row in values.chunks_exact(width) {
        for (sum, value) in mean.iter_mut().zip(row) {
            *sum += f64::from(*value);
        }
    }
    for value in &mut mean {
        *value /= count as f64;
    }
    let centred: Vec<f64> = values
        .chunks_exact(width)
        .flat_map(|row| {
            row.iter()
                .zip(&mean)
                .map(|(value, mean)| f64::from(*value) - mean)
        })
        .collect();
    // gram[i][j] = row i . row j
    let mut gram = vec![0.0f64; count * count];
    for i in 0..count {
        let a = &centred[i * width..][..width];
        for j in i..count {
            let b = &centred[j * width..][..width];
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            gram[i * count + j] = dot;
            gram[j * count + i] = dot;
        }
    }
    let total: f64 = (0..count).map(|i| gram[i * count + i]).sum();
    if total <= 0.0 {
        return (points, explained);
    }
    for axis in 0..2 {
        // A fixed start that no real data is orthogonal to by construction of its irregular entries.
        let mut vector: Vec<f64> = (0..count)
            .map(|i| 1.0 + ((i * 2_654_435_761) % 1000) as f64 / 1000.0)
            .collect();
        let mut value = 0.0f64;
        for _ in 0..300 {
            let mut next = vec![0.0f64; count];
            for (i, out) in next.iter_mut().enumerate() {
                *out = gram[i * count..][..count]
                    .iter()
                    .zip(&vector)
                    .map(|(g, v)| g * v)
                    .sum();
            }
            let norm = next.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm <= total * 1e-12 {
                value = 0.0;
                break;
            }
            for v in &mut next {
                *v /= norm;
            }
            let moved: f64 = next.iter().zip(&vector).map(|(a, b)| (a - b).abs()).sum();
            vector = next;
            value = norm;
            if moved < 1e-10 {
                break;
            }
        }
        if value <= 0.0 {
            break;
        }
        let scale = value.sqrt();
        for (point, v) in points.iter_mut().zip(&vector) {
            point[axis] = (v * scale) as f32;
        }
        explained[axis] = (value / total) as f32;
        // Take this direction out before looking for the next.
        for i in 0..count {
            for j in 0..count {
                gram[i * count + j] -= value * vector[i] * vector[j];
            }
        }
    }
    (points, explained)
}

/// Flip the axes of `points` so that they agree with `previous` as far as a flip can: a component's sign
/// is arbitrary, and a picture that mirrors itself from one layer to the next cannot be followed.
pub fn align(points: &mut [[f32; 2]], previous: &[[f32; 2]]) {
    for axis in 0..2 {
        let agreement: f32 = points
            .iter()
            .zip(previous)
            .map(|(a, b)| a[axis] * b[axis])
            .sum();
        if agreement < 0.0 {
            for point in points.iter_mut() {
                point[axis] = -point[axis];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_clusters_separate_on_the_first_direction() {
        // Four rows in 3 dimensions: two near (10, 0, 0), two near (-10, 0, 0), a little spread on y.
        let values = [
            10.0, 1.0, 0.0, 10.0, -1.0, 0.0, -10.0, 1.0, 0.0, -10.0, -1.0, 0.0,
        ];
        let (points, explained) = principal_plane(&values, 4, 3);
        assert!(points[0][0] * points[1][0] > 0.0 && points[2][0] * points[3][0] > 0.0);
        assert!(points[0][0] * points[2][0] < 0.0);
        assert!((points[0][0].abs() - 10.0).abs() < 1e-3);
        assert!((points[0][1].abs() - 1.0).abs() < 1e-3);
        assert!((explained[0] - 400.0 / 404.0).abs() < 1e-4);
        assert!((explained[0] + explained[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn too_little_to_project_gives_zeros() {
        assert_eq!(principal_plane(&[1.0, 2.0], 1, 2).0, vec![[0.0, 0.0]]);
        let (points, explained) = principal_plane(&[1.0, 2.0, 1.0, 2.0], 2, 2);
        assert_eq!((points, explained), (vec![[0.0, 0.0]; 2], [0.0, 0.0]));
    }

    #[test]
    fn a_mirrored_picture_is_flipped_back() {
        let previous = [[1.0, 2.0], [-1.0, -2.0]];
        let mut points = [[-1.1, 2.1], [0.9, -2.2]];
        align(&mut points, &previous);
        assert_eq!(points, [[1.1, 2.1], [-0.9, -2.2]]);
    }
}
