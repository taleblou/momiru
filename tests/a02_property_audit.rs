// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

use momiru::tensor_light::{
    InternalOverlap, Layout, Shape, SignedSliceSpec, SignedTensorView, SliceSpec, Tensor,
    TensorError, TensorView,
};

#[test]
fn signed_overlap_classifier_never_misses_a_collision_small() {
    let mut checked = 0usize;
    for r in 1usize..=3 {
        let dim_options: Vec<Vec<usize>> = match r {
            1 => (1..=4).map(|a| vec![a]).collect(),
            2 => (1..=4)
                .flat_map(|a| (1..=4).map(move |b| vec![a, b]))
                .collect(),
            _ => (1..=3)
                .flat_map(|a| (1..=3).flat_map(move |b| (1..=3).map(move |c| vec![a, b, c])))
                .collect(),
        };
        let stride_range: Vec<isize> = (-3..=3).collect();
        for dims in &dim_options {
            if r == 1 {
                for &s0 in &stride_range {
                    let dims_arr = [dims[0]];
                    let strides_arr = [s0];
                    let origin = 20isize;
                    let capacity = 100usize;
                    let Ok(layout) = Layout::new(dims_arr, strides_arr, origin, capacity) else {
                        continue;
                    };
                    let mut seen = std::collections::HashSet::new();
                    let mut duplicate = false;
                    for i in 0..dims[0] {
                        let off = layout.checked_offset([i]).unwrap();
                        if !seen.insert(off) {
                            duplicate = true;
                        }
                    }
                    let overlap = layout.internal_overlap();
                    if duplicate {
                        assert_eq!(
                            overlap,
                            InternalOverlap::Definite,
                            "missed collision {dims_arr:?} {strides_arr:?}"
                        );
                    } else {
                        assert_eq!(
                            overlap,
                            InternalOverlap::None,
                            "false collision {dims_arr:?} {strides_arr:?}"
                        );
                    }
                    checked += 1;
                }
            } else if r == 2 {
                for &s0 in &[-2isize, -1, 0, 1, 2, 3] {
                    for &s1 in &[-2isize, -1, 0, 1, 2, 3] {
                        let dims_arr = [dims[0], dims[1]];
                        let strides_arr = [s0, s1];
                        let Ok(layout) = Layout::new(dims_arr, strides_arr, 30, 101) else {
                            continue;
                        };
                        let mut seen = std::collections::HashSet::new();
                        let mut duplicate = false;
                        for i in 0..dims[0] {
                            for j in 0..dims[1] {
                                let off = layout.checked_offset([i, j]).unwrap();
                                if !seen.insert(off) {
                                    duplicate = true;
                                }
                            }
                        }
                        let overlap = layout.internal_overlap();
                        if duplicate {
                            assert_eq!(
                                overlap,
                                InternalOverlap::Definite,
                                "missed collision {dims_arr:?} {strides_arr:?}"
                            );
                        } else {
                            assert_eq!(
                                overlap,
                                InternalOverlap::None,
                                "false collision {dims_arr:?} {strides_arr:?}"
                            );
                        }
                        checked += 1;
                    }
                }
            } else {
                for &s0 in &[-2isize, -1, 0, 1, 2] {
                    for &s1 in &[-2isize, -1, 0, 1, 2] {
                        for &s2 in &[-2isize, -1, 0, 1, 2] {
                            let dims_arr = [dims[0], dims[1], dims[2]];
                            let strides_arr = [s0, s1, s2];
                            let Ok(layout) = Layout::new(dims_arr, strides_arr, 40, 121) else {
                                continue;
                            };
                            let mut seen = std::collections::HashSet::new();
                            let mut duplicate = false;
                            for i in 0..dims[0] {
                                for j in 0..dims[1] {
                                    for k in 0..dims[2] {
                                        let off = layout.checked_offset([i, j, k]).unwrap();
                                        if !seen.insert(off) {
                                            duplicate = true;
                                        }
                                    }
                                }
                            }
                            let overlap = layout.internal_overlap();
                            if duplicate {
                                assert_eq!(
                                    overlap,
                                    InternalOverlap::Definite,
                                    "missed collision {dims_arr:?} {strides_arr:?}"
                                );
                            } else {
                                assert_ne!(
                                    overlap,
                                    InternalOverlap::Definite,
                                    "false definite {dims_arr:?} {strides_arr:?}"
                                );
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 1000);
}

#[test]
fn signed_slice_matches_reference_for_many_specs() {
    for dim in 0..=6usize {
        let data: Vec<f32> = (0..dim).map(|i| i as f32).collect();
        let Ok(view) = SignedTensorView::new([dim], [1], 0, &data) else {
            continue;
        };
        let candidates = [
            None,
            Some(-10),
            Some(-3),
            Some(-1),
            Some(0),
            Some(1),
            Some(3),
            Some(10),
        ];
        for &start in &candidates {
            for &stop in &candidates {
                for step in [-3isize, -2, -1, 1, 2, 3] {
                    let spec = SignedSliceSpec::new(start, stop, step);
                    let slice = view.slice_axis(0, spec).unwrap();
                    let expected = python_slice(dim as isize, start, stop, step);
                    assert_eq!(slice.dims(), &[expected.len()], "dim {dim} spec {spec:?}");
                    let actual: Vec<f32> = (0..expected.len())
                        .map(|i| slice.get([i]).unwrap())
                        .collect();
                    let expected_values: Vec<f32> = expected.iter().map(|&i| i as f32).collect();
                    assert_eq!(actual, expected_values, "dim {dim} spec {spec:?}");
                }
            }
        }
        assert!(matches!(
            view.slice_axis(0, SignedSliceSpec::new(None, None, 0)),
            Err(TensorError::InvalidSliceStep)
        ));
    }
}

fn python_slice(dim: isize, start: Option<isize>, stop: Option<isize>, step: isize) -> Vec<isize> {
    let adjust = |raw: isize| -> isize {
        let mut idx = raw;
        if idx < 0 {
            idx += dim;
        }
        idx
    };
    let (s, e) = if step > 0 {
        (
            start.map(adjust).unwrap_or(0).clamp(0, dim),
            stop.map(adjust).unwrap_or(dim).clamp(0, dim),
        )
    } else {
        (
            start.map(adjust).unwrap_or(dim - 1).clamp(-1, dim - 1),
            stop.map(adjust).unwrap_or(-1).clamp(-1, dim - 1),
        )
    };
    let mut out = Vec::new();
    let mut current = s;
    if step > 0 {
        while current < e {
            out.push(current);
            current += step;
        }
    } else {
        while current > e {
            out.push(current);
            current += step;
        }
    }
    out
}

#[test]
fn positive_slice_matches_reference_for_many_specs() {
    for dim in 0..=6usize {
        let data: Vec<f32> = (0..dim).map(|i| i as f32).collect();
        let Ok(view) = TensorView::new(Shape::strided([dim], [1]).unwrap(), &data) else {
            continue;
        };
        let candidates = [
            None,
            Some(-10),
            Some(-3),
            Some(-1),
            Some(0),
            Some(1),
            Some(3),
            Some(10),
        ];
        for &start in &candidates {
            for &stop in &candidates {
                for step in [1usize, 2, 3, 10] {
                    let spec = SliceSpec::new(start, stop, step);
                    let slice = view.slice([spec]).unwrap();
                    let expected = python_slice(dim as isize, start, stop, step as isize);
                    assert_eq!(slice.dims(), &[expected.len()], "dim {dim} spec {spec:?}");
                    let actual: Vec<f32> = (0..expected.len())
                        .map(|i| *slice.get([i]).unwrap())
                        .collect();
                    let expected_values: Vec<f32> = expected.iter().map(|&i| i as f32).collect();
                    assert_eq!(actual, expected_values, "dim {dim} spec {spec:?}");
                }
            }
        }
    }
}

#[test]
fn arange_matches_reference_across_edges() {
    for &(start, end, step) in &[
        (0i64, 0, 1),
        (0, 5, 2),
        (5, 0, -2),
        (i64::MIN, i64::MIN + 5, 2),
        (i64::MAX - 5, i64::MAX, 2),
        (i64::MAX, i64::MIN, i64::MIN),
        (i64::MIN, i64::MAX, i64::MAX),
    ] {
        if step == 0 {
            assert!(Tensor::<1>::arange(start, end, step).is_err());
            continue;
        }
        let mut expected = Vec::new();
        let mut current = start as i128;
        let s = step as i128;
        let e = end as i128;
        while (s > 0 && current < e) || (s < 0 && current > e) {
            expected.push(current as f32);
            current += s;
            assert!(expected.len() < 10_000_000);
        }
        match Tensor::<1>::arange(start, end, step) {
            Ok(tensor) => {
                assert_eq!(tensor.len(), expected.len(), "{start} {end} {step}");
                assert_eq!(
                    tensor.as_slice(),
                    expected.as_slice(),
                    "{start} {end} {step}"
                );
            }
            Err(error) => {
                assert!(
                    expected.len() > 1000
                        || error == TensorError::ShapeOverflow
                        || error == TensorError::AllocationOverflow,
                    "{start} {end} {step} -> {error:?}"
                );
            }
        }
    }
}
