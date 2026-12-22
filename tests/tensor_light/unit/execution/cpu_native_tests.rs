// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

use core::ptr;

use super::{
    choose_all_reduction_entry, div_zero_to_zero_f32, erf_f32, flip_arbitrary_axes_f32,
    flip_axis_f32, gelu_erf_f32, gelu_tanh_approx_f32, gemm_axpy_f32, gemm_dot_f32, hard_swish_f32,
    hypot_f32, log_softmax_axis_f32, max_f32, min_f32, mish_f32, neg_f32,
    normalize_arbitrary_axes_f32, normalize_group_channels_f32, normalize_suffix_f32, prelu_f32,
    reciprocal_zero_to_zero_f32, round_f32, scan_axis_f32, selu_f32, sigmoid_f32, sign_f32,
    silu_f32, softmax_axis_f32, softplus_f32, softsign_f32, sort_values_axis_f32,
    sqrt_nonpositive_to_zero_f32, ArbitraryAxes, CpuCommand, ReductionKind, SortRecord,
};

fn command(
    input: &[f32],
    rhs: &[f32],
    output: &mut [f32],
    geometry: [usize; 3],
    entry: unsafe fn(&CpuCommand),
) -> CpuCommand {
    let [m, k, n] = geometry;
    CpuCommand {
        a: input.as_ptr(),
        b: rhs.as_ptr(),
        out: output.as_mut_ptr(),
        len: output.len(),
        m,
        k,
        n,
        transpose_lhs: false,
        transpose_rhs: false,
        lhs_vector: false,
        rhs_vector: false,
        scalar0: 0.0,
        scalar1: 0.0,
        arbitrary_axes: None,
        sort_scratch: ptr::null_mut(),
        entry,
    }
}

fn run(input: &[f32], output: &mut [f32], geometry: [usize; 3], entry: unsafe fn(&CpuCommand)) {
    let cmd = command(input, &[], output, geometry, entry);
    // SAFETY: each caller supplies an input/output pair and geometry matching
    // the selected entry's exact preconditions; all buffers are live and
    // disjoint, and every entry is synchronous.
    unsafe { (cmd.entry)(&cmd) };
}

fn run_binary(
    input: &[f32],
    rhs: &[f32],
    output: &mut [f32],
    geometry: [usize; 3],
    entry: unsafe fn(&CpuCommand),
) {
    let cmd = command(input, rhs, output, geometry, entry);
    // SAFETY: each caller supplies live disjoint buffers and geometry matching
    // the selected binary entry's exact preconditions.
    unsafe { (cmd.entry)(&cmd) };
}

fn run_reduction(input: &[f32], output: &mut f32, kind: ReductionKind) {
    let (_, entry) = choose_all_reduction_entry(kind, input.len()).expect("admissible reduction");
    run(
        input,
        core::slice::from_mut(output),
        [1, input.len(), 1],
        entry,
    );
}

#[test]
fn dot_gemm_uses_transposed_storage_coordinates_on_both_inputs() {
    let lhs = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let rhs = [7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
    let mut output = [f32::NAN; 4];
    let mut cmd = command(&lhs, &rhs, &mut output, [2, 3, 2], gemm_dot_f32);
    cmd.transpose_lhs = true;
    cmd.transpose_rhs = true;
    // SAFETY: physical shapes are 3x2 and 2x3, logical shapes are 2x3 and
    // 3x2, and the separate 2x2 output is writable for the synchronous call.
    unsafe { (cmd.entry)(&cmd) };
    assert_eq!(output, [58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn both_scalar_gemm_entries_initialize_empty_contractions_to_positive_zero() {
    let entries: [unsafe fn(&CpuCommand); 2] = [gemm_dot_f32, gemm_axpy_f32];
    for entry in entries {
        let mut output = [f32::NAN; 6];
        let cmd = command(&[], &[], &mut output, [2, 0, 3], entry);
        // SAFETY: K=0 gives empty inputs, so neither entry reads from them.
        // The disjoint output owns exactly the six initialized writable slots.
        unsafe { (cmd.entry)(&cmd) };
        assert_eq!(output.map(f32::to_bits), [0; 6]);
    }
}

#[test]
fn flip_reorders_chunks_without_changing_nan_payloads_or_signed_zero() {
    let bits = [
        0,
        0x8000_0000,
        0x7fc0_0001,
        0x7fc0_0002,
        0x3f80_0000,
        0xbf80_0000,
        0x7fc0_0003,
        0xffc0_0004,
        0x4000_0000,
        0xc000_0000,
        0x0080_0000,
        0x8080_0000,
    ];
    let input = bits.map(f32::from_bits);
    let mut output = [0.0; 12];
    let cmd = command(&input, &[], &mut output, [2, 3, 2], flip_axis_f32);
    // SAFETY: 2*3*2 exactly covers both live, disjoint arrays. The kernel
    // reverses the three chunks within each slab and ignores the RHS.
    unsafe { (cmd.entry)(&cmd) };
    let expected = [4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7].map(|source| bits[source]);
    assert_eq!(output.map(f32::to_bits), expected);
}

#[test]
fn all_reduction_entries_preserve_stable_accumulation_and_empty_identities() {
    let mut out = f32::NAN;

    run_reduction(&[1.0e8, 1.0, -1.0e8], &mut out, ReductionKind::Sum);
    assert_eq!(out, 1.0);

    let large = 2.0_f32.powi(100);
    let small = 2.0_f32.powi(-100);
    run_reduction(
        &[large, large, small, small],
        &mut out,
        ReductionKind::Product,
    );
    assert_eq!(out, 1.0);

    run_reduction(&[1.0e8, 1.0, -1.0e8], &mut out, ReductionKind::Mean);
    assert_eq!(out, 1.0_f32 / 3.0);

    run_reduction(&[16_777_216.0, 1.0, 1.0], &mut out, ReductionKind::L1Norm);
    assert_eq!(out, 16_777_218.0);

    run_reduction(&[3.0, 4.0], &mut out, ReductionKind::L2Norm);
    assert_eq!(out, 5.0);
    run_reduction(
        &[f32::NAN, f32::INFINITY, 1.0],
        &mut out,
        ReductionKind::L2Norm,
    );
    assert!(out.is_nan());

    run_reduction(&[1.0, -5.0, 2.0], &mut out, ReductionKind::LInfNorm);
    assert_eq!(out, 5.0);
    run_reduction(&[1.0, f32::NAN], &mut out, ReductionKind::LInfNorm);
    assert!(out.is_nan());

    run_reduction(
        &[100_000_000.0, 100_000_008.0],
        &mut out,
        ReductionKind::VariancePopulation,
    );
    assert_eq!(out, 16.0);
    run_reduction(
        &[100_000_000.0, 100_000_008.0],
        &mut out,
        ReductionKind::StdDevPopulation,
    );
    assert_eq!(out, 4.0);

    run_reduction(&[0.0, 0.0], &mut out, ReductionKind::LogSumExp);
    assert!((out - core::f32::consts::LN_2).abs() <= 1.0e-7);
    run_reduction(
        &[f32::NEG_INFINITY, f32::NEG_INFINITY],
        &mut out,
        ReductionKind::LogSumExp,
    );
    assert_eq!(out, f32::NEG_INFINITY);
    run_reduction(&[f32::INFINITY, 1.0], &mut out, ReductionKind::LogSumExp);
    assert_eq!(out, f32::INFINITY);
    run_reduction(&[f32::NAN, 1.0], &mut out, ReductionKind::LogSumExp);
    assert!(out.is_nan());

    run_reduction(
        &[-0.0, 0.0, f32::NAN, 1.0, f32::INFINITY],
        &mut out,
        ReductionKind::CountNonZero,
    );
    assert_eq!(out, 3.0);

    run_reduction(&[0.0, -0.0], &mut out, ReductionKind::Minimum);
    assert_eq!(out.to_bits(), (-0.0_f32).to_bits());
    run_reduction(&[-0.0, 0.0], &mut out, ReductionKind::Maximum);
    assert_eq!(out.to_bits(), 0.0_f32.to_bits());
    run_reduction(&[1.0, f32::NAN], &mut out, ReductionKind::Minimum);
    assert_eq!(out.to_bits(), 0x7fc0_0000);
    run_reduction(&[f32::NAN, 1.0], &mut out, ReductionKind::Maximum);
    assert_eq!(out.to_bits(), 0x7fc0_0000);

    run_reduction(&[], &mut out, ReductionKind::Sum);
    assert_eq!(out, 0.0);
    run_reduction(&[], &mut out, ReductionKind::Product);
    assert_eq!(out, 1.0);
    run_reduction(&[], &mut out, ReductionKind::CountNonZero);
    assert_eq!(out, 0.0);
    for kind in [
        ReductionKind::Minimum,
        ReductionKind::Maximum,
        ReductionKind::Mean,
        ReductionKind::L1Norm,
        ReductionKind::L2Norm,
        ReductionKind::LInfNorm,
        ReductionKind::VariancePopulation,
        ReductionKind::StdDevPopulation,
        ReductionKind::LogSumExp,
    ] {
        assert!(choose_all_reduction_entry(kind, 0).is_err());
    }
}

#[test]
fn unary_activation_and_math_kernels_match_documented_special_cases() {
    let mut out = [0.0_f32; 6];
    run(
        &[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0],
        &mut out,
        [0, 0, 0],
        erf_f32,
    );
    assert_eq!(out[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(out[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[2], 1.0);
    assert_eq!(out[3], -1.0);
    assert!((out[4] - 0.842_700_8).abs() <= 1.0e-6);
    assert!((out[5] + 0.842_700_8).abs() <= 1.0e-6);

    run(
        &[0.0, f32::NEG_INFINITY, f32::INFINITY, 1.0],
        &mut out[..4],
        [0, 0, 0],
        gelu_erf_f32,
    );
    assert_eq!(out[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(out[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[2], f32::INFINITY);
    assert!((out[3] - 0.841_344_7).abs() <= 1.0e-6);

    run(
        &[-1.0e30, 1.0e30, 0.0],
        &mut out[..3],
        [0, 0, 0],
        sigmoid_f32,
    );
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 1.0);
    assert_eq!(out[2], 0.5);

    run(
        &[0.0, 1.0e30, -1.0e30, f32::NAN],
        &mut out[..4],
        [0, 0, 0],
        softplus_f32,
    );
    assert!((out[0] - core::f32::consts::LN_2).abs() <= 1.0e-7);
    assert_eq!(out[1], 1.0e30);
    assert_eq!(out[2], 0.0);
    assert!(out[3].is_nan());

    run(
        &[f32::NEG_INFINITY, f32::INFINITY, 0.0],
        &mut out[..3],
        [0, 0, 0],
        silu_f32,
    );
    assert_eq!(out[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[1], f32::INFINITY);
    assert_eq!(out[2], 0.0);

    run(
        &[f32::INFINITY, f32::NEG_INFINITY, 0.0],
        &mut out[..3],
        [0, 0, 0],
        softsign_f32,
    );
    assert_eq!(&out[..3], &[1.0, -1.0, 0.0]);

    run(&[-4.0, 4.0, 1.5], &mut out[..3], [0, 0, 0], hard_swish_f32);
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 4.0);
    assert!((out[2] - 1.5 * ((1.5 + 3.0) / 6.0)).abs() <= 1.0e-7);

    run(
        &[f32::NEG_INFINITY, 0.0, 1.0],
        &mut out[..3],
        [0, 0, 0],
        mish_f32,
    );
    assert_eq!(out[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[1], 0.0);
    assert!((out[2] - 0.865_098_4).abs() <= 1.0e-5);

    run(&[-1.0, 1.0, -0.0], &mut out[..3], [0, 0, 0], selu_f32);
    let scale = f32::from_bits(0x3f86_7d5f);
    let alpha = f32::from_bits(0x3fd6_2d7d);
    assert!((out[0] - scale * (alpha * (-1.0_f32).exp_m1())).abs() <= 1.0e-6);
    assert!((out[1] - scale).abs() <= 1.0e-6);
    assert_eq!(out[2].to_bits(), (-0.0_f32).to_bits());

    run(
        &[f32::NEG_INFINITY, f32::INFINITY, 0.0],
        &mut out[..3],
        [0, 0, 0],
        gelu_tanh_approx_f32,
    );
    assert_eq!(out[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[1], f32::INFINITY);
    assert_eq!(out[2], 0.0);

    run(
        &[-0.0, 0.0, -3.0, 3.0, f32::NAN],
        &mut out[..5],
        [0, 0, 0],
        sign_f32,
    );
    assert_eq!(out[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[1].to_bits(), 0.0_f32.to_bits());
    assert_eq!(out[2], -1.0);
    assert_eq!(out[3], 1.0);
    assert!(out[4].is_nan());

    run(&[-2.5, 2.5], &mut out[..2], [0, 0, 0], round_f32);
    assert_eq!(&out[..2], &[-3.0, 3.0]);
}

#[test]
fn binary_specialized_kernels_follow_their_explicit_contracts() {
    let mut out = [0.0_f32; 4];
    run_binary(
        &[1.0, -1.0, 4.0, f32::NAN],
        &[0.0, -0.0, 2.0, 2.0],
        &mut out,
        [0, 0, 0],
        div_zero_to_zero_f32,
    );
    assert_eq!(&out[..3], &[0.0, 0.0, 2.0]);
    assert!(out[3].is_nan());

    run(
        &[-0.0, 0.0, 2.0],
        &mut out[..3],
        [0, 0, 0],
        reciprocal_zero_to_zero_f32,
    );
    assert_eq!(&out[..3], &[0.0, 0.0, 0.5]);

    run(
        &[-1.0, 0.0, 4.0, f32::NAN],
        &mut out,
        [0, 0, 0],
        sqrt_nonpositive_to_zero_f32,
    );
    assert_eq!(&out[..3], &[0.0, 0.0, 2.0]);
    assert!(out[3].is_nan());

    run_binary(
        &[3.0, 0.0],
        &[4.0, 5.0],
        &mut out[..2],
        [0, 0, 0],
        hypot_f32,
    );
    assert_eq!(&out[..2], &[5.0, 5.0]);

    run_binary(
        &[-2.0, 2.0, -0.0],
        &[0.25, 0.25, 0.25],
        &mut out[..3],
        [0, 0, 0],
        prelu_f32,
    );
    assert_eq!(&out[..3], &[-0.5, 2.0, 0.0]);

    run_binary(
        &[0.0, -1.0],
        &[-0.0, 2.0],
        &mut out[..2],
        [0, 0, 0],
        min_f32,
    );
    assert_eq!(out[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[1], -1.0);
    run_binary(&[-0.0, 1.0], &[0.0, 2.0], &mut out[..2], [0, 0, 0], max_f32);
    assert_eq!(out[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(out[1], 2.0);

    run(&[1.0, -2.0], &mut out[..2], [0, 0, 0], neg_f32);
    assert_eq!(&out[..2], &[-1.0, 2.0]);
}

#[test]
fn softmax_and_log_softmax_handle_nonfinite_rows_and_axis_strides() {
    let input = [
        1.0,
        2.0,
        3.0,
        4.0, // finite row
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY, // -inf
        f32::INFINITY,
        1.0,
        f32::INFINITY,
        0.0, // +inf ties
        f32::NAN,
        0.0,
        1.0,
        2.0, // NaN poisons the row
    ];
    let mut probs = [0.0_f32; 16];
    run(&input, &mut probs, [4, 4, 1], softmax_axis_f32);
    let finite_sum: f32 = probs[..4].iter().sum();
    assert!((finite_sum - 1.0).abs() <= 1.0e-6);
    assert!(probs[4..8]
        .iter()
        .all(|value| value.to_bits() == 0x7fc0_0000));
    assert_eq!(&probs[8..12], &[0.5, 0.0, 0.5, 0.0]);
    assert!(probs[12..16]
        .iter()
        .all(|value| value.to_bits() == 0x7fc0_0000));

    let mut log_probs = [0.0_f32; 16];
    run(&input, &mut log_probs, [4, 4, 1], log_softmax_axis_f32);
    let exp_sum: f32 = log_probs[..4].iter().map(|value| value.exp()).sum();
    assert!((exp_sum - 1.0).abs() <= 1.0e-6);
    assert!(log_probs[4..8]
        .iter()
        .all(|value| value.to_bits() == 0x7fc0_0000));
    assert!((log_probs[8] + core::f32::consts::LN_2).abs() <= 1.0e-6);
    assert_eq!(log_probs[9], f32::NEG_INFINITY);
    assert!((log_probs[10] + core::f32::consts::LN_2).abs() <= 1.0e-6);
    assert_eq!(log_probs[11], f32::NEG_INFINITY);
    assert!(log_probs[12..16]
        .iter()
        .all(|value| value.to_bits() == 0x7fc0_0000));

    // Inner stride 2: shape [2, 2, 2], softmax over the middle axis.
    let strided = [1.0, 10.0, 3.0, 10.0, 5.0, 10.0, 7.0, 10.0];
    let mut strided_probs = [0.0_f32; 8];
    run(&strided, &mut strided_probs, [2, 2, 2], softmax_axis_f32);
    for outer in 0..2 {
        for inner in 0..2 {
            let sum = strided_probs[outer * 4 + inner] + strided_probs[outer * 4 + 2 + inner];
            assert!((sum - 1.0).abs() <= 1.0e-6);
        }
    }
}

#[test]
fn normalization_kernels_match_wide_reference_and_poison_only_their_group() {
    let input = [1.0_f32, 2.0, 3.0, 4.0];
    let mut out = [0.0_f32; 4];
    let mut cmd = command(&input, &[], &mut out, [1, 4, 1], normalize_suffix_f32::<0>);
    cmd.scalar0 = 0.0;
    // SAFETY: one contiguous group of four elements with disjoint live buffers.
    unsafe { (cmd.entry)(&cmd) };
    let mean = 2.5_f64;
    let variance = 1.25_f64;
    for (index, &value) in input.iter().enumerate() {
        let expected = ((f64::from(value) - mean) / variance.sqrt()) as f32;
        assert!((out[index] - expected).abs() <= 1.0e-6);
    }

    let suffix = [3.0_f32, 4.0];
    let mut out2 = [0.0_f32; 2];
    run(&suffix, &mut out2, [1, 2, 1], normalize_suffix_f32::<2>);
    assert!((out2[0] - 0.6).abs() <= 1.0e-7);
    assert!((out2[1] - 0.8).abs() <= 1.0e-7);

    let poisoned = [f32::INFINITY, 1.0, 2.0, 3.0];
    let mut poisoned_out = [0.0_f32; 4];
    run(
        &poisoned,
        &mut poisoned_out,
        [1, 4, 1],
        normalize_suffix_f32::<0>,
    );
    assert!(poisoned_out
        .iter()
        .all(|value| value.to_bits() == 0x7fc0_0000));

    let column_input = [1.0_f32, 2.0, 3.0, 4.0];
    let mut column_out = [0.0_f32; 4];
    let axes = ArbitraryAxes {
        dims: [2, 2, 1, 1, 1, 1, 1, 1],
        rank: 2,
        mask: 0b01,
    };
    let mut cmd = command(
        &column_input,
        &[],
        &mut column_out,
        [2, 2, 1],
        normalize_arbitrary_axes_f32::<0>,
    );
    cmd.scalar0 = 0.0;
    cmd.arbitrary_axes = Some(axes);
    // SAFETY: two groups of two elements cover exactly the four live slots.
    unsafe { (cmd.entry)(&cmd) };
    assert_eq!(column_out, [-1.0, -1.0, 1.0, 1.0]);

    let group_input = [1.0_f32, 2.0, 3.0, 4.0];
    let mut group_out = [0.0_f32; 4];
    let mut cmd = command(
        &group_input,
        &[],
        &mut group_out,
        [2, 2, 2],
        normalize_group_channels_f32,
    );
    cmd.scalar0 = 0.0;
    cmd.arbitrary_axes = Some(ArbitraryAxes {
        dims: [1, 2, 2, 1, 1, 1, 1, 1],
        rank: 3,
        mask: 0b100,
    });
    // SAFETY: two groups of two elements address offsets 0,2 and 1,3.
    unsafe { (cmd.entry)(&cmd) };
    assert_eq!(group_out, [-1.0, -1.0, 1.0, 1.0]);
}

#[test]
fn scan_sort_and_arbitrary_axis_kernels_preserve_order_and_payloads() {
    let input = [1.0_f32, 2.0, 3.0];
    let mut out = [0.0_f32; 3];
    run(&input, &mut out, [1, 3, 1], scan_axis_f32::<0, true>);
    assert_eq!(out, [1.0, 3.0, 6.0]);
    run(&input, &mut out, [1, 3, 1], scan_axis_f32::<0, false>);
    assert_eq!(out, [0.0, 1.0, 3.0]);

    let min_input = [0.0_f32, -0.0, f32::NAN];
    run(&min_input, &mut out, [1, 3, 1], scan_axis_f32::<2, true>);
    assert_eq!(out[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(out[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(out[2].to_bits(), 0x7fc0_0000);

    let log_input = [0.0_f32, 0.0];
    let mut log_out = [0.0_f32; 2];
    run(
        &log_input,
        &mut log_out,
        [1, 2, 1],
        scan_axis_f32::<4, true>,
    );
    assert_eq!(log_out[0], 0.0);
    assert!((log_out[1] - core::f32::consts::LN_2).abs() <= 1.0e-7);

    let sorted_input = [2.0_f32, f32::NAN, -0.0, 0.0, 1.0];
    let mut scratch = vec![
        SortRecord {
            bits: 0,
            ordinal: 0,
        };
        sorted_input.len()
    ];
    let mut sorted_output = [0.0_f32; 5];
    let mut cmd = command(
        &sorted_input,
        &[],
        &mut sorted_output,
        [1, 5, 1],
        sort_values_axis_f32::<false, true>,
    );
    cmd.sort_scratch = scratch.as_mut_ptr();
    // SAFETY: scratch has exactly k records and output is a live disjoint span.
    unsafe { (cmd.entry)(&cmd) };
    assert!(sorted_output[0].is_nan());
    assert_eq!(
        sorted_output[1..]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [
            (-0.0_f32).to_bits(),
            0.0_f32.to_bits(),
            1.0_f32.to_bits(),
            2.0_f32.to_bits()
        ]
    );

    let mut sorted_last = [0.0_f32; 5];
    let mut cmd = command(
        &sorted_input,
        &[],
        &mut sorted_last,
        [1, 5, 1],
        sort_values_axis_f32::<true, false>,
    );
    cmd.sort_scratch = scratch.as_mut_ptr();
    // SAFETY: scratch has exactly k records and output is a live disjoint span.
    unsafe { (cmd.entry)(&cmd) };
    assert_eq!(sorted_last[0], 2.0);
    assert_eq!(sorted_last[1], 1.0);
    assert_eq!(sorted_last[2].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(sorted_last[3].to_bits(), 0.0_f32.to_bits());
    assert!(sorted_last[4].is_nan());

    let flip_input = [0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let mut flip_output = [0.0_f32; 8];
    let mut cmd = command(
        &flip_input,
        &[],
        &mut flip_output,
        [0, 0, 0],
        flip_arbitrary_axes_f32,
    );
    cmd.arbitrary_axes = Some(ArbitraryAxes {
        dims: [2, 2, 2, 1, 1, 1, 1, 1],
        rank: 3,
        mask: 0b101,
    });
    // SAFETY: rank-3 geometry covers exactly the eight live output elements.
    unsafe { (cmd.entry)(&cmd) };
    assert_eq!(flip_output, [5.0, 4.0, 7.0, 6.0, 1.0, 0.0, 3.0, 2.0]);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_binary_and_gemm_entries_match_scalar_results() {
    use super::{
        add_avx2, add_f32, div_avx2, div_f32, gemm_avx2, mul_avx2, mul_f32, sub_avx2, sub_f32,
    };

    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let lhs = [
        0.5, -1.25, 3.0, 7.5, -2.0, 0.125, 4.0, -8.0, 1.5, 2.25, -0.5, 6.0, 10.0,
    ];
    let rhs = [
        2.0, 4.0, -1.0, 0.5, 8.0, 0.25, -2.0, 0.75, 1.0, -3.0, 5.0, 0.5, 2.0,
    ];
    let mut scalar = [0.0_f32; 13];
    let mut vector = [0.0_f32; 13];
    type KernelEntry = unsafe fn(&CpuCommand);
    let pairs: [(KernelEntry, KernelEntry); 4] = [
        (add_f32, add_avx2),
        (sub_f32, sub_avx2),
        (mul_f32, mul_avx2),
        (div_f32, div_avx2),
    ];
    for (scalar_entry, vector_entry) in pairs {
        scalar.fill(0.0);
        vector.fill(0.0);
        run_binary(&lhs, &rhs, &mut scalar, [0, 0, 0], scalar_entry);
        run_binary(&lhs, &rhs, &mut vector, [0, 0, 0], vector_entry);
        assert_eq!(vector.map(f32::to_bits), scalar.map(f32::to_bits));
    }

    let a = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: Vec<f32> = (0..33).map(|index| index as f32 * 0.25 - 2.0).collect();
    let mut scalar_gemm = [0.0_f32; 22];
    let mut vector_gemm = [0.0_f32; 22];
    let cmd = command(&a, &b, &mut scalar_gemm, [2, 3, 11], gemm_dot_f32);
    // SAFETY: 2x3 times 3x11 covers exactly the 22 live output slots.
    unsafe { (cmd.entry)(&cmd) };
    let cmd = command(&a, &b, &mut vector_gemm, [2, 3, 11], gemm_avx2);
    // SAFETY: 2x3 times 3x11 covers exactly the 22 live output slots.
    unsafe { (cmd.entry)(&cmd) };
    assert_eq!(vector_gemm.map(f32::to_bits), scalar_gemm.map(f32::to_bits));
}
