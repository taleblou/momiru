// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

use momiru::tensor_light::{
    canonical_maximum, canonical_minimum, replace_argmax, replace_argmin, IndexResult,
    PredicateMask, ReductionAxes, SliceSpec, Tensor, TensorError, TensorView, TensorViewMut,
};

#[test]
fn owned_storage_constructors_and_conversion_paths_preserve_values_and_alignment(
) -> Result<(), TensorError> {
    let zeros = Tensor::<2>::zeros([2, 3])?;
    assert_eq!(zeros.dims(), &[2, 3]);
    assert_eq!(zeros.len(), 6);
    assert!(zeros.as_slice().iter().all(|value| value.to_bits() == 0));

    let full = Tensor::<2>::full_aligned([2, 2], 7.5, 128)?;
    assert_eq!(full.alignment(), 128);
    assert!(full.as_ptr().addr().is_multiple_of(128));
    assert_eq!(full.as_slice(), &[7.5; 4]);

    let from_fn = Tensor::<2>::from_fn([2, 2], |index| (index[0] * 10 + index[1]) as f32)?;
    assert_eq!(from_fn.as_slice(), &[0.0, 1.0, 10.0, 11.0]);

    let from_linear = Tensor::<2>::from_fn([2, 3], |index| (index[0] * 3 + index[1]) as f32)?;
    assert_eq!(from_linear.as_slice(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    let mut copied = Tensor::<1>::zeros([4])?;
    copied.copy_from_slice(&[1.0, 2.0, 3.0, 4.0])?;
    copied.fill_in_place(-1.0);
    assert_eq!(copied.as_slice(), &[-1.0; 4]);
    assert_eq!(
        copied.copy_from_slice(&[1.0]),
        Err(TensorError::LengthMismatch)
    );

    let clone = full.try_clone()?;
    assert_eq!(clone.as_slice(), full.as_slice());
    assert_eq!(clone.alignment(), full.alignment());
    assert_ne!(clone.as_ptr(), full.as_ptr());

    let copied_vec = full.try_to_vec()?;
    assert_eq!(copied_vec, vec![7.5; 4]);
    assert!(Tensor::<1>::zeros([2])?.try_into_vec().is_err());

    let adopted = vec![1.0_f32, 2.0, 3.0];
    let pointer = adopted.as_ptr();
    let tensor = Tensor::<1>::try_from_vec([3], adopted)?;
    assert_eq!(tensor.as_ptr(), pointer);
    let recovered = tensor.try_into_vec().ok().unwrap();
    assert_eq!(recovered.as_ptr(), pointer);
    assert_eq!(recovered, vec![1.0, 2.0, 3.0]);

    let reshaped = Tensor::<2>::from_slice([2, 2], &[0.0, 1.0, 2.0, 3.0])?;
    let pointer = reshaped.as_ptr();
    let reshaped = reshaped.try_reshape_owned([4]).ok().unwrap();
    assert_eq!(reshaped.dims(), &[4]);
    assert_eq!(reshaped.as_ptr(), pointer);
    let unchanged = Tensor::<2>::zeros([2, 2])?;
    let pointer = unchanged.as_ptr();
    let (error, unchanged) = unchanged.try_reshape_owned([3]).err().unwrap();
    assert_eq!(error, TensorError::ShapeMismatch);
    assert_eq!(unchanged.as_ptr(), pointer);
    Ok(())
}

#[test]
fn scalar_eye_linspace_and_arange_boundaries_are_deterministic() -> Result<(), TensorError> {
    let scalar = Tensor::<0>::scalar_zero()?;
    assert!(scalar.is_scalar());
    assert_eq!(scalar.item()?.to_bits(), 0);
    assert_eq!(Tensor::<0>::scalar_one()?.item()?, 1.0);

    let eye = Tensor::<2>::eye(2, 3)?;
    assert_eq!(eye.as_slice(), &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let empty_eye = Tensor::<2>::eye(0, 5)?;
    assert!(empty_eye.is_empty());
    let tall = Tensor::<2>::eye(3, 2)?;
    assert_eq!(tall.as_slice(), &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    let line = Tensor::<1>::linspace(-1.0, 1.0, 5)?;
    assert_eq!(line.as_slice(), &[-1.0, -0.5, 0.0, 0.5, 1.0]);
    assert_eq!(line.as_slice()[0].to_bits(), (-1.0_f32).to_bits());
    assert_eq!(line.as_slice()[4].to_bits(), 1.0_f32.to_bits());
    assert!(Tensor::<1>::linspace(0.0, 1.0, 0)?.is_empty());
    let single = Tensor::<1>::linspace(2.0, 5.0, 1)?;
    assert_eq!(single.as_slice(), &[2.0]);
    let constant = Tensor::<1>::linspace(-0.0, -0.0, 4)?;
    assert!(constant
        .as_slice()
        .iter()
        .all(|value| value.to_bits() == (-0.0_f32).to_bits()));
    let like = Tensor::<2>::zeros([2, 3])?.linspace_like(0.0, 5.0)?;
    assert_eq!(like.as_slice(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    assert_eq!(Tensor::<1>::arange(0, 5, 2)?.as_slice(), &[0.0, 2.0, 4.0]);
    assert_eq!(Tensor::<1>::arange(5, 0, -2)?.as_slice(), &[5.0, 3.0, 1.0]);
    assert!(Tensor::<1>::arange(4, 1, 1)?.is_empty());
    assert!(matches!(
        Tensor::<1>::arange(0, 10, 0),
        Err(TensorError::InvalidRange)
    ));
    Ok(())
}

#[test]
fn deterministic_random_initializers_are_reproducible_and_bounded() -> Result<(), TensorError> {
    let uniform = Tensor::<2>::randu([4, 5], 1234)?;
    let uniform_again = Tensor::<2>::randu([4, 5], 1234)?;
    assert_eq!(uniform.as_slice(), uniform_again.as_slice());
    assert!(uniform
        .as_slice()
        .iter()
        .all(|value| (0.0..1.0).contains(value)));

    let normal = Tensor::<2>::randn([3, 3], 77)?;
    let normal_again = Tensor::<2>::randn([3, 3], 77)?;
    assert_eq!(normal.as_slice(), normal_again.as_slice());
    assert!(normal.as_slice().iter().all(|value| value.is_finite()));

    let source = Tensor::<2>::zeros_aligned([4, 3], 256)?;
    assert_eq!(
        source.randu_like(9)?.as_slice(),
        Tensor::<2>::randu([4, 3], 9)?.as_slice()
    );
    assert_eq!(
        source.randn_like(9)?.as_slice(),
        Tensor::<2>::randn([4, 3], 9)?.as_slice()
    );
    assert_eq!(source.alignment(), 256);
    assert_eq!(source.randu_like(9)?.alignment(), 256);
    assert!(matches!(
        Tensor::<1>::randint([2], 5, 5, 0),
        Err(TensorError::InvalidRange)
    ));
    assert!(matches!(
        Tensor::<1>::randint([2], -(1 << 24) - 1, 0, 0),
        Err(TensorError::InvalidRange)
    ));
    assert!(matches!(
        Tensor::<1>::randint([2], 0, (1 << 24) + 2, 0),
        Err(TensorError::InvalidRange)
    ));
    Ok(())
}

#[test]
fn checked_indexing_and_host_copy_errors_are_atomic() -> Result<(), TensorError> {
    let mut tensor = Tensor::<2>::from_slice([2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0])?;
    assert_eq!(tensor[[1, 2]], 5.0);
    tensor[[1, 2]] = 50.0;
    assert_eq!(tensor.get([1, 2])?, 50.0);
    assert_eq!(tensor.get([2, 0]), Err(TensorError::IndexOutOfBounds));
    assert_eq!(tensor.at([0, 1]), Ok(1.0));
    assert_eq!(tensor.try_get(&[1, 2])?, &50.0);
    assert_eq!(tensor.try_get(&[1]), Err(TensorError::IndexOutOfBounds));
    assert_eq!(tensor.get_signed([-1, -1]), Some(&50.0));
    assert!(tensor.get_signed([-3, 0]).is_none());
    assert_eq!(*tensor.get_signed_mut([0, -1]).unwrap(), 2.0);
    tensor.set([0, 0], 9.0)?;
    assert_eq!(tensor.get([0, 0])?, 9.0);
    *tensor.get_signed_mut([-1, 0]).unwrap() = 7.0;
    assert_eq!(tensor.get([1, 0])?, 7.0);
    tensor.set_at([-1, -2], 8.0)?;
    assert_eq!(tensor.at([1, 1])?, 8.0);
    assert_eq!(
        tensor.set_at([0, 3], 1.0),
        Err(TensorError::IndexOutOfBounds)
    );
    assert_eq!(tensor.item(), Err(TensorError::ShapeMismatch));
    assert_eq!(Tensor::<0>::scalar(4.0)?.item()?, 4.0);

    let mut copy = Tensor::<2>::zeros([2, 3])?;
    copy.copy_from_tensor(&tensor)?;
    assert_eq!(copy.as_slice(), tensor.as_slice());
    assert_eq!(
        copy.copy_from_tensor(&Tensor::<2>::zeros([3, 2])?),
        Err(TensorError::ShapeMismatch)
    );
    assert_eq!(copy.as_slice(), tensor.as_slice());

    let [first, second] = copy.get_disjoint_mut([&[0, 0], &[1, 2]])?;
    *first = 100.0;
    *second = 200.0;
    assert_eq!(copy[[0, 0]], 100.0);
    assert_eq!(copy[[1, 2]], 200.0);
    assert_eq!(
        copy.get_disjoint_mut([&[0, 0], &[0, 0]]).unwrap_err(),
        TensorError::OverlappingMutableView
    );
    assert_eq!(
        copy.get_disjoint_mut([&[0, 0], &[9, 9]]).unwrap_err(),
        TensorError::IndexOutOfBounds
    );
    Ok(())
}

#[test]
fn positive_stride_views_slices_narrow_and_mutation_follow_checked_geometry(
) -> Result<(), TensorError> {
    let tensor = Tensor::<2>::from_slice([2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0])?;
    let transposed = tensor.transpose(0, 1)?;
    assert_eq!(transposed.dims(), &[3, 2]);
    assert_eq!(transposed.strides(), &[1, 3]);
    assert_eq!(transposed.get([2, 1]), Some(&5.0));
    assert_eq!(transposed.as_slice(), Err(TensorError::NonContiguous));

    let narrow = tensor.narrow(1, 1, 2)?;
    assert_eq!(narrow.dims(), &[2, 2]);
    assert_eq!(narrow.strides(), &[3, 1]);
    assert_eq!(narrow.as_slice(), Err(TensorError::NonContiguous));
    assert_eq!(narrow.get([1, 1]), Some(&5.0));

    let sliced = tensor.slice([
        SliceSpec::new(Some(1), None, 1),
        SliceSpec::new(None, Some(-1), 1),
    ])?;
    assert_eq!(sliced.dims(), &[1, 2]);
    assert_eq!(sliced.as_slice(), Ok(&[3.0, 4.0][..]));
    assert!(matches!(
        tensor.slice([SliceSpec::new(None, None, 0), SliceSpec::FULL]),
        Err(TensorError::InvalidSliceStep)
    ));

    let view = tensor.view();
    let expanded = view.broadcast_to([4, 2, 3])?;
    assert_eq!(expanded.dims(), &[4, 2, 3]);
    assert_eq!(expanded.strides(), &[0, 3, 1]);
    assert_eq!(expanded.get([3, 1, 2]), Some(&5.0));
    assert!(expanded.as_slice().is_err());

    let strided = TensorView::from_offset_strided([2, 2], [3, 1], 1, &[0.0; 6])?;
    assert_eq!(strided.get([0, 0]), Some(&0.0));
    assert!(matches!(
        TensorView::<1>::from_offset_strided([2], [1], 3, &[0.0; 2]),
        Err(TensorError::IndexOutOfBounds)
    ));

    let mut data = [0.0_f32; 8];
    {
        let mut view = TensorViewMut::from_offset_strided([2, 2], [3, 1], 1, &mut data)?;
        let mut sub = view.slice_mut([SliceSpec::FULL, SliceSpec::new(Some(1), None, 1)])?;
        sub.set([0, 0], 4.0)?;
        sub.set([1, 0], 6.0)?;
        assert_eq!(sub.get([1, 0]), Some(&6.0));
        assert_eq!(sub.as_mut_slice(), Err(TensorError::NonContiguous));
        let single = view.narrow_mut(1, 1, 1)?;
        assert_eq!(single.get([0, 0]), Some(&4.0));
        assert_eq!(single.get([1, 0]), Some(&6.0));
    }
    assert_eq!(data, [0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0]);
    assert!(matches!(
        TensorViewMut::new_strided([2, 2], [0, 1], &mut data),
        Err(TensorError::OverlappingMutableView)
    ));

    let mut head_source = Tensor::<1>::from_slice([4], &[0.0, 1.0, 2.0, 3.0])?;
    assert_eq!(head_source.head(2)?.as_slice()?, &[0.0, 1.0]);
    assert_eq!(head_source.tail(2)?.as_slice()?, &[2.0, 3.0]);
    assert_eq!(head_source.head_mut(1)?.as_mut_slice()?, &mut [0.0]);
    assert_eq!(head_source.tail_mut(1)?.as_mut_slice()?, &mut [3.0]);
    Ok(())
}

#[test]
fn bounded_constructors_and_auxiliary_results_enforce_contracts() -> Result<(), TensorError> {
    assert!(matches!(
        Tensor::<1>::zeros_bounded([4], 3),
        Err(TensorError::ResourceInsufficient)
    ));
    let bounded = Tensor::<1>::from_iter_exact_bounded([3], 3, [1.0, 2.0, 3.0])?;
    assert_eq!(bounded.as_slice(), &[1.0, 2.0, 3.0]);
    assert!(matches!(
        Tensor::<1>::from_iter_exact_bounded([2], 2, [1.0]),
        Err(TensorError::LengthMismatch)
    ));
    assert!(matches!(
        Tensor::<1>::from_iter_exact_bounded([2], 2, [1.0, 2.0, 3.0]),
        Err(TensorError::LengthMismatch)
    ));
    let mut host = Tensor::<1>::zeros([2])?;
    host.copy_from_host_bounded(&Tensor::<1>::from_slice([2], &[4.0, 5.0])?, 2)?;
    assert_eq!(host.as_slice(), &[4.0, 5.0]);
    assert_eq!(
        host.copy_from_host_bounded(&Tensor::<1>::zeros([2])?, 1),
        Err(TensorError::ResourceInsufficient)
    );
    assert_eq!(
        host.try_fill_host_bounded(1, 9.0),
        Err(TensorError::ResourceInsufficient)
    );
    host.try_fill_host_bounded(2, 9.0)?;
    assert_eq!(host.as_slice(), &[9.0, 9.0]);

    let index = IndexResult::<2>::try_from_vec([2, 1], vec![7, 9])?;
    assert_eq!(index.len(), 2);
    assert_eq!(index.nbytes(), 16);
    assert_eq!(index.get([1, 0])?, 9);
    assert_eq!(index.try_get_usize([0, 0])?, 7);
    assert_eq!(index.get([2, 0]), Err(TensorError::IndexOutOfBounds));
    assert_eq!(
        IndexResult::<1>::try_from_vec([2], vec![1]),
        Err(TensorError::LengthMismatch)
    );

    let mask = PredicateMask::<2>::try_from_vec([1, 2], vec![0, 1])?;
    assert_eq!(mask.len(), 2);
    assert_eq!(mask.nbytes(), 2);
    assert!(mask.get([0, 1])?);
    assert!(!mask.get([0, 0])?);
    assert_eq!(
        PredicateMask::<1>::try_from_vec([2], vec![0, 2]),
        Err(TensorError::InvalidMaskValue)
    );
    assert!(PredicateMask::<1>::try_from_vec([0], vec![])?.is_empty());
    Ok(())
}

#[test]
fn reduction_axis_metadata_and_canonical_numeric_rules_match_documented_contracts(
) -> Result<(), TensorError> {
    let all = ReductionAxes::<3>::all();
    assert_eq!(all.selected_count(), 3);
    assert!(all.selects(2));
    assert!(!all.selects(3));
    assert!(!all.is_explicit_empty());
    assert_eq!(all.output_dims::<3>([2, 3, 4], true)?, [1, 1, 1]);
    assert_eq!(all.output_dims::<0>([2, 3, 4], false)?, []);

    let explicit = ReductionAxes::<3>::explicit(&[0, 2])?;
    assert_eq!(explicit.selected_count(), 2);
    assert_eq!(explicit.output_dims::<1>([2, 3, 4], false)?, [3]);
    assert!(explicit.evaluates_empty_slice::<1>([0, 3, 0], false)?);
    assert!(all.evaluates_empty_slice::<3>([0, 3, 4], true)?);
    let single_axis = ReductionAxes::<3>::explicit(&[2])?;
    assert!(!single_axis.evaluates_empty_slice::<2>([0, 3, 4], false)?);
    assert!(single_axis.evaluates_empty_slice::<2>([2, 3, 0], false)?);
    assert!(!ReductionAxes::<2>::explicit(&[])?.evaluates_empty_slice::<2>([0, 3], true)?);
    assert!(explicit.validate_arg_reduction().is_err());
    assert!(ReductionAxes::<3>::explicit(&[1])?
        .validate_arg_reduction()
        .is_ok());
    assert!(ReductionAxes::<0>::all().validate_arg_reduction().is_ok());
    assert_eq!(
        ReductionAxes::<2>::explicit(&[0, 0]),
        Err(TensorError::InvalidReductionAxes)
    );
    assert_eq!(
        ReductionAxes::<2>::explicit(&[2]),
        Err(TensorError::InvalidReductionAxes)
    );

    let quiet = canonical_minimum(f32::NAN, 1.0);
    assert_eq!(quiet.to_bits(), 0x7fc0_0000);
    assert_eq!(canonical_maximum(1.0, f32::NAN).to_bits(), 0x7fc0_0000);
    assert_eq!(canonical_minimum(-0.0, 0.0).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(canonical_maximum(-0.0, 0.0).to_bits(), 0.0_f32.to_bits());
    assert_eq!(canonical_minimum(-2.0, -1.0), -2.0);
    assert_eq!(canonical_maximum(-2.0, -1.0), -1.0);

    assert!(!replace_argmin(f32::NAN, 1.0));
    assert!(replace_argmin(1.0, f32::NAN));
    assert!(replace_argmin(0.0, -0.0));
    assert!(!replace_argmin(-0.0, 0.0));
    assert!(replace_argmax(-0.0, 0.0));
    assert!(!replace_argmax(0.0, -0.0));
    assert!(replace_argmax(1.0, 2.0));
    assert!(!replace_argmax(f32::NAN, 2.0));
    Ok(())
}
