// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

use momiru::tensor::{Layout, Tensor, TensorError, TensorView, TensorViewMut};

#[test]
fn generic_owned_indexing_and_reshape_reuse_storage() -> Result<(), TensorError> {
    struct Value(i32);

    let mut tensor = Tensor::from_vec([2, 2], vec![Value(1), Value(2), Value(3), Value(4)])?;
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.ndim(), 2);
    assert_eq!(tensor.len(), 4);
    tensor[[1, 0]] = Value(30);
    assert_eq!(tensor.get([1, 0])?.0, 30);
    let addr = tensor.as_slice().as_ptr();
    let reshaped = tensor.reshape([4, 1])?;
    assert_eq!(reshaped.shape(), &[4, 1]);
    assert_eq!(reshaped.as_slice().as_ptr(), addr);
    assert_eq!(reshaped[[2, 0]].0, 30);
    Ok(())
}

#[test]
fn runtime_rank_scalar_and_empty_shapes_have_distinct_domains() -> Result<(), TensorError> {
    let scalar = Tensor::from_vec([], vec!["scalar"])?;
    assert_eq!(scalar[[]], "scalar");
    assert_eq!(scalar.layout().reachable_bounds(), Some((0, 0)));

    let mut dims = [1; 16];
    dims[10] = 2;
    let tensor = Tensor::from_vec(dims, vec![3, 5])?;
    let mut index = [0; 16];
    index[10] = 1;
    assert_eq!(tensor[index], 5);
    assert_eq!(*tensor.view().flip(10)?.get(index)?, 3);

    let empty = TensorView::new([usize::MAX, usize::MAX, 0], [isize::MIN, 1, 0], 1, &[7])?;
    assert!(empty.layout().is_empty());
    assert_eq!(empty.layout().reachable_bounds(), None);
    assert_eq!(empty.get([0, 0, 0]), Err(TensorError::IndexOutOfBounds));
    assert_eq!(empty.flip(0)?.reshape_view([0, 2])?.as_slice()?, &[]);
    Ok(())
}

#[test]
fn signed_permutation_narrow_and_broadcast_match_original_addresses() -> Result<(), TensorError> {
    let storage = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let source = TensorView::new([2, 3], [6, -2], 4, &storage)?;
    let narrowed = source.permute([1, 0])?.flip(0)?.narrow(0, 1, 2)?;
    let result = narrowed.broadcast_to([4, 2, 2])?;
    assert_eq!(result.layout().reachable_bounds(), Some((2, 10)));
    assert_eq!(result.as_slice(), Err(TensorError::NonContiguous));
    assert!(matches!(
        result.reshape_view([16]),
        Err(TensorError::NonContiguous)
    ));
    for batch in 0..4 {
        for col in 0..2 {
            for row in 0..2 {
                let expected = 2 + 2 * col + 6 * row;
                let index = [batch, col, row];
                assert_eq!(result.layout().checked_offset(index)?, expected);
                assert!(core::ptr::eq(result.get(index)?, &storage[expected]));
            }
        }
    }
    Ok(())
}

#[test]
fn mutable_views_reject_aliases_and_reverse_only_the_selected_elements() -> Result<(), TensorError>
{
    let mut storage = [0, 1, 2, 3, 4, 5, 6];
    for strides in [[0, 1], [1, 1], [-1, 1]] {
        assert!(matches!(
            TensorViewMut::new([2, 2], strides, 1, &mut storage),
            Err(TensorError::OverlappingMutableView)
        ));
    }
    let mut reversed = TensorViewMut::new([3], [2], 1, &mut storage)?
        .flip(0)?
        .narrow(0, 1, 2)?;
    assert_eq!(reversed.as_mut_slice(), Err(TensorError::NonContiguous));
    *reversed.get_mut([0])? = 30;
    *reversed.get_mut([1])? = 10;
    assert_eq!(storage, [0, 10, 2, 30, 4, 5, 6]);
    Ok(())
}

#[test]
fn shape_bounds_permutation_and_broadcast_errors_are_checked() -> Result<(), TensorError> {
    assert_eq!(
        Layout::contiguous([usize::MAX, 2]),
        Err(TensorError::ShapeOverflow)
    );
    assert_eq!(Layout::new([2], [], 0, 2), Err(TensorError::RankMismatch));
    assert_eq!(
        Layout::new([2], [-1], 0, 2),
        Err(TensorError::IndexOutOfBounds)
    );
    assert_eq!(
        Layout::new([2], [1], 1, 2),
        Err(TensorError::IndexOutOfBounds)
    );
    assert_eq!(
        Layout::new([0], [0], -1, 2),
        Err(TensorError::IndexOutOfBounds)
    );
    assert!(matches!(
        Tensor::from_vec([2], vec![0]),
        Err(TensorError::LengthMismatch)
    ));

    let source = Tensor::from_vec([1, 2], vec![3, 4])?;
    assert_eq!(source.get([0]), Err(TensorError::RankMismatch));
    assert!(matches!(
        source.view().permute([0, 0]),
        Err(TensorError::InvalidPermutation)
    ));
    assert!(matches!(
        source.view().narrow(1, usize::MAX, 1),
        Err(TensorError::IndexOutOfBounds)
    ));
    assert!(matches!(
        source.view().reshape_view([3]),
        Err(TensorError::ShapeMismatch)
    ));
    let empty = source.view().broadcast_to([0, 2])?;
    assert!(empty.layout().is_empty());
    assert!(matches!(
        empty.broadcast_to([1, 2]),
        Err(TensorError::ShapeMismatch)
    ));
    Ok(())
}

#[test]
fn forward_subview_reshape_preserves_nonzero_origin() -> Result<(), TensorError> {
    let mut data = [0, 1, 2, 3, 4, 5];
    let mut subview = TensorViewMut::new([2, 2], [2, 1], 2, &mut data)?.reshape_view([4])?;
    assert_eq!(subview.layout().origin_offset(), 2);
    assert_eq!(subview.as_mut_slice()?, &mut [2, 3, 4, 5]);
    subview.as_mut_slice()?.copy_from_slice(&[7, 8, 9, 10]);
    assert_eq!(data, [0, 1, 7, 8, 9, 10]);
    Ok(())
}
