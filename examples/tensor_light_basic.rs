// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

//! Fixed-rank f32 host tensor example using signed views and metadata transforms.

use momiru::tensor_light::{SignedSliceSpec, Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let tensor = Tensor::<2>::try_from_vec([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;

    let flipped = tensor.signed_view()?.flip(1)?;
    assert_eq!(flipped.dims(), &[2, 3]);
    assert_eq!(flipped.get([1, 0])?, 6.0);

    let stepped = tensor
        .signed_view()?
        .slice_axis(1, SignedSliceSpec::new(Some(0), None, 2))?;
    assert_eq!(stepped.dims(), &[2, 2]);
    assert_eq!(stepped.get([0, 1])?, 3.0);

    let view = tensor.view();
    let transposed = view.transpose(0, 1)?;
    assert_eq!(transposed.dims(), &[3, 2]);
    assert_eq!(transposed.get([2, 1]), Some(&6.0));
    Ok(())
}
