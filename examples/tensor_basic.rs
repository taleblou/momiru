// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

//! Generic runtime-rank host tensor example.

use momiru::tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = Tensor::from_vec([2, 3], vec![0_i64, 1, 2, 3, 4, 5])?;
    values[[1, 2]] = 42;
    assert_eq!(values[[1, 2]], 42);

    let reversed = values.view().flip(1)?;
    assert_eq!(*reversed.get([1, 0])?, 42);
    assert_eq!(reversed.layout().checked_offset([1, 0])?, 5);
    Ok(())
}
