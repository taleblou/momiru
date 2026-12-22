// SPDX-FileCopyrightText: 2026 Morteza Taleblou
// SPDX-FileCopyrightText: 2026 Mitra Daneshmand
// SPDX-License-Identifier: MIT

use super::*;

const fn f32_tensor(id: TensorId, shape: StaticShape) -> TensorSpec {
    let mut strides = [0isize; MAX_RANK];
    let mut stride = 1isize;
    let mut axis = shape.rank();
    while axis > 0 {
        axis -= 1;
        strides[axis] = stride;
        let dim = match shape.dim(axis) {
            Some(dim) => dim as isize,
            None => 0,
        };
        stride *= dim;
    }
    TensorSpec {
        id,
        shape,
        dtype: DType::F32,
        role: TensorRole::Data,
        layout: TensorLayout {
            kind: LayoutKind::RowMajorContiguous,
            strides,
            block: [0; MAX_RANK],
            alignment_bytes: 4,
        },
        accuracy: AccuracyContract::StrictFp32,
        tolerance: NumericalTolerance {
            max_abs_error_f32_bits: 0,
            max_rel_error_f32_bits: 0,
        },
        reuse: ReusePattern::SingleUse,
        sparsity: SparsitySpec {
            pattern: SparsityPattern::Dense,
            block_m: 0,
            block_n: 0,
            metadata_tensor: None,
        },
        quantization: QuantizationSpec {
            kind: QuantizationKind::None,
            granularity: ScaleGranularity::None,
            axis0: 0,
            axis1: 0,
            block0: 0,
            block1: 0,
            scale_tensor: None,
            secondary_scale_tensor: None,
            zero_point_tensor: None,
        },
    }
}

// Exercise the actual canonical graph checker (not only an operation
// enum whitelist). Runtime hardware/binding admission has separate tests.
fn validate_single_node(
    tensors: &'static [TensorSpec],
    node: &'static CanonicalNode,
) -> Result<(), PlanError> {
    let graph = CanonicalWorkload {
        graph: CanonicalStaticDataflow {
            tensors,
            nodes: core::slice::from_ref(node),
        },
        hardware: super::super::target::HardwareContract::canonical(None, &[]),
        memory_topology: MemoryTopologyContract {
            host_numa_nodes: &[],
            host_numa_distances: &[],
            gpu_device_ordinals: &[],
            peer_access: &[],
            supports_pinned_host_memory: false,
            supports_mapped_host_memory: false,
            supports_unified_memory: false,
        },
        execution_topology: ExecutionTopologyContract {
            cpu_enabled: false,
            gpu_device_ordinals: &[],
            allow_cpu_gpu_partitioned: false,
            allow_cpu_gpu_pipeline: false,
        },
    };
    // Isolate semantic graph validation from hardware placement. A real
    // FrozenExecutionPlan also needs a supported CPU artifact and ABI.
    graph.validate_graph()
}

macro_rules! graph_result {
    ($operation:expr, $input:expr, $output:expr) => {{
        static TENSORS: [TensorSpec; 2] = [f32_tensor(0, $input), f32_tensor(1, $output)];
        static NODES: [CanonicalNode; 1] = [CanonicalNode {
            id: 0,
            operation: $operation,
            dependencies: &[],
            inputs: &[0],
            outputs: &[1],
        }];
        validate_single_node(&TENSORS, &NODES[0])
    }};
}

const fn normalization(
    kind: NormalizationKind,
    axes: u8,
    channel_axis: u8,
    groups: u32,
) -> Operation {
    Operation::Normalization(NormalizationSpec {
        kind,
        axes: AxisMask(axes),
        epsilon_f32_bits: 1e-5_f32.to_bits(),
        channel_axis,
        groups,
    })
}

#[test]
fn softmax_and_all_six_f32_normalizations_reach_canonical_graph() {
    const SHAPE: StaticShape = StaticShape::Rank3([2, 4, 3]);
    assert_eq!(
        graph_result!(
            Operation::Softmax {
                axis: 2,
                log: false
            },
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(Operation::Softmax { axis: 2, log: true }, SHAPE, SHAPE),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::LayerNorm, 0b100, 0, 0),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::RmsNorm, 0b100, 0, 0),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::L2Norm, 0b100, 0, 0),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::BatchNorm, 0b101, 1, 0),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::InstanceNorm, 0b100, 1, 0),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::GroupNorm, 0b110, 1, 2),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
}

#[test]
fn high_rank_axes_and_empty_batch_do_not_change_f32_shape_contract() {
    const SHAPE: StaticShape = StaticShape::Rank8([1, 2, 1, 1, 1, 1, 1, 3]);
    const EMPTY_BATCH: StaticShape = StaticShape::Rank3([0, 4, 3]);
    assert_eq!(
        graph_result!(
            Operation::Softmax {
                axis: 7,
                log: false
            },
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::LayerNorm, 0b1000_0000, 0, 0),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::GroupNorm, 0b1111_1110, 1, 2),
            SHAPE,
            SHAPE
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            Operation::Softmax { axis: 2, log: true },
            EMPTY_BATCH,
            EMPTY_BATCH
        ),
        Ok(())
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::GroupNorm, 0b110, 1, 2),
            EMPTY_BATCH,
            EMPTY_BATCH
        ),
        Ok(())
    );
}

#[test]
fn admitted_f32_ops_still_reject_invalid_axes_or_changed_shape() {
    const SHAPE: StaticShape = StaticShape::Rank3([2, 4, 3]);
    const CHANGED: StaticShape = StaticShape::Rank3([2, 4, 2]);
    assert_eq!(
        graph_result!(
            Operation::Softmax {
                axis: 3,
                log: false
            },
            SHAPE,
            SHAPE
        ),
        Err(PlanError::InvalidOperationSpec)
    );
    assert_eq!(
        graph_result!(Operation::Softmax { axis: 2, log: true }, SHAPE, CHANGED),
        Err(PlanError::InvalidOperationSpec)
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::BatchNorm, 0b100, 1, 0),
            SHAPE,
            SHAPE
        ),
        Err(PlanError::InvalidOperationSpec)
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::InstanceNorm, 0b101, 1, 0),
            SHAPE,
            SHAPE
        ),
        Err(PlanError::InvalidOperationSpec)
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::GroupNorm, 0b110, 1, 3),
            SHAPE,
            SHAPE
        ),
        Err(PlanError::InvalidOperationSpec)
    );
    assert_eq!(
        graph_result!(
            normalization(NormalizationKind::LayerNorm, 0b100, 0, 0),
            SHAPE,
            CHANGED
        ),
        Err(PlanError::InvalidOperationSpec)
    );
    // Scope reduction is intentional: unsafe Cast remains rejected.
    assert_eq!(
        graph_result!(Operation::Cast, SHAPE, SHAPE),
        Err(PlanError::InvalidOperationSpec)
    );
}
