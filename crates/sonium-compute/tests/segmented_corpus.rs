//! Replay accepted segmented-reduction corpus fixtures through each backend.

// Rust guideline compliant 2026-10-09

use sonium_compute::{Backend, CpuBackend};

#[path = "support/segmented_fixture.rs"]
mod segmented_fixture;

use segmented_fixture::{reference_sums, valid_partition};

const CORPUS: &[&[u8]] = &[
    include_bytes!("../fuzz/corpus/fuzz_segmented/seed"),
    include_bytes!("../fuzz/corpus/fuzz_segmented/bad-count"),
    include_bytes!("../fuzz/corpus/fuzz_segmented/out-of-bounds"),
    include_bytes!("../fuzz/corpus/fuzz_segmented/non-monotone"),
    include_bytes!("../fuzz/corpus/fuzz_segmented/empty-values"),
];

fn replay<B: Backend>(backend: &B) {
    for seed in CORPUS {
        let (values, offsets) = valid_partition(seed);
        let expected = reference_sums(&values, &offsets);
        let mut resident_values = backend.raw_alloc(values.len()).expect("values");
        let mut resident_offsets = backend.raw_alloc(offsets.len()).expect("offsets");
        let mut resident_output = backend.raw_alloc(expected.len()).expect("result");
        backend.try_copy_h2d(&values, &mut resident_values).unwrap();
        backend
            .try_copy_h2d(&offsets, &mut resident_offsets)
            .unwrap();
        let mut output = vec![f64::NAN; expected.len()];
        backend.try_copy_h2d(&output, &mut resident_output).unwrap();
        backend
            .try_segmented_sum(&resident_values, &resident_offsets, &mut resident_output)
            .expect("valid segmented input");
        backend.try_copy_d2h(&resident_output, &mut output).unwrap();
        assert_eq!(output, expected);
    }
}

#[test]
fn cpu_replays_segmented_corpus() {
    replay(&CpuBackend::new());
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_replays_segmented_corpus() {
    let backend = match sonium_compute::CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var_os("SONIUM_REQUIRE_CUDA").is_none(),
                "CUDA required: {error}"
            );
            return;
        }
    };
    let before = backend.runtime_stats();
    replay(&backend);
    let after = backend.runtime_stats();
    assert!(
        after.kernel_launches > before.kernel_launches,
        "expected native CUDA segmented work"
    );
}
