//! Fuzz corpus replay and adversarial regression tests for `sonium-xem`.

// Rust guideline compliant 2026-10-09

use sonium_xem::io::{ChunkedBinaryReader, ChunkedBinaryWriter, JsonLinesReader, JsonLinesWriter};
use sonium_xem::{
    AcousticMedium, DensityKgM3, FrequencyHz, LengthM, Point3D, RoomConfig, RoomGeometryConfig,
    RoomMesh, SpeedOfSoundMPerS, SurfaceElement,
};
use std::io::{self, Read};

const STREAMING_CORPUS_SEED: &[u8] = include_bytes!("../fuzz/corpus/streaming_readers/seed");
const MAX_BYTES: u64 = 128;

struct Fragmented<'a> {
    bytes: &'a [u8],
    limit: usize,
}

impl Read for Fragmented<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let limit = out.len().min(self.limit);
        self.bytes.read(&mut out[..limit])
    }
}

fn exercise_streaming_bytes(bytes: &[u8]) {
    let first = &bytes[..bytes.len().min(MAX_BYTES as usize)];
    let first_byte = first.first().copied().unwrap_or_default();
    let second = [first_byte ^ 1];

    let mut framed = Vec::new();
    let mut writer = ChunkedBinaryWriter::with_max_chunk_size(&mut framed, MAX_BYTES).unwrap();
    writer.write_chunk(first).unwrap();
    writer.write_chunk(&second).unwrap();
    writer.into_inner().unwrap();

    for limit in [1, framed.len().max(1)] {
        let mut reader = ChunkedBinaryReader::with_max_chunk_size(
            Fragmented {
                bytes: &framed,
                limit,
            },
            MAX_BYTES,
        )
        .unwrap();
        let mut reusable = Vec::new();
        let first_owned = reader.next_chunk().unwrap().unwrap();
        assert_eq!(first_owned, first);
        assert_eq!(
            reader.next_chunk_into(&mut reusable).unwrap(),
            Some(&second[..])
        );
        assert_eq!(reader.next_chunk_into(&mut reusable).unwrap(), None);
    }

    let mut jw = JsonLinesWriter::new(Vec::new());
    jw.write_record(&vec![first_byte, 0u8]).unwrap();
    let records = jw.into_inner();
    let mut jr = JsonLinesReader::with_max_record_bytes(&records[..], 64);
    let _ = jr.next_record::<Vec<u8>>().unwrap();

    // Arbitrary bytes into both streaming readers must never panic.
    let mut arb_lines = JsonLinesReader::with_max_record_bytes(first, MAX_BYTES as usize);
    let mut buf = Vec::new();
    let _ = arb_lines.next_record_into(&mut buf);

    if let Ok(mut arb_bin) = ChunkedBinaryReader::with_max_chunk_size(bytes, MAX_BYTES) {
        let _ = arb_bin.next_chunk();
    }
}

#[test]
fn replay_streaming_readers_fuzz_corpus_and_adversarial_bytes() {
    exercise_streaming_bytes(STREAMING_CORPUS_SEED);
    for sample in [
        &b""[..],
        &b"\x00"[..],
        &b"\xff\xff\xff\xff\xff\xff\xff\xff"[..],
        &b"{\"broken\": [1, 2"[..],
        &b"\n\n\n\r\n"[..],
    ] {
        exercise_streaming_bytes(sample);
    }
}

#[test]
fn malformed_room_config_json_never_panics() {
    let inputs = [
        "",
        " ",
        "{}",
        "[]",
        "null",
        "{\"schema_version\": 999}",
        "{\"room\": {\"type\": \"rectangular\", \"width\": -1, \"depth\": 2, \"height\": 3}}",
        "{\"room\": {\"type\": \"lshaped\", \"width1\": 2, \"depth1\": 2, \"width2\": 3, \"depth2\": 2, \"height\": 3}}",
        "{\"unknown_key\": true}",
        "\0\x01\x02",
    ];
    for input in inputs {
        assert!(RoomConfig::from_json_checked(input).is_err());
        assert!(RoomConfig::from_json_migrated(input).is_err());
    }
}

#[test]
fn non_finite_and_invalid_domain_values_rejected_gracefully() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(FrequencyHz::try_new(bad).is_err());
        assert!(LengthM::try_new(bad).is_err());
        assert!(DensityKgM3::try_new(bad).is_err());
        assert!(SpeedOfSoundMPerS::try_new(bad).is_err());
        assert!(AcousticMedium::try_new(bad, 343.0, 1.21).is_err());
        assert!(
            RoomGeometryConfig::Rectangular {
                width: bad,
                depth: 4.0,
                height: 3.0,
            }
            .validate()
            .is_err()
        );
    }

    assert!(Point3D::try_new(f64::NAN, 0.0, 0.0).is_err());
    assert!(Point3D::try_new(0.0, f64::INFINITY, 0.0).is_err());

    let empty_mesh = RoomMesh {
        nodes: vec![],
        elements: vec![],
    };
    assert!(empty_mesh.validate().is_err());

    let bad_arity = RoomMesh {
        nodes: vec![Point3D::zero(), Point3D::new(1.0, 0.0, 0.0)],
        elements: vec![SurfaceElement { nodes: vec![0, 1] }],
    };
    assert!(bad_arity.validate().is_err());
}
