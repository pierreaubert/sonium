#![no_main]

use libfuzzer_sys::fuzz_target;
use sonium_xem::io::{ChunkedBinaryReader, ChunkedBinaryWriter, JsonLinesReader, JsonLinesWriter};
use std::io::{self, Read};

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

const MAX_BYTES: u64 = 128;

fn binary_frames(first: &[u8], second: &[u8]) {
    let mut framed = Vec::new();
    let mut writer = ChunkedBinaryWriter::with_max_chunk_size(&mut framed, MAX_BYTES).unwrap();
    writer.write_chunk(first).unwrap();
    writer.write_chunk(second).unwrap();
    writer.into_inner().unwrap();

    for limit in [1, framed.len()] {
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
        assert_eq!(reader.next_chunk_into(&mut reusable).unwrap(), Some(second));
        assert_eq!(first_owned, first);
        assert_eq!(reader.next_chunk_into(&mut reusable).unwrap(), None);
        assert_eq!(reader.chunks_read(), 2);
        assert_eq!(reader.bytes_read(), (first.len() + second.len()) as u64);

        let truncated = &framed[..framed.len() - 1];
        let mut reader = ChunkedBinaryReader::with_max_chunk_size(
            Fragmented {
                bytes: truncated,
                limit,
            },
            MAX_BYTES,
        )
        .unwrap();
        assert_eq!(reader.next_chunk_into(&mut reusable).unwrap(), Some(first));
        assert_eq!(
            reader.next_chunk_into(&mut reusable).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(reusable.is_empty());
    }

    // Reject a valid large record under a smaller admission limit and
    // resume at the next frame, whose payload remains available.
    if first.len() > second.len() {
        let mut reader =
            ChunkedBinaryReader::with_max_chunk_size(&framed[..], second.len() as u64).unwrap();
        assert_eq!(
            reader.next_chunk().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(reader.next_chunk().unwrap().as_deref(), Some(second));
        assert!(reader.next_chunk().unwrap().is_none());
    }
}

fn json_records(first: u8, second: u8) {
    let mut writer = JsonLinesWriter::new(Vec::new());
    let a = vec![first, 0];
    let b = vec![second, 1];
    writer.write_record(&a).unwrap();
    writer.write_record(&b).unwrap();
    let records = writer.into_inner();
    for limit in [1, records.len()] {
        let mut reader = JsonLinesReader::with_max_record_bytes(
            Fragmented {
                bytes: &records,
                limit,
            },
            32,
        );
        let first_owned = reader.next_record::<Vec<u8>>().unwrap().unwrap();
        let mut reusable = Vec::new();
        let next = reader.next_record_into(&mut reusable).unwrap().unwrap();
        assert_eq!(serde_json::from_slice::<Vec<u8>>(next).unwrap(), b);
        assert_eq!(first_owned, a);
        assert!(reader.next_record_into(&mut reusable).unwrap().is_none());

        // Omit the closing bracket as well as the newline. A complete
        // record without its newline is valid, but incomplete JSON is not.
        let mut truncated = JsonLinesReader::with_max_record_bytes(
            Fragmented {
                bytes: &records[..records.len() - 2],
                limit,
            },
            32,
        );
        assert_eq!(truncated.next_record::<Vec<u8>>().unwrap(), Some(a.clone()));
        assert!(truncated.next_record::<Vec<u8>>().is_err());
        assert!(truncated.next_record::<Vec<u8>>().unwrap().is_none());
    }
}

fuzz_target!(|bytes: &[u8]| {
    let first = &bytes[..bytes.len().min(MAX_BYTES as usize)];
    let first_byte = first.first().copied().unwrap_or_default();
    let second = [first_byte ^ 1];
    binary_frames(first, &second);
    json_records(first_byte, second[0]);

    // Bound arbitrary parser input as well as the valid round trips.
    let mut lines = JsonLinesReader::with_max_record_bytes(first, MAX_BYTES as usize);
    let mut record = Vec::new();
    let _ = lines.next_record_into(&mut record);
});
