use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::Cursor;
use std::time::Duration;

use seq_io::fastq::{self, Record};
use seq_io::parallel::{read_parallel, read_parallel_unordered};

/// FASTQ with `n` records whose ids are the decimal indices `0..n`.
fn indexed_fastq(n: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..n {
        v.extend_from_slice(format!("@{i}\nACGT\n+\nIIII\n").as_bytes());
    }
    v
}

fn record_ids(rset: &fastq::RecordSet) -> Vec<usize> {
    rset.into_iter()
        .map(|r| r.id().unwrap().parse().unwrap())
        .collect()
}

/// A small buffer forces many small record sets, and a random per-batch sleep
/// makes them finish in scrambled order. Ordered output must still be exactly
/// `0..N` regardless of which batch completes first.
#[test]
fn ordered_output_survives_jittered_completion() {
    const N: usize = 2000;
    let reader = fastq::Reader::with_capacity(Cursor::new(indexed_fastq(N)), 64);
    let entropy = RandomState::new();

    let mut ids: Vec<usize> = Vec::new();
    read_parallel(
        reader,
        4,
        8,
        |rset: &mut fastq::RecordSet| {
            let ids = record_ids(rset);
            // Random, batch-dependent sleep -> scrambles completion order.
            let mut h = entropy.build_hasher();
            h.write_usize(*ids.first().unwrap_or(&0));
            std::thread::sleep(Duration::from_micros(h.finish() % 500));
            ids
        },
        |rsets| {
            while let Some(res) = rsets.next() {
                ids.extend(res.unwrap().1);
            }
        },
    );

    assert_eq!(ids, (0..N).collect::<Vec<_>>());
}

/// The unordered path may return batches in any order, but must still return
/// every record exactly once.
#[test]
fn unordered_returns_every_record() {
    const N: usize = 1500;
    let reader = fastq::Reader::with_capacity(Cursor::new(indexed_fastq(N)), 64);

    let mut ids: Vec<usize> = Vec::new();
    read_parallel_unordered(
        reader,
        4,
        8,
        |rset: &mut fastq::RecordSet| record_ids(rset),
        |rsets| {
            while let Some(res) = rsets.next() {
                ids.extend(res.unwrap().1);
            }
        },
    );

    ids.sort_unstable();
    assert_eq!(ids, (0..N).collect::<Vec<_>>());
}

/// A parse error part-way through must surface only after every record that
/// preceded it has been yielded in order, even under scrambled completion.
#[test]
fn ordered_yields_good_records_before_error() {
    const K: usize = 1000;
    let mut data = indexed_fastq(K);
    data.extend_from_slice(b"@bad\nACGT\n"); // truncated record -> parse error
    let reader = fastq::Reader::with_capacity(Cursor::new(data), 64);
    let entropy = RandomState::new();

    let mut ids: Vec<usize> = Vec::new();
    let mut got_err = false;
    read_parallel(
        reader,
        4,
        8,
        |rset: &mut fastq::RecordSet| {
            let ids = record_ids(rset);
            let mut h = entropy.build_hasher();
            h.write_usize(*ids.first().unwrap_or(&0));
            std::thread::sleep(Duration::from_micros(h.finish() % 500));
            ids
        },
        |rsets| {
            while let Some(res) = rsets.next() {
                match res {
                    Ok((_rset, batch)) => ids.extend(batch),
                    Err(_) => {
                        got_err = true;
                        break;
                    }
                }
            }
        },
    );

    assert!(got_err, "expected the parse error to surface");
    assert_eq!(ids, (0..K).collect::<Vec<_>>());
}
