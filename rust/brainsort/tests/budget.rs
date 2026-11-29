//! The bound on the work between two asks of the stop check, counted, not
//! timed. The check is a unit budget (`STOP_BLOCK` = 4096 units: an
//! element handled by a pass, a key or comparator call, a count-table
//! entry); these tests count the work independently of that budget and
//! hold every stretch between two asks to it:
//!
//! - the core, run on records through hooks that count every element read
//!   and write, every comparison and every count-table entry, on the
//!   counted (scalar) code;
//! - the public sorts, counting key and comparator calls between two asks;
//! - the permutation, counting its asks per element.
#![cfg(feature = "__internals")]
mod common;
use brainsort::internals::*;
use brainsort::{STOP_BLOCK, Stopped};
use common::*;
use std::cell::Cell;

// ---- the counted core ---------------------------------------------------------------------

thread_local! {
    /// Element reads, element writes, comparisons, count-table entries.
    static WORK: Cell<[u64; 4]> = const { Cell::new([0; 4]) };
}
fn bump(k: usize, by: u64) {
    WORK.with(|w| {
        let mut a = w.get();
        a[k] += by;
        w.set(a);
    })
}
fn work() -> [u64; 4] {
    WORK.with(|w| w.get())
}
struct Count;
impl Hooks for Count {
    const COUNTED: bool = true;
    fn on_read(_p: *const u8, _bytes: usize) {
        bump(0, 1)
    }
    fn on_write(_p: *const u8, _bytes: usize) {
        bump(1, 1)
    }
    fn on_compare(_less: bool) {
        bump(2, 1)
    }
    fn on_table_read(_p: *const u8, _bytes: usize) {
        bump(3, 1)
    }
    fn on_table_write(_p: *const u8, _bytes: usize) {
        bump(3, 1)
    }
    fn on_table_sweep(_p: *const u8, entries: usize, _entry_bytes: usize, read: bool, write: bool) {
        bump(3, entries as u64 * (read as u64 + write as u64))
    }
}

/// The most work of each kind between two asks of one sort, and the asks.
#[derive(Debug, Default, Clone, Copy)]
struct Gaps {
    elements: u64, // reads + writes
    compares: u64,
    table: u64,
    asks: usize,
    n: usize,
}

/// Sorts records through the counted core with a check that never stops,
/// and measures the stretch before every ask and after the last one.
fn counted<R: Elem>(recs: &mut [R]) -> Gaps {
    let last = Cell::new(work());
    let max = Cell::new([0u64; 4]);
    let asks = Cell::new(0usize);
    let note = || {
        let now = work();
        let (l, mut m) = (last.get(), max.get());
        for k in 0..4 {
            m[k] = m[k].max(now[k] - l[k]);
        }
        max.set(m);
        last.set(now);
    };
    {
        let mut poller = Poller::new(|| {
            note();
            asks.set(asks.get() + 1);
            false
        });
        let view = View::<R, Count, DefaultAlloc, _>::with_stop(recs.as_mut_ptr(), recs.len(), poller.handle());
        let mut scratch = Scratch::new();
        brainsort_impl(view, &mut scratch, false, 0).expect("sorted");
    }
    note();
    let m = max.get();
    Gaps { elements: m[0] + m[1], compares: m[2], table: m[3], asks: asks.get(), n: recs.len() }
}

/// What one indivisible step can add past the budget: an insertion sort
/// of 32 records (it starts with units left and is charged after; up to 528
/// reads, writes and comparisons each) or the sample of up to 512 elements
/// a radix part is planned from.
const BASE: u64 = 3 * 528 + 2 * 512;
/// A count table cleared or summed whole: up to 2^16 entries, a read and a
/// write each.
const TABLE: u64 = 2 * 65_536;

/// The work between two asks, held to the budget times the most work a
/// pass does per unit it is charged:
/// - element accesses: 5 per unit, the most being the merge sort of the
///   displaced elements' indices (two index reads, two element reads and
///   an index write per output);
/// - comparisons: 1 per unit (every comparison is a unit of its own);
/// - count-table entries: 4 per unit (a histogram pass that builds the next
///   pass's counts while it scatters reads and writes two entries).
fn check(g: Gaps, what: &str) {
    assert!(g.elements <= 5 * STOP_BLOCK as u64 + BASE, "{what}: {} element accesses between two asks ({g:?})", g.elements);
    assert!(g.compares <= STOP_BLOCK as u64 + BASE, "{what}: {} comparisons between two asks ({g:?})", g.compares);
    assert!(g.table <= 4 * STOP_BLOCK as u64 + TABLE, "{what}: {} table entries between two asks ({g:?})", g.table);
    assert!(g.asks >= 1 || g.n <= 32, "{what}: never asked");
}

fn sizes() -> Vec<usize> {
    if cfg!(miri) {
        vec![300]
    } else if quick() || cfg!(debug_assertions) {
        vec![33, 1025, 5000, 20_000, 70_000]
    } else {
        vec![33, 1025, 5000, 20_000, 70_000, 300_000, 1_000_000]
    }
}

#[test]
fn the_core_asks_at_least_once_per_block() {
    let patterns: &[&str] = if cfg!(miri) { &["random", "nearly_sorted", "small_range"] } else { &PATTERNS };
    let mut worst = Gaps::default();
    let mut keep = |g: Gaps, what: &str| {
        check(g, what);
        if g.elements > worst.elements {
            eprintln!("{what}: {g:?}");
        }
        worst.elements = worst.elements.max(g.elements);
        worst.compares = worst.compares.max(g.compares);
        worst.table = worst.table.max(g.table);
    };
    for &pattern in patterns {
        for n in sizes() {
            let keys = make_input::<u32>(pattern, n, 1 + n as u64, &mut Pool);
            let mut r32: Vec<Rec32> = keys.iter().map(|t| Rec32::build(&t.key, t.id).unwrap()).collect();
            keep(counted(&mut r32), &format!("Rec32 {pattern} n={n}"));
            let keys = make_input::<i64>(pattern, n, 2 + n as u64, &mut Pool);
            let mut r64: Vec<Rec64> = keys.iter().map(|t| Rec64::build(&t.key, t.id).unwrap()).collect();
            keep(counted(&mut r64), &format!("Rec64 {pattern} n={n}"));
            let mut k32: Vec<Key32> = keys.iter().map(|t| Key32::from_radix(((t.key as i32) as u32 ^ 0x8000_0000) as u64)).collect();
            keep(counted(&mut k32), &format!("Key32 {pattern} n={n}"));
            let mut k64: Vec<Key64> = keys.iter().map(|t| Key64::from_radix(t.key as u64 ^ 0x8000_0000_0000_0000)).collect();
            keep(counted(&mut k64), &format!("Key64 {pattern} n={n}"));
            let strs = make_input::<String>(pattern, n.min(100_000), 3 + n as u64, &mut Pool);
            let mut s: Vec<StrRec<false>> = strs.iter().map(|t| StrRec::<false>::build(t.key.as_str(), t.id).unwrap()).collect();
            keep(counted(&mut s), &format!("StrRec {pattern} n={}", strs.len()));
            let comp = make_input::<(u16, String)>(pattern, n.min(100_000), 4 + n as u64, &mut Pool);
            let mut c: Vec<CompRec<(u16, String)>> = comp.iter().map(|t| CompRec::build(&t.key, t.id).unwrap()).collect();
            keep(counted(&mut c), &format!("CompRec {pattern} n={}", comp.len()));
        }
    }
    eprintln!("the most work between two asks: {} element accesses, {} comparisons, {} table entries (the budget is {STOP_BLOCK} units)", worst.elements, worst.compares, worst.table);
}

// ---- the public sorts -----------------------------------------------------------------------

/// The calls of a key function or comparator between two asks, at most.
fn calls_between_asks(sort: impl FnOnce(&Cell<u64>, &mut dyn FnMut() -> bool) -> Result<(), Stopped>) -> (u64, usize) {
    let calls = Cell::new(0u64);
    let (last, max, asks) = (Cell::new(0u64), Cell::new(0u64), Cell::new(0usize));
    let note = || {
        max.set(max.get().max(calls.get() - last.get()));
        last.set(calls.get());
    };
    sort(&calls, &mut || {
        note();
        asks.set(asks.get() + 1);
        false
    })
    .unwrap();
    note();
    (max.get(), asks.get())
}

/// Calls between two asks: a comparator call is a unit of the budget, a
/// comparison of two keys two key calls; a small sort of 32 elements runs
/// whole (at most 496 comparisons).
const SMALL: u64 = 2 * 496;

#[test]
fn key_and_comparator_calls_between_two_asks() {
    let ns: &[usize] = if cfg!(miri) {
        &[600]
    } else if cfg!(debug_assertions) {
        &[5000, 70_000]
    } else {
        &[5000, 400_000]
    };
    let patterns: &[&str] = if cfg!(miri) { &["random", "nearly_sorted"] } else { &PATTERNS };
    for &pattern in patterns {
        for &n in ns {
            let input = make_input::<u64>(pattern, n, 17, &mut Pool);
            let (keys, asks) = calls_between_asks(|calls, stop| {
                let mut v = input.clone();
                brainsort::sort_by_key_until(
                    &mut v,
                    |t| {
                        calls.set(calls.get() + 1);
                        t.key
                    },
                    stop,
                )
            });
            assert!(keys <= 2 * STOP_BLOCK as u64 + SMALL, "sort_by_key_until {pattern} n={n}: {keys} key calls between two asks");
            assert!(asks >= 1);
            let (cmps, _) = calls_between_asks(|calls, stop| {
                let mut v = input.clone();
                brainsort::sort_by_until(
                    &mut v,
                    |a, b| {
                        calls.set(calls.get() + 1);
                        a.key.cmp(&b.key)
                    },
                    stop,
                )
            });
            assert!(cmps <= STOP_BLOCK as u64 + SMALL, "sort_by_until {pattern} n={n}: {cmps} comparator calls between two asks");
            let rows: Vec<[u64; 2]> = input.iter().map(|t| [t.key, t.id as u64]).collect();
            let (cmps, _) = calls_between_asks(|calls, stop| {
                let mut v = rows.clone();
                brainsort::sort_by_inferred_until(
                    &mut v,
                    |a, b| {
                        calls.set(calls.get() + 1);
                        a[0].cmp(&b[0])
                    },
                    stop,
                )
            });
            assert!(cmps <= STOP_BLOCK as u64 + SMALL, "sort_by_inferred_until {pattern} n={n}: {cmps} comparator calls between two asks");
        }
    }
}

// ---- the permutation ------------------------------------------------------------------------

/// The permutation of the elements, the last pass of the record sorts,
/// asks once per block of indices or moves: a gather of n elements at
/// least n / 4096 times, a cycle walk at least once per 4096 indices and
/// moves; and a stop anywhere leaves a permutation, every element dropped
/// once.
#[test]
fn the_permutation_asks_per_block() {
    let n = if cfg!(miri) { 400 } else { 300_000 };
    let mut rng = Rng::new(5);
    // a random permutation, and one that moves only a few elements
    let mut full: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        full.swap(i, rng.next() as usize % (i + 1));
    }
    let mut sparse: Vec<u32> = (0..n as u32).collect();
    for _ in 0..n / 100 {
        let (a, b) = (rng.next() as usize % n, rng.next() as usize % n);
        sparse.swap(a, b);
    }
    for (ix, is_sparse, what) in [(&full, false, "gather"), (&sparse, true, "cycles")] {
        let moved = ix.iter().enumerate().filter(|&(i, &j)| i != j as usize).count();
        let asks = Cell::new(0usize);
        let mut v: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let mut idx = ix.clone();
        {
            let mut poller = Poller::new(|| {
                asks.set(asks.get() + 1);
                false
            });
            permute_by::<String, DefaultAlloc, _>(&mut v, &mut idx, is_sparse, poller.handle()).unwrap();
        }
        assert!(v.iter().zip(ix.iter()).all(|(s, &j)| *s == j.to_string()), "{what}: out[i] = in[ix[i]]");
        // the gather: n indices; the cycles: the index scan of n plus the moves
        let units = if is_sparse { 2 * n + moved } else { n };
        assert!(asks.get() * STOP_BLOCK >= units, "{what}: {} asks for {units} units of work", asks.get());
        assert!(asks.get() <= units / STOP_BLOCK + 3, "{what}: {} asks for {units} units, more than one per block", asks.get());
        let total = asks.get();
        let step = if cfg!(miri) { (total / 5).max(1) } else { 1 };
        for stop_after in (0..=total).step_by(step) {
            let mut v: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            let mut idx = ix.clone();
            let calls = Cell::new(0usize);
            let r = {
                let mut poller = Poller::new(|| {
                    calls.set(calls.get() + 1);
                    calls.get() > stop_after
                });
                permute_by::<String, DefaultAlloc, _>(&mut v, &mut idx, is_sparse, poller.handle())
            };
            assert_eq!(r.is_err(), stop_after < total, "{what}: stop after {stop_after} of {total}");
            let mut got: Vec<usize> = v.iter().map(|s| s.parse().unwrap()).collect();
            got.sort_unstable();
            assert!(got.iter().enumerate().all(|(i, &x)| i == x), "{what}: stop after {stop_after}: a permutation");
        }
    }
}
