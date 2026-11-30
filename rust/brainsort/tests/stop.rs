//! The sorts that can be stopped (`*_until`). A check that says stop on its
//! (N+1)-th call, for every N from 0 to the number of asks a whole sort
//! makes: on every entry point, on key types of every record layout and
//! route, on the ten input patterns, at sizes on both sides of every
//! threshold. Each run checks what a stop leaves: a permutation of the
//! input, nothing dropped during the sort, every element dropped exactly
//! once after it, the check not asked again after it said stop, and a
//! finished sort equal to the stable reference. The bound itself is
//! counted in `budget.rs`.
mod common;
use brainsort::{Desc, Stopped};
use common::*;
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

// ---- elements that count their drops ------------------------------------------------------

thread_local! {
    static DROPS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}
fn reset_drops(n: usize) {
    DROPS.with(|d| {
        let mut d = d.borrow_mut();
        d.clear();
        d.resize(n, 0);
    })
}
fn drops() -> Vec<u8> {
    DROPS.with(|d| d.borrow().clone())
}
/// Counts its drop in DROPS[id].
#[derive(Debug)]
struct Token(u32);
impl Drop for Token {
    fn drop(&mut self) {
        DROPS.with(|d| {
            let mut d = d.borrow_mut();
            if let Some(c) = d.get_mut(self.0 as usize) {
                *c = c.saturating_add(1);
            }
        })
    }
}

/// An element with a key, an id and a destructor.
#[derive(Debug)]
struct Item<K> {
    key: K,
    id: u32,
    _t: Token,
}
/// An element of 4 + 4 + 4 + P bytes ordered by `key`, with a destructor:
/// past 16 bytes the comparator sort runs on indices, past 64 the nearly
/// sorted route too.
#[derive(Debug)]
struct Wide<const P: usize> {
    key: i32,
    id: u32,
    _pad: [u8; P],
    _t: Token,
}
/// A key type of the caller's with a destructor: `sort_until` on it takes
/// the records and the permutation of the elements.
#[derive(Debug)]
struct Bare {
    k: u32,
    id: u32,
    _t: Token,
}
brainsort::fixed_key!(Bare, 32, |b| b.k as u64);

/// Plain elements for the inferred comparator sort.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Row {
    key: i32,
    id: u32,
}
// SAFETY: two 4-byte fields, no padding.
unsafe impl brainsort::PlainBytes for Row {}
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct BigRow {
    key: f64,
    id: u32,
    pad: [u8; 60],
}
// SAFETY: 8 + 4 + 60 bytes, no padding (alignment 8, size 72).
unsafe impl brainsort::PlainBytes for BigRow {}

// One instantiation of each sort per element and key type: the key
// functions, comparators and checks go in as trait objects (each closure
// would otherwise instantiate the whole sort again, and the compile of this
// test runs next to the others on a 16 GB runner).
fn until<T: brainsort::Key>(v: &mut [T], stop: &mut dyn FnMut() -> bool) -> Result<(), Stopped> {
    brainsort::sort_until(v, stop)
}
fn until_by_key<E, K: brainsort::Key>(v: &mut [E], key: &mut dyn FnMut(&E) -> K, stop: &mut dyn FnMut() -> bool) -> Result<(), Stopped> {
    brainsort::sort_by_key_until(v, key, stop)
}
fn until_by<E>(v: &mut [E], cmp: &mut dyn FnMut(&E, &E) -> Ordering, stop: &mut dyn FnMut() -> bool) -> Result<(), Stopped> {
    brainsort::sort_by_until(v, cmp, stop)
}
fn until_inferred<E: brainsort::PlainBytes>(v: &mut [E], cmp: &mut dyn FnMut(&E, &E) -> Ordering, stop: &mut dyn FnMut() -> bool) -> Result<(), Stopped> {
    brainsort::sort_by_inferred_until(v, cmp, stop)
}

fn hash_of<T: Hash + ?Sized>(t: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

// ---- the sweep ----------------------------------------------------------------------------

/// A sort under test, given the check.
type SortFn<'a, E> = &'a dyn Fn(&mut [E], &mut dyn FnMut() -> bool) -> Result<(), Stopped>;

/// One entry point on one input.
struct Case<'a, E> {
    what: String,
    /// A fresh copy of the input.
    fresh: &'a dyn Fn() -> Vec<E>,
    /// The sort under test, with the check it is given.
    sort: SortFn<'a, E>,
    /// What identifies an element: its id, or its bits for plain keys.
    fp: &'a dyn Fn(&E) -> u64,
    /// The stable reference order, as identities.
    expected: Vec<u64>,
    /// The elements count their drops.
    tokens: bool,
}

/// The values of N to stop after: every one from 0 to the whole sort's
/// asks (under Miri, the first and last few and a spread between them).
fn stop_points(total: usize) -> Vec<usize> {
    if cfg!(miri) && total > 5 {
        return vec![0, 1, total / 3, 2 * total / 3, total - 1, total];
    }
    (0..=total).collect()
}

/// Under Miri, which interprets, one key type per record layout and route.
fn under_miri(name: &str) -> bool {
    !cfg!(miri) || ["i32", "f64", "String", "u32", "(u32, String)", "Desc<u64>"].contains(&name)
}

fn sweep<E>(c: &Case<E>) {
    let mut sorted_ids = c.expected.clone();
    sorted_ids.sort_unstable();
    // the whole sort: how many asks it makes
    let mut v = (c.fresh)();
    let n = v.len();
    if c.tokens {
        reset_drops(n);
    }
    let asks = Cell::new(0usize);
    let r = (c.sort)(&mut v, &mut || {
        asks.set(asks.get() + 1);
        false
    });
    assert_eq!(r, Ok(()), "{}: a check that never stops", c.what);
    assert!(v.iter().map(|e| (c.fp)(e)).eq(c.expected.iter().copied()), "{}: not the stable order", c.what);
    drop(v);
    let total = asks.get();
    if n > brainsort_small_sort() {
        assert!(total >= 1, "{}: a sort with a pass asks before it", c.what);
    }
    for stop_after in stop_points(total) {
        let mut v = (c.fresh)();
        if c.tokens {
            reset_drops(n);
        }
        let calls = Cell::new(0usize);
        let r = (c.sort)(&mut v, &mut || {
            let k = calls.get() + 1;
            calls.set(k);
            k > stop_after
        });
        let ctx = format!("{}: stop after {stop_after} of {total} asks", c.what);
        if stop_after < total {
            assert_eq!(r, Err(Stopped), "{ctx}: the stop is honoured");
            assert_eq!(calls.get(), stop_after + 1, "{ctx}: not asked again after it said stop");
        } else {
            assert_eq!(r, Ok(()), "{ctx}: finishes");
            assert_eq!(calls.get(), total, "{ctx}: the same asks as the whole sort");
            assert!(v.iter().map(|e| (c.fp)(e)).eq(c.expected.iter().copied()), "{ctx}: not the stable order");
        }
        let mut ids: Vec<u64> = v.iter().map(|e| (c.fp)(e)).collect();
        ids.sort_unstable();
        assert!(ids == sorted_ids, "{ctx}: not a permutation of the input");
        if c.tokens {
            assert!(drops().iter().all(|&d| d == 0), "{ctx}: an element was dropped during the sort");
            drop(v);
            assert!(drops().iter().all(|&d| d == 1), "{ctx}: an element was not dropped exactly once");
        }
    }
}

fn brainsort_small_sort() -> usize {
    32
}

/// Sizes on both sides of every threshold: the small sort (32), the run
/// pass of the comparator sort (512), the split and the sample (1024), the
/// split merges (2048 + 2048), the key inference and the stop budget
/// (4096); then sizes of several budgets. Miri and quick runs keep the
/// small ones; release builds add larger ones.
fn sizes() -> Vec<usize> {
    if cfg!(miri) {
        return vec![0, 2, 33, 300];
    }
    let mut s = vec![0, 1, 2, 3, 31, 32, 33, 34, 63, 64, 65, 100, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8193];
    if quick() {
        s.retain(|&n| n <= 4097);
    } else if !cfg!(debug_assertions) {
        s.extend([12_289, 40_000, 100_000]);
    }
    s
}
fn patterns() -> &'static [&'static str] {
    if cfg!(miri) { &["random", "nearly_sorted", "small_range"] } else { &PATTERNS }
}

/// The stable reference order of tagged elements, as ids.
fn reference<K: Natural>(input: &[Tagged<K>]) -> Vec<u64> {
    let mut r: Vec<&Tagged<K>> = input.iter().collect();
    r.sort_by(|a, b| a.key.natural_cmp(&b.key));
    r.iter().map(|t| t.id as u64).collect()
}
/// The stable reference order of plain keys, as `fp`.
fn reference_plain<K: Natural + Clone>(keys: &[K], fp: impl Fn(&K) -> u64) -> Vec<u64> {
    let mut r = keys.to_vec();
    r.sort_by(|a, b| a.natural_cmp(b));
    r.iter().map(fp).collect()
}

// ---- the entry points ----------------------------------------------------------------------

/// `sort_until` on plain keys: the keys-only routes and their prescan.
fn plain_keys<K: Gen + Clone + Natural + brainsort::Key + std::fmt::Debug>(name: &str, fp: fn(&K) -> u64) {
    if !under_miri(name) {
        return;
    }
    for &pattern in patterns() {
        for n in sizes() {
            let keys: Vec<K> = make_input::<K>(pattern, n, 101 + n as u64, &mut Pool).into_iter().map(|t| t.key).collect();
            sweep(&Case {
                what: format!("sort_until {name}/{pattern} n={n}"),
                fresh: &|| keys.clone(),
                sort: &|v, stop| until(v, stop),
                fp: &|k| fp(k),
                expected: reference_plain(&keys, fp),
                tokens: false,
            });
        }
    }
}

#[test]
fn sort_until_on_plain_keys() {
    plain_keys::<i32>("i32", |k| *k as u32 as u64);
    plain_keys::<u64>("u64", |k| *k);
    plain_keys::<f64>("f64", |k| k.to_bits());
    plain_keys::<f32>("f32", |k| k.to_bits() as u64);
    plain_keys::<(u64, u64)>("(u64, u64)", hash_of);
    plain_keys::<String>("String", hash_of);
}

#[test]
fn sort_until_on_keys_with_destructors() {
    for &pattern in patterns() {
        for n in sizes() {
            let input = make_input::<u32>(pattern, n, 7 + n as u64, &mut Pool);
            sweep(&Case {
                what: format!("sort_until Bare/{pattern} n={n}"),
                fresh: &|| input.iter().map(|t| Bare { k: t.key, id: t.id, _t: Token(t.id) }).collect(),
                sort: &|v, stop| until(v, stop),
                fp: &|e: &Bare| e.id as u64,
                expected: reference(&input),
                tokens: true,
            });
        }
    }
}

/// `sort_by_key_until` with owned keys and `sort_by_key_ref_until` with
/// borrowed ones, on elements with destructors.
fn by_key<K: Gen + Clone + Natural + brainsort::Key + std::fmt::Debug>(name: &str, by_ref: bool) {
    if !under_miri(name) {
        return;
    }
    for &pattern in patterns() {
        for n in sizes() {
            let input = make_input::<K>(pattern, n, 3 + n as u64, &mut Pool);
            let fresh = || input.iter().map(|t| Item { key: t.key.clone(), id: t.id, _t: Token(t.id) }).collect::<Vec<_>>();
            sweep(&Case {
                what: format!("sort_by_key_until {name}/{pattern} n={n}"),
                fresh: &fresh,
                sort: &|v, stop| until_by_key(v, &mut |e: &Item<K>| e.key.clone(), stop),
                fp: &|e: &Item<K>| e.id as u64,
                expected: reference(&input),
                tokens: true,
            });
            if by_ref {
                sweep(&Case {
                    what: format!("sort_by_key_ref_until {name}/{pattern} n={n}"),
                    fresh: &fresh,
                    sort: &|v, stop| brainsort::sort_by_key_ref_until(v, |e| &e.key, stop),
                    fp: &|e: &Item<K>| e.id as u64,
                    expected: reference(&input),
                    tokens: true,
                });
            }
        }
    }
}

#[test]
fn sort_by_key_until_32_bit_records() {
    by_key::<u32>("u32", true);
}
#[test]
fn sort_by_key_until_64_bit_records() {
    by_key::<i64>("i64", false);
    by_key::<Desc<u64>>("Desc<u64>", false);
}
#[test]
fn sort_by_key_until_string_records() {
    by_key::<String>("String", true); // by value: the keys are kept for the sort
    by_key::<Desc<String>>("Desc<String>", false);
}
#[test]
fn sort_by_key_until_composite_records() {
    by_key::<(u32, String)>("(u32, String)", false);
}

/// `sort_by_until` on elements of three sizes, with destructors.
#[test]
fn sort_by_until() {
    fn case<E>(name: &str, make: impl Fn(&Tagged<i32>) -> E, key: impl Fn(&E) -> i32 + Copy, id: impl Fn(&E) -> u32 + Copy) {
        let mut sizes = sizes();
        if cfg!(miri) {
            sizes.push(600); // the natural runs start at 512
        }
        for &pattern in patterns() {
            for &n in &sizes {
                let input = make_input::<i32>(pattern, n, 5 + n as u64, &mut Pool);
                sweep(&Case {
                    what: format!("sort_by_until {name}/{pattern} n={n}"),
                    fresh: &|| input.iter().map(&make).collect(),
                    sort: &|v, stop| until_by(v, &mut |a, b| key(a).cmp(&key(b)), stop),
                    fp: &|e| id(e) as u64,
                    expected: reference(&input),
                    tokens: true,
                });
            }
        }
    }
    case("12 bytes", |t| Item { key: t.key, id: t.id, _t: Token(t.id) }, |e| e.key, |e| e.id);
    case("52 bytes", |t| Wide::<40> { key: t.key, id: t.id, _pad: [t.id as u8; 40], _t: Token(t.id) }, |e| e.key, |e| e.id);
    case("112 bytes", |t| Wide::<100> { key: t.key, id: t.id, _pad: [t.id as u8; 100], _t: Token(t.id) }, |e| e.key, |e| e.id);
}

/// `sort_by_inferred_until`: a comparator the inference finds a window for,
/// one it cannot (the comparison sort takes over), on plain elements.
#[test]
fn sort_by_inferred_until() {
    for &pattern in patterns() {
        for n in sizes() {
            let input = make_input::<i32>(pattern, n, 9 + n as u64, &mut Pool);
            let rows: Vec<Row> = input.iter().map(|t| Row { key: t.key, id: t.id }).collect();
            sweep(&Case {
                what: format!("sort_by_inferred_until Row/{pattern} n={n}"),
                fresh: &|| rows.clone(),
                sort: &|v, stop| until_inferred(v, &mut |a: &Row, b: &Row| a.key.cmp(&b.key), stop),
                fp: &|e| e.id as u64,
                expected: reference(&input),
                tokens: false,
            });
            // coarser than the window: the classes go back to input order
            let coarse = |a: &Row, b: &Row| (a.key >> 4).cmp(&(b.key >> 4));
            let mut exp: Vec<&Row> = rows.iter().collect();
            exp.sort_by(|a, b| coarse(a, b));
            sweep(&Case {
                what: format!("sort_by_inferred_until Row>>4/{pattern} n={n}"),
                fresh: &|| rows.clone(),
                sort: &|v, stop| until_inferred(v, &mut |a: &Row, b: &Row| coarse(a, b), stop),
                fp: &|e| e.id as u64,
                expected: exp.iter().map(|r| r.id as u64).collect(),
                tokens: false,
            });
            // no window: a comparator on the key's square
            let sq = |a: &Row, b: &Row| ((a.key as i64) * (a.key as i64)).cmp(&((b.key as i64) * (b.key as i64)));
            let mut exp: Vec<&Row> = rows.iter().collect();
            exp.sort_by(|a, b| sq(a, b));
            sweep(&Case {
                what: format!("sort_by_inferred_until Row^2/{pattern} n={n}"),
                fresh: &|| rows.clone(),
                sort: &|v, stop| until_inferred(v, &mut |a: &Row, b: &Row| sq(a, b), stop),
                fp: &|e| e.id as u64,
                expected: exp.iter().map(|r| r.id as u64).collect(),
                tokens: false,
            });
            let big: Vec<BigRow> = input.iter().map(|t| BigRow { key: t.key as f64 * 0.5, id: t.id, pad: [0; 60] }).collect();
            sweep(&Case {
                what: format!("sort_by_inferred_until BigRow/{pattern} n={n}"),
                fresh: &|| big.clone(),
                sort: &|v, stop| until_inferred(v, &mut |a: &BigRow, b: &BigRow| a.key.total_cmp(&b.key), stop),
                fp: &|e| e.id as u64,
                expected: reference(&input),
                tokens: false,
            });
        }
    }
}

/// A comparator that is not an order, stopped anywhere: still a
/// permutation, every element dropped once. The standard library's small
/// sort, which sorts the base runs, may answer such a comparator with the
/// panic it documents for it; that panic is the only one tolerated.
#[test]
fn a_comparator_that_is_not_an_order() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let n = if cfg!(miri) { 600 } else { 6000 };
    /// The sort with a comparator answering at random; the asks it made.
    fn run(v: &mut [Item<i32>], stop_after: usize) -> usize {
        let calls = Cell::new(0usize);
        let mut s = 0x9E37u64;
        let r = catch_unwind(AssertUnwindSafe(|| {
            until_by(
                v,
                &mut |_, _| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    [Ordering::Less, Ordering::Equal, Ordering::Greater][(s >> 40) as usize % 3]
                },
                &mut || {
                    calls.set(calls.get() + 1);
                    calls.get() > stop_after
                },
            )
        }));
        if let Err(e) = r {
            let msg = e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_default();
            assert!(msg.contains("total order"), "an unexpected panic: {msg}");
        }
        calls.get()
    }
    for &pattern in patterns() {
        let input = make_input::<i32>(pattern, n, 77, &mut Pool);
        let fresh = || input.iter().map(|t| Item { key: t.key, id: t.id, _t: Token(t.id) }).collect::<Vec<_>>();
        let all: Vec<u32> = (0..n as u32).collect();
        let total = run(&mut fresh(), usize::MAX);
        for stop_after in stop_points(total) {
            let mut v = fresh();
            reset_drops(n);
            run(&mut v, stop_after);
            let mut ids: Vec<u32> = v.iter().map(|e| e.id).collect();
            ids.sort_unstable();
            assert_eq!(ids, all, "{pattern}: stop after {stop_after}: a permutation");
            assert!(drops().iter().all(|&d| d == 0), "{pattern}: stop after {stop_after}: nothing dropped during the sort");
            drop(v);
            assert!(drops().iter().all(|&d| d == 1), "{pattern}: stop after {stop_after}: every element dropped once");
        }
    }
}

/// A key function, comparator or check that panics in a sort that can be
/// stopped keeps today's guarantee: every element in the slice, once.
#[test]
fn panics_keep_every_element() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let n = if cfg!(miri) { 300 } else { 20_000 };
    for &pattern in patterns() {
        let input = make_input::<u32>(pattern, n, 13, &mut Pool);
        let fresh = || input.iter().map(|t| Item { key: t.key, id: t.id, _t: Token(t.id) }).collect::<Vec<Item<u32>>>();
        let total = {
            let asks = Cell::new(0usize);
            let mut v = fresh();
            until_by(&mut v, &mut |a, b| a.key.cmp(&b.key), &mut || {
                asks.set(asks.get() + 1);
                false
            })
            .unwrap();
            asks.get()
        };
        let points: Vec<usize> = if cfg!(miri) { vec![0, total / 2, total] } else { stop_points(total) };
        for at in points {
            // the check panics on its (at+1)-th call
            for which in ["check", "comparator", "key"] {
                let mut v = fresh();
                reset_drops(n);
                let calls = Cell::new(0usize);
                let cmp_calls = Cell::new(0usize);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let mut stop = || {
                        calls.set(calls.get() + 1);
                        if which == "check" && calls.get() > at {
                            panic!("the check failed");
                        }
                        false
                    };
                    match which {
                        "key" => until_by_key(
                            &mut v,
                            &mut |e: &Item<u32>| {
                                cmp_calls.set(cmp_calls.get() + 1);
                                if cmp_calls.get() > at * 97 {
                                    panic!("the key function failed");
                                }
                                e.key
                            },
                            &mut stop,
                        ),
                        _ => until_by(
                            &mut v,
                            &mut |a, b| {
                                cmp_calls.set(cmp_calls.get() + 1);
                                if which == "comparator" && cmp_calls.get() > at * 97 {
                                    panic!("the comparator failed");
                                }
                                a.key.cmp(&b.key)
                            },
                            &mut stop,
                        ),
                    }
                }));
                let mut ids: Vec<u32> = v.iter().map(|e| e.id).collect();
                ids.sort_unstable();
                assert!(ids.iter().enumerate().all(|(i, &id)| id == i as u32), "{pattern}: {which} panicking at {at} ({r:?}): a permutation", r = r.is_err());
                assert!(drops().iter().all(|&d| d == 0), "{pattern}: {which} panicking at {at}: nothing dropped");
                drop(v);
                assert!(drops().iter().all(|&d| d == 1), "{pattern}: {which} panicking at {at}: every element dropped once");
            }
        }
    }
}

/// A sort whose check never stops gives what the sort without a check
/// gives, and so does one that would stop but is never asked (32 elements
/// or fewer).
#[test]
fn the_same_result_as_the_sorts_without_a_check() {
    let n = if cfg!(miri) { 300 } else { 50_000 };
    for &pattern in patterns() {
        let input = make_input::<f64>(pattern, n, 21, &mut Pool);
        let mut a: Vec<f64> = input.iter().map(|t| t.key).collect();
        let mut b = a.clone();
        brainsort::sort(&mut a);
        until(&mut b, &mut || false).unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{pattern}: sort and sort_until");
        let mut c: Vec<Tagged<f64>> = input.clone();
        let mut d = input.clone();
        brainsort::sort_by(&mut c, |x, y| x.key.total_cmp(&y.key));
        until_by(&mut d, &mut |x, y| x.key.total_cmp(&y.key), &mut || false).unwrap();
        assert!(c.iter().zip(&d).all(|(x, y)| x.id == y.id), "{pattern}: sort_by and sort_by_until");
    }
    let mut small: Vec<u32> = (0..32).rev().collect();
    assert_eq!(brainsort::sort_until(&mut small, || true), Ok(()));
    assert!(small.windows(2).all(|w| w[0] <= w[1]));
}
