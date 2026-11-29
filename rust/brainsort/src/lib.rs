//! brainsort: a stable sort for keys that map to an ordered integer:
//! numbers, strings, dates, ids. It avoids comparing keys wherever the key
//! type allows it and does less work when the input already has structure.
//!
//! ```
//! let mut v = vec![3, 1, 2];
//! brainsort::sort(&mut v);                                 // stable, by value
//! assert_eq!(v, [1, 2, 3]);
//!
//! struct Row { id: u64, name: String, score: f64 }
//! let mut rows = vec![Row { id: 2, name: "b".into(), score: 1.5 }, Row { id: 1, name: "a".into(), score: 2.5 }];
//! brainsort::sort_by_key(&mut rows, |r| r.id);              // by a key
//! brainsort::sort_by_key_ref(&mut rows, |r| r.name.as_str());   // by a borrowed key
//! brainsort::sort_by_key(&mut rows, |r| (r.id, brainsort::Desc(r.score)));
//! brainsort::sort_by(&mut rows, |a, b| a.name.cmp(&b.name));   // a comparator
//! assert_eq!(rows[0].name, "a");
//! let mut v = vec![3i64, 1, 2];
//! brainsort::sort_by_inferred(&mut v, |a, b| b.cmp(a));     // a comparator whose key is inferred
//! assert_eq!(v, [3, 2, 1]);
//! ```
//!
//! Every sort is stable. Keys can be any integer, `bool`, `char`, `f32`,
//! `f64`, `Duration`, raw pointer, `str`, `String`, `[u8]`, `Vec<u8>`,
//! `CStr`, `OsStr`, `Path` and their owned forms, a tuple or array of those,
//! or [`Desc`] for a reversed order; your own key type implements
//! [`Key`] (see [`fixed_key!`] and [`bytes_key!`]). Elements can be
//! anything: they are permuted once, after the keys were sorted. A
//! comparator gets a comparison sort from [`sort_by`], or the radix sort
//! from [`sort_by_inferred`] when it turns out to be the order of a window
//! of the element.
//!
//! # How it sorts
//!
//! One pass over the keys comes first, before anything is built: it counts
//! descents and ascents and stops as soon as they prove the input
//! unordered. Sorted input returns at once; reversed input is reversed in
//! place with equal keys kept in their order; nearly sorted input (at most
//! one descent in sixteen) is fixed in place when the elements are at most
//! 16 bytes, by pulling out the few displaced elements, sorting them and
//! merging them back. Plain slices of 32- and 64-bit numbers take this pass
//! with AVX2.
//!
//! Everything else goes through records: an array of small records, one
//! per element, holding the radix form of the key and the original index.
//! The records are sorted by the core algorithm (a scout pass that picks
//! between reversal, merging a few runs, the displaced-element route and
//! the radix route; the radix route samples the keys, splits at the
//! median, chooses a plan per part and verifies it while counting), then
//! the elements are permuted once. Keys of up to 32 bits become 8-byte
//! records, up to 64 bits 16-byte records, a string a 16-byte
//! pointer-and-length record, anything else a composite record sorted
//! chunk by chunk. A plain slice of numbers or pointers needs no index:
//! the keys themselves are sorted, 4 or 8 bytes per element, and written
//! back (the two zeros of an `f32` or `f64` share a key and are put back by
//! their rank among the zeros).
//!
//! # Floating point
//!
//! `-0.0` and `+0.0` compare equal (and stay in input order); a NaN with the
//! sign bit clear sorts after `+inf`, one with it set before `-inf`, ordered
//! by payload. This is a total order, so no input is unsafe; it is not
//! `f64::total_cmp`, which orders `-0.0` before `+0.0`.
//!
//! # Memory, failure, limits
//!
//! - **Memory.** n records of 8, 16 or more bytes (8 for a plain slice of
//!   64-bit numbers, which needs no index), plus the algorithm's scratch
//!   of about n/2 records on full-entropy input, plus count tables
//!   of at most 64 KiB (about 400 KiB for a part that is scattered beyond
//!   the cache). Elements are permuted through a buffer of n elements, or
//!   in place through cycles if that buffer cannot be allocated. Sorted and
//!   reversed input, and nearly sorted small elements, need no memory
//!   beyond the displaced elements.
//! - **Memory is kept.** Freed blocks of 64 KiB and more are kept, up to
//!   32 MiB in total, for the next sort of the process; fresh pages cost
//!   more than a sort of a hundred thousand elements.
//!   [`set_memory_cache_limit`] changes the limit (0 disables it) and
//!   [`release_memory`] frees the blocks at any time. Without the `std`
//!   feature the cache is behind a spin lock.
//! - **Allocation fails.** The sort completes anyway through the standard
//!   library's stable sort with the same order.
//! - **The key function panics.** All keys are computed before anything
//!   moves, so the slice is unchanged if the panic happens during the
//!   first pass over the keys; a panic on a later call (the nearly sorted
//!   route compares elements again) leaves every element in the slice, in
//!   an unspecified order. A comparator or a stop check that panics
//!   likewise. A comparator that is not a total order gets an unspecified
//!   order, or the panic the standard library's sort documents for it;
//!   every element stays in the slice exactly once.
//! - **Limits.** At most 2^32 - 1 elements per call and strings shorter
//!   than 2^32 bytes; beyond either the call goes to the standard
//!   library's stable sort. The block cache is the only shared state,
//!   under its own lock; concurrent sorts are fine.
//!
//! # Stopping a sort
//!
//! Every sort has an `_until` twin ([`sort_until`], [`sort_by_key_until`],
//! [`sort_by_key_ref_until`], [`sort_by_until`], [`sort_by_inferred_until`])
//! that takes a [`Stop`] check, any `FnMut() -> bool`, and returns
//! `Err(`[`Stopped`]`)` once the check returns true. The check is asked
//! before the first pass and then at least once per [`STOP_BLOCK`] (4,096)
//! units of work: an element handled by a pass (the prescan, the record
//! build, every radix, counting, partition and split pass, every merge, the
//! permutation), a call of the key function or the comparator, an entry of a
//! count table. Only fixed-size steps run whole between two asks: a small
//! sort of up to 32 elements, a count table of up to 65,536 entries cleared
//! or summed, the sample of up to 512 elements a radix part is planned from.
//! A slice of up to 32 elements is sorted without asking.
//!
//! **What a stop leaves.** The slice holds a permutation of its input:
//! every element exactly once, none dropped or duplicated, in an
//! unspecified order (often the input order, since most routes sort records
//! and move the elements only at the end; partly sorted when the stop came
//! during a merge or a reversal on the elements). After the check returns
//! true it is not asked again, no key function or comparator is called, and
//! the sort returns after at most one copy of the slice (a merge level put
//! back from its buffer, or a nearly sorted range put back in place). The
//! work that runs to the end once it has begun is the last copy of the
//! sorted elements into the slice.
//!
//! The sorts without a check are these same functions with a check that
//! cannot stop, resolved at compile time: their passes compile to the loops
//! they always were. The `_until` sorts by key cost what their twins cost
//! (a few percent at most with a clock read as the check). The `_until`
//! sorts by comparator use a merge sort of the crate's own instead of the
//! standard library's (which cannot be stopped), with the same results, at
//! about 1.4 times the time of [`sort_by`] on small elements and up to 2.7
//! times on 64-byte ones.
//!
//! # Features
//!
//! - `std` (default): run-time CPU feature detection on x86-64, a mutex
//!   for the memory cache, `OsStr` and `Path` keys. Without it the crate is
//!   `no_std` + `alloc`, and the vector paths are used only when enabled
//!   at compile time (`-C target-feature=+avx2,+bmi2`).
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![allow(
    clippy::needless_range_loop,
    clippy::comparison_chain,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::implicit_saturating_sub,
    clippy::int_plus_one,
    clippy::needless_late_init
)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod algorithm;
mod api;
mod compsort;
mod cpu;
mod infer;
pub mod key;
mod memory;
mod mergesort;
mod radix;
mod record;
mod shape;
mod simd;
mod stop;
mod view;

pub use infer::PlainBytes;
pub use key::{Desc, Key, desc};
pub use memory::{release_memory, set_memory_cache_limit};
pub use stop::{STOP_BLOCK, Stop, Stopped};

use core::cmp::Ordering;

/// Sorts the slice by the elements themselves. Stable.
///
/// ```
/// let mut v = vec![2.5f64, -0.0, 0.0, -1.0];
/// brainsort::sort(&mut v);
/// assert_eq!(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [-1.0f64, -0.0, 0.0, 2.5].map(f64::to_bits));
/// ```
pub fn sort<T: Key>(v: &mut [T]) {
    api::sort_by_key_impl::<T, api::Identity, memory::DefaultAlloc>(v, api::Identity)
}

/// Sorts the slice by a key computed from each element, once per element.
/// Stable.
///
/// ```
/// let mut v = vec!["bb", "a", "ccc"];
/// brainsort::sort_by_key(&mut v, |s| s.len());
/// assert_eq!(v, ["a", "bb", "ccc"]);
/// ```
pub fn sort_by_key<T, K: Key, F: FnMut(&T) -> K>(v: &mut [T], f: F) {
    api::sort_by_key_impl::<T, api::ByVal<F>, memory::DefaultAlloc>(v, api::ByVal(f))
}

/// Sorts the slice by a key borrowed from each element (a string field,
/// say). Stable.
///
/// ```
/// struct Row { name: String }
/// let mut v = vec![Row { name: "b".into() }, Row { name: "a".into() }];
/// brainsort::sort_by_key_ref(&mut v, |r| r.name.as_str());
/// assert_eq!(v[0].name, "a");
/// ```
pub fn sort_by_key_ref<T, K: Key + ?Sized, F: for<'a> FnMut(&'a T) -> &'a K>(v: &mut [T], f: F) {
    api::sort_by_key_impl::<T, api::ByRef<F>, memory::DefaultAlloc>(v, api::ByRef(f))
}

/// Sorts the slice by a comparator. Stable. Sorted, reversed and nearly
/// sorted input is handled on the elements as the key sorts do; input made
/// of long sorted pieces is merged as it is, and everything else is the
/// standard library's `slice::sort_by`. Both run on the elements themselves
/// up to 16 bytes and on an array of indices beyond that, so that larger
/// elements move once, at the end.
///
/// ```
/// let mut v = vec![3, 1, 2];
/// brainsort::sort_by(&mut v, |a, b| b.cmp(a));
/// assert_eq!(v, [3, 2, 1]);
/// ```
pub fn sort_by<T, F: FnMut(&T, &T) -> Ordering>(v: &mut [T], cmp: F) {
    api::sort_by_impl::<T, memory::DefaultAlloc, F>(v, cmp)
}

/// Sorts the slice by a comparator, guessing the key it compares. Stable,
/// and the same result as [`sort_by`] on every input.
///
/// The elements must be [`PlainBytes`]: every byte initialised, so that a
/// window of them can be read as a number. The sort asks the comparator
/// about a sample of adjacent pairs, looks for an aligned window of the
/// element (an integer or a float of 8 to 64 bits, ascending or
/// descending) whose order agrees with every answer, sorts by that window
/// as a key, and checks the result with one more pass of the comparator;
/// runs of elements the comparator calls equal go back to input order.
/// If no window agrees, or the check fails, the slice is untouched and
/// [`sort_by`] takes over. A comparator that is the order of a field gets
/// the radix sort; one that is not costs a sample and, at worst, one
/// verification pass more than [`sort_by`]. Below 4,096 elements, where
/// the sample and the check would cost more than they save, this is
/// [`sort_by`].
///
/// ```
/// #[derive(Clone, Copy)]
/// #[repr(C)]
/// struct Row { id: u32, score: f32 }
/// // SAFETY: two fields of four bytes each, no padding.
/// unsafe impl brainsort::PlainBytes for Row {}
/// let mut v = vec![Row { id: 2, score: 0.5 }, Row { id: 1, score: 1.5 }];
/// brainsort::sort_by_inferred(&mut v, |a, b| b.score.partial_cmp(&a.score).unwrap());
/// assert_eq!(v[0].id, 1);
/// ```
pub fn sort_by_inferred<T: PlainBytes, F: FnMut(&T, &T) -> Ordering>(v: &mut [T], cmp: F) {
    infer::sort_by_inferred_impl::<T, memory::DefaultAlloc, F>(v, cmp)
}

/// [`sort`] that asks `stop` between stretches of work and gives up when it
/// returns true. Stable.
///
/// `Err(Stopped)` leaves a permutation of the input in the slice: every
/// element exactly once, in an unspecified order. The check is asked before
/// the first pass and at least once per [`STOP_BLOCK`] units of work; see
/// [Stopping a sort](crate#stopping-a-sort).
///
/// ```
/// let mut v: Vec<u32> = (0..10_000u32).rev().collect();
/// assert_eq!(brainsort::sort_until(&mut v, || false), Ok(()));
/// assert!(v.windows(2).all(|w| w[0] <= w[1]));
/// let mut v: Vec<u32> = (0..10_000u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
/// assert_eq!(brainsort::sort_until(&mut v, || true), Err(brainsort::Stopped));
/// ```
pub fn sort_until<T: Key, S: Stop>(v: &mut [T], stop: S) -> Result<(), Stopped> {
    stop::with_stop(stop, |s| api::sort_by_key_with::<T, api::Identity, memory::DefaultAlloc, _>(v, api::Identity, s))
}

/// [`sort_by_key`] that asks `stop` between stretches of work and gives up
/// when it returns true. Stable. The key function is called once per
/// element (and again by the routes [`sort_by_key`] calls it again in); it
/// is not called after the check returned true.
///
/// `Err(Stopped)` leaves a permutation of the input in the slice; see
/// [Stopping a sort](crate#stopping-a-sort).
///
/// ```
/// use std::time::{Duration, Instant};
/// let deadline = Instant::now() + Duration::from_secs(5);
/// let mut v: Vec<(u32, &str)> = vec![(2, "b"), (1, "a"), (3, "c")];
/// brainsort::sort_by_key_until(&mut v, |p| p.0, || Instant::now() >= deadline).unwrap();
/// assert_eq!(v[0].1, "a");
/// ```
pub fn sort_by_key_until<T, K: Key, F: FnMut(&T) -> K, S: Stop>(v: &mut [T], f: F, stop: S) -> Result<(), Stopped> {
    stop::with_stop(stop, |s| api::sort_by_key_with::<T, api::ByVal<F>, memory::DefaultAlloc, _>(v, api::ByVal(f), s))
}

/// [`sort_by_key_ref`] that asks `stop` between stretches of work and gives
/// up when it returns true. Stable.
///
/// `Err(Stopped)` leaves a permutation of the input in the slice; see
/// [Stopping a sort](crate#stopping-a-sort).
///
/// ```
/// let mut v = vec![String::from("b"), String::from("a")];
/// brainsort::sort_by_key_ref_until(&mut v, |s| s.as_str(), || false).unwrap();
/// assert_eq!(v, ["a", "b"]);
/// ```
pub fn sort_by_key_ref_until<T, K: Key + ?Sized, F: for<'a> FnMut(&'a T) -> &'a K, S: Stop>(v: &mut [T], f: F, stop: S) -> Result<(), Stopped> {
    stop::with_stop(stop, |s| api::sort_by_key_with::<T, api::ByRef<F>, memory::DefaultAlloc, _>(v, api::ByRef(f), s))
}

/// [`sort_by`] that asks `stop` between stretches of work and gives up when
/// it returns true. Stable, and the same result as [`sort_by`]. What
/// [`sort_by`] leaves to the standard library's sort, which cannot be
/// stopped, is a merge sort of the crate here: runs of 32 elements sorted
/// whole (by the standard library's small sort), merged bottom-up with the
/// merges of the natural runs, on the elements themselves at any size. It
/// takes about 1.4 times the time of [`sort_by`] on small elements and up
/// to 2.7 times on 64-byte ones; [`sort_by_key_until`] and
/// [`sort_by_inferred_until`] cost what their twins cost. A comparator that
/// is not a total order may get the panic the standard library's sort
/// documents for it, as with [`sort_by`].
///
/// `Err(Stopped)` leaves a permutation of the input in the slice; see
/// [Stopping a sort](crate#stopping-a-sort).
///
/// ```
/// let mut v = vec![3, 1, 2];
/// brainsort::sort_by_until(&mut v, |a, b| b.cmp(a), || false).unwrap();
/// assert_eq!(v, [3, 2, 1]);
/// ```
pub fn sort_by_until<T, F: FnMut(&T, &T) -> Ordering, S: Stop>(v: &mut [T], cmp: F, stop: S) -> Result<(), Stopped> {
    stop::with_stop(stop, |s| api::sort_by_with::<T, memory::DefaultAlloc, F, _>(v, cmp, s))
}

/// [`sort_by_inferred`] that asks `stop` between stretches of work and
/// gives up when it returns true. Stable, and the same result as
/// [`sort_by`].
///
/// `Err(Stopped)` leaves a permutation of the input in the slice; see
/// [Stopping a sort](crate#stopping-a-sort).
///
/// ```
/// let mut v = vec![3i64, 1, 2];
/// brainsort::sort_by_inferred_until(&mut v, |a, b| a.cmp(b), || false).unwrap();
/// assert_eq!(v, [1, 2, 3]);
/// ```
pub fn sort_by_inferred_until<T: PlainBytes, F: FnMut(&T, &T) -> Ordering, S: Stop>(v: &mut [T], cmp: F, stop: S) -> Result<(), Stopped> {
    stop::with_stop(stop, |s| infer::sort_by_inferred_with::<T, memory::DefaultAlloc, F, _>(v, cmp, s))
}

/// The version of the crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The generic entry points, hooks and allocator interface, for the
/// benchmark harness. Not part of the public API: no semver guarantee.
#[cfg(feature = "__internals")]
#[doc(hidden)]
pub mod internals {
    pub use crate::algorithm::{Scratch, brainsort_impl};
    pub use crate::api::{ByRef, ByVal, Identity, Proj, comparison_sort, comparison_sort_with, permute_by, sort_by_impl, sort_by_key_impl, sort_by_key_with, sort_by_with};
    pub use crate::cpu::{cache_sizes, have_avx2, have_bmi2};
    pub use crate::infer::{sort_by_inferred_impl, sort_by_inferred_with};
    pub use crate::memory::DefaultAlloc;
    pub use crate::record::{CompRec, Key32, Key64, KeyElem, Rec32, Rec64, Record, StrRec};
    pub use crate::stop::{Meter, PollRef, Poller};
    pub use crate::view::*;
}
