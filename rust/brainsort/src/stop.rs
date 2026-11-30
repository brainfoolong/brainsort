//! Cooperative cancellation: the check a caller hands to the `_until`
//! sorts, and the budget that decides when the algorithm asks it.
//!
//! The algorithm carries the check as a [`Poll`]: [`NoPoll`] for the
//! sorts that cannot be stopped, whose every method is a constant the
//! compiler folds away (the passes compile to exactly the loops they were
//! before), and [`PollRef`] for the `_until` sorts, a pointer to a
//! [`Poller`] on the stack of the entry point.
//!
//! Work is counted in units: one element (record, key, index or the
//! caller's element) handled by a pass, one call of the key function or
//! the comparator, one entry of a count table. The poller holds a budget
//! of [`STOP_BLOCK`] units. A pass takes its elements in stretches no
//! longer than what is left of the budget ([`Poll::span`]); a step that
//! cannot be divided, a small sort of at most 32 elements or the clearing
//! of a count table, spends its units whole ([`Poll::step`]). Whichever
//! finds the budget empty asks the caller's check first and refills it.
//! Loops that do not walk a range take units ahead through a [`Meter`],
//! which gives back what it has not used before nested work asks the budget
//! itself. So between two asks there are at most `STOP_BLOCK` units of work
//! plus the excess of one indivisible step, and the check costs about one
//! call per `STOP_BLOCK` units.
use crate::view::{Alloc, AllocError};
use core::cmp::Ordering;
use core::fmt;

/// Units of work between two calls of [`Stop::stopped`]: an element
/// handled by a pass, a call of the key function or the comparator, or an
/// entry of a count table.
#[cfg(not(brainsort_small_stop_block))]
pub const STOP_BLOCK: usize = 4096;
/// Units of work between two calls of [`Stop::stopped`]: 64 in this build
/// (`--cfg brainsort_small_stop_block`, for the tests under Miri), 4096
/// otherwise.
#[cfg(brainsort_small_stop_block)]
pub const STOP_BLOCK: usize = 64;

/// A check that the `_until` sorts ask, between stretches of work, whether
/// to stop. Implemented for every `FnMut() -> bool`.
///
/// The check is asked before the first pass and then at least once per
/// [`STOP_BLOCK`] units of work (an element handled by a pass, a key or
/// comparator call, a count-table entry), plus at most one indivisible
/// step: a small sort of up to 32 elements, a count table of up to 65,536
/// entries cleared or summed, the sample of up to 512 elements a radix
/// part is planned from. It is asked about once per `STOP_BLOCK` units, so
/// its cost is bounded too. Once it returns true it is not asked again.
///
/// ```
/// use std::time::{Duration, Instant};
/// let deadline = Instant::now() + Duration::from_millis(50);
/// let mut v: Vec<u64> = (0..100_000u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
/// match brainsort::sort_until(&mut v, || Instant::now() >= deadline) {
///     Ok(()) => assert!(v.windows(2).all(|w| w[0] <= w[1])),
///     Err(brainsort::Stopped) => assert_eq!(v.len(), 100_000), // a permutation of the input
/// }
/// ```
pub trait Stop {
    /// True to stop the sort.
    fn stopped(&mut self) -> bool;
}
impl<F: FnMut() -> bool> Stop for F {
    #[inline]
    fn stopped(&mut self) -> bool {
        self()
    }
}

/// The error of a sort whose [`Stop`] check returned true before it
/// finished. The slice holds a permutation of its input: every element
/// exactly once, in an unspecified order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Stopped;
impl fmt::Display for Stopped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the sort was stopped before it finished")
    }
}
impl core::error::Error for Stopped {}

/// Why the algorithm returned early: its scratch memory could not be
/// allocated (the caller falls back to a comparison sort), or the caller's
/// check stopped it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halt {
    /// An allocation failed.
    Alloc,
    /// The stop check returned true.
    Stopped,
}
impl From<AllocError> for Halt {
    #[inline(always)]
    fn from(_: AllocError) -> Self {
        Halt::Alloc
    }
}

/// The stop check as the algorithm carries it: a small copyable handle.
pub trait Poll: Copy {
    /// The sort can be stopped. False only for [`NoPoll`], whose methods
    /// fold to constants.
    const ACTIVE: bool;
    /// The end of the next stretch of a pass over `[i, end)`, at least
    /// `i + 1` when `i < end`: asks the check first when the budget is
    /// spent, then takes what the stretch needs, up to what is left.
    fn span(self, i: usize, end: usize) -> Result<usize, Halt>;
    /// The same for a pass that goes down from `i` to `lo`: the start of
    /// the next stretch `[start, i)`.
    #[inline(always)]
    fn span_back(self, lo: usize, i: usize) -> Result<usize, Halt> {
        let take = self.span(0, i - lo)?;
        Ok(i - take)
    }
    /// An indivisible step of `units`: asks the check first when the budget
    /// is spent, then spends the step whole.
    fn step(self, units: usize) -> Result<(), Halt>;
    /// Gives back units taken ahead and not used, before work that asks
    /// the budget itself.
    fn refund(self, units: usize);
    /// The comparison sort of a sort that can be stopped (the crate's merge
    /// sort, `compsort::sort_until`). Reached only when `ACTIVE`: a method,
    /// so that the sorts that cannot be stopped do not instantiate it in an
    /// unoptimised build, where a branch on `ACTIVE` is not pruned.
    fn merge_sort<T, A: Alloc, F: FnMut(&T, &T) -> Ordering>(self, v: &mut [T], cmp: &mut F) -> Result<(), Halt>;
}

/// The sorts that cannot be stopped: no budget, no check.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPoll;
impl Poll for NoPoll {
    const ACTIVE: bool = false;
    #[inline(always)]
    fn span(self, _i: usize, end: usize) -> Result<usize, Halt> {
        Ok(end)
    }
    #[inline(always)]
    fn span_back(self, lo: usize, _i: usize) -> Result<usize, Halt> {
        Ok(lo)
    }
    #[inline(always)]
    fn step(self, _units: usize) -> Result<(), Halt> {
        Ok(())
    }
    #[inline(always)]
    fn refund(self, _units: usize) {}
    fn merge_sort<T, A: Alloc, F: FnMut(&T, &T) -> Ordering>(self, _v: &mut [T], _cmp: &mut F) -> Result<(), Halt> {
        unreachable!("the sorts that cannot be stopped keep the standard library's sort")
    }
}

/// The caller's check and the budget left before it is asked again.
pub struct Poller<S> {
    stop: S,
    left: usize,
    stopped: bool,
}
impl<S: Stop> Poller<S> {
    /// A poller whose budget is empty, so the first stretch of work asks.
    pub fn new(stop: S) -> Self {
        Poller { stop, left: 0, stopped: false }
    }
    /// A handle for the algorithm. The poller must outlive every copy and
    /// must not be used directly while they are in use.
    pub fn handle(&mut self) -> PollRef<S> {
        PollRef(self as *mut Self)
    }
    #[cold]
    #[inline(never)]
    fn ask(&mut self) -> Result<(), Halt> {
        if self.stopped || self.stop.stopped() {
            self.stopped = true;
            return Err(Halt::Stopped);
        }
        self.left = STOP_BLOCK;
        Ok(())
    }
}

/// A [`Poller`] as the algorithm carries it.
pub struct PollRef<S>(*mut Poller<S>);
impl<S> Clone for PollRef<S> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<S> Copy for PollRef<S> {}
impl<S: Stop> Poll for PollRef<S> {
    const ACTIVE: bool = true;
    #[inline(always)]
    fn span(self, i: usize, end: usize) -> Result<usize, Halt> {
        // SAFETY: the poller lives on the stack of the entry point for the
        // whole sort and is reached only through copies of this handle, one
        // call at a time (the algorithm is single-threaded).
        let p = unsafe { &mut *self.0 };
        if p.left == 0 {
            p.ask()?;
        }
        let take = end.saturating_sub(i).min(p.left);
        p.left -= take;
        Ok(i + take)
    }
    #[inline(always)]
    fn step(self, units: usize) -> Result<(), Halt> {
        // SAFETY: as span.
        let p = unsafe { &mut *self.0 };
        if p.left == 0 {
            p.ask()?;
        }
        p.left = p.left.saturating_sub(units);
        Ok(())
    }
    #[inline(always)]
    fn refund(self, units: usize) {
        // SAFETY: as span.
        let p = unsafe { &mut *self.0 };
        p.left = (p.left + units).min(STOP_BLOCK);
    }
    fn merge_sort<T, A: Alloc, F: FnMut(&T, &T) -> Ordering>(self, v: &mut [T], cmp: &mut F) -> Result<(), Halt> {
        crate::compsort::sort_until::<T, A, F, Self>(v, cmp, self)
    }
}

/// Units taken from the budget ahead and handed out one per tick, for the
/// loops that do not walk an index range (a cycle of the permutation, a
/// binary search, a run of comparator calls). Before nested work that asks
/// the budget itself, and when it is dropped, the meter gives back what it
/// has not handed out, so a meter never lets more than the budget pass
/// between two asks.
pub struct Meter<P: Poll> {
    stop: P,
    left: usize,
}
impl<P: Poll> Meter<P> {
    /// A meter with nothing taken yet.
    #[inline(always)]
    pub fn new(stop: P) -> Self {
        Meter { stop, left: 0 }
    }
    /// One unit of work: takes more from the budget first when the units
    /// taken are used up, which asks the check when the budget is spent.
    #[inline(always)]
    pub fn tick(&mut self) -> Result<(), Halt> {
        if P::ACTIVE {
            if self.left == 0 {
                self.left = self.stop.span(0, STOP_BLOCK)?;
            }
            self.left -= 1;
        }
        Ok(())
    }
    /// Gives back the units not handed out.
    #[inline(always)]
    pub fn settle(&mut self) {
        if P::ACTIVE {
            self.stop.refund(self.left);
            self.left = 0;
        }
    }
}
impl<P: Poll> Drop for Meter<P> {
    #[inline(always)]
    fn drop(&mut self) {
        self.settle();
    }
}

/// Runs a sort generic over the poll on the caller's check: the poller
/// lives here, the sort gets handles to it.
#[inline]
pub(crate) fn with_stop<S: Stop>(stop: S, sort: impl FnOnce(PollRef<S>) -> Result<(), Halt>) -> Result<(), Stopped> {
    let mut poller = Poller::new(stop);
    match sort(poller.handle()) {
        Ok(()) => Ok(()),
        Err(h) => {
            // the sorts fall back on their own when scratch memory fails
            debug_assert_eq!(h, Halt::Stopped, "an allocation failure escaped a sort");
            Err(Stopped)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_asks_once_per_block() {
        let asks = core::cell::Cell::new(0usize);
        let mut poller = Poller::new(|| {
            asks.set(asks.get() + 1);
            false
        });
        let h = poller.handle();
        // a pass of 2.5 blocks: stretches of the budget, one ask each
        let n = 5 * STOP_BLOCK / 2;
        let (mut i, mut stretches) = (0usize, 0usize);
        while i < n {
            let end = h.span(i, n).unwrap();
            assert!(end > i && end - i <= STOP_BLOCK);
            i = end;
            stretches += 1;
        }
        assert_eq!((stretches, asks.get()), (3, 3));
        // the third stretch left half a block; a step that fits spends it
        h.step(STOP_BLOCK / 4).unwrap();
        // a step larger than what is left spends it all, the next span asks
        h.step(STOP_BLOCK).unwrap();
        assert_eq!(asks.get(), 3);
        assert_eq!(h.span(0, 10).unwrap(), 10);
        assert_eq!(asks.get(), 4);
        // a meter gives back what it did not use
        let mut m = Meter::new(h);
        m.tick().unwrap();
        drop(m);
        assert_eq!(h.span(0, STOP_BLOCK).unwrap(), STOP_BLOCK - 11);
        assert_eq!(asks.get(), 4);
    }

    #[test]
    fn a_stop_is_final() {
        let calls = core::cell::Cell::new(0usize);
        let mut poller = Poller::new(|| {
            calls.set(calls.get() + 1);
            true
        });
        let h = poller.handle();
        assert_eq!(h.span(0, 10), Err(Halt::Stopped));
        assert_eq!(h.step(1), Err(Halt::Stopped));
        assert_eq!(h.span_back(0, 10), Err(Halt::Stopped));
        assert_eq!(calls.get(), 1, "the check is not asked again once it said stop");
    }

    #[test]
    fn backward_stretches() {
        let mut poller = Poller::new(|| false);
        let h = poller.handle();
        let (lo, hi) = (STOP_BLOCK / 4, 2 * STOP_BLOCK);
        let (mut i, mut n) = (hi, 0usize);
        while i > lo {
            let s = h.span_back(lo, i).unwrap();
            assert!(s < i && i - s <= STOP_BLOCK);
            i = s;
            n += 1;
        }
        assert_eq!((i, n), (lo, 2));
        assert_eq!(NoPoll.span_back(3, 50), Ok(3));
        assert_eq!(NoPoll.span(3, 50), Ok(50));
    }
}
