// SPDX-License-Identifier: MPL-2.0

//! Reuse the histories of packages removed by the last backtrack.
//!
//! A cause identifies an immutable incompatibility in the partial solution.
//! For one package, the causes determine the accumulated terms, starting
//! with its first derivation. As long as each cause matches in turn, we can
//! use the next saved term. Dates and decision levels may differ.

use crate::internal::SmallVec;
use crate::type_aliases::Map;
use std::hash::Hash;
use std::vec::IntoIter;

#[derive(Debug)]
pub(super) struct Removed<K, T>(Map<K, IntoIter<T>>);

impl<K, T> Default for Removed<K, T> {
    fn default() -> Self {
        Self(Map::default())
    }
}

impl<K, T> Clone for Removed<K, T> {
    fn clone(&self) -> Self {
        // A fork needs only the active derivations.
        Self::default()
    }
}

impl<K: Hash + Eq, T> Removed<K, T> {
    /// Forget previous removals. This keeps all retained terms a subset of
    /// what was active when we began to backtrack.
    pub(super) fn backtrack(&mut self) -> usize {
        const MAX_RETAINED_SLOTS: usize = 8192;
        self.0.clear();
        MAX_RETAINED_SLOTS
    }

    pub(super) fn retain(&mut self, package: K, history: &mut SmallVec<T>, slots: &mut usize) {
        // Retaining a heap-backed history doesn't require a new allocation
        // for the derivations. Just recompute short inline histories.
        let SmallVec::Flexible(records) = history else {
            return;
        };
        if records.capacity() <= *slots {
            *slots -= records.capacity();
            self.0.insert(package, std::mem::take(records).into_iter());
        }
    }

    pub(super) fn next(&mut self, package: &K, matches: impl FnOnce(&T) -> bool) -> Option<T> {
        let records = self.0.get_mut(package)?;
        let record = records.next().filter(matches);
        // Stop using the saved terms at the first differing cause.
        if record.is_none() || records.as_slice().is_empty() {
            self.0.remove(package);
        }
        record
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_requires_the_entire_prefix() {
        let mut removed = Removed::default();
        let mut slots = removed.backtrack();
        for p in ['a', 'b'] {
            removed.retain(p, &mut SmallVec::Flexible(vec![1, 2, 3]), &mut slots);
        }
        assert_eq!(removed.next(&'a', |cause| *cause == 1), Some(1));
        assert_eq!(removed.next(&'a', |cause| *cause == 10), None);
        assert_eq!(removed.next(&'a', |cause| *cause == 3), None);
        assert_eq!(removed.clone().next(&'b', |_| true), None);
        assert_eq!(removed.next(&'b', |cause| *cause == 1), Some(1));
        removed.backtrack();
        assert_eq!(removed.next(&'b', |cause| *cause == 2), None);
    }

    #[test]
    fn budget_includes_unused_capacity() {
        let mut removed = Removed::default();
        let mut slots = removed.backtrack();
        let mut history = Vec::with_capacity(slots + 1);
        history.extend([1, 2, 3]);
        removed.retain('a', &mut SmallVec::Flexible(history), &mut slots);
        assert_eq!(removed.next(&'a', |_| true), None);
        removed.retain('a', &mut SmallVec::Flexible(vec![1, 2, 3]), &mut slots);
        for cause in 1..=3 {
            assert_eq!(removed.next(&'a', |c| *c == cause), Some(cause));
        }
        assert!(removed.0.is_empty());
    }
}
