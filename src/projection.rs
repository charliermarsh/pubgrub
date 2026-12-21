// SPDX-License-Identifier: MPL-2.0

use std::collections::VecDeque;
use std::collections::hash_map::Entry;

use crate::{DependencyProvider, Id, Map, State, VersionSet};

/// The active dependency edges of a completed solve, labeled by root requirement.
///
/// Dropping root requirements preserves feasibility if all other dependencies
/// are unchanged. A fresh solve may prefer different versions.
pub struct SolvedGraph<'a, P, VS> {
    support: Map<Id<P>, u64>,
    edges: Map<Id<P>, Vec<(Id<P>, &'a VS)>>,
}

impl<DP: DependencyProvider> State<DP> {
    /// Build a graph from the complete assignment extracted from this state.
    ///
    /// Before rewinding the arena, supply a nonzero mask for each distinct
    /// direct dependency of the root. Each bit reaches every package required
    /// transitively by that dependency, including through cycles.
    ///
    /// Returns [`None`] if a label is missing or zero, the assignment disagrees
    /// with the root or an active edge, a package is unreachable, or an edge
    /// leads back to the root.
    pub fn solved_graph(
        &self,
        solution: &Map<Id<DP::P>, DP::V>,
        mut label: impl FnMut(Id<DP::P>) -> Option<u64>,
    ) -> Option<SolvedGraph<'_, DP::P, DP::VS>> {
        let root = self.root_package;
        if solution.get(&root)? != &self.root_version {
            return None;
        }
        let mut edges = Map::<_, Vec<_>>::default();
        let mut seeds = Map::default();
        for (&parent, version) in solution {
            for dep in self.dependencies(parent) {
                if dep.dependent != parent || !dep.dependent_versions.contains(version) {
                    continue;
                }
                let child = dep.dependency;
                let range = dep.dependency_versions?;
                if child == root || !range.contains(solution.get(&child)?) {
                    return None;
                }
                edges.entry(parent).or_default().push((child, range));
                if parent == root
                    && let Entry::Vacant(entry) = seeds.entry(child)
                {
                    entry.insert(label(child).filter(|mask| *mask != 0)?);
                }
            }
        }

        let mut support = seeds;
        let mut queue: VecDeque<_> = support.iter().map(|(&id, &mask)| (id, mask)).collect();
        while let Some((parent, bits)) = queue.pop_front() {
            for &(child, _) in edges.get(&parent).into_iter().flatten() {
                let seen = support.entry(child).or_default();
                let delta = bits & !*seen;
                if delta != 0 {
                    *seen |= delta;
                    queue.push_back((child, delta));
                }
            }
        }
        (support.len() + 1 == solution.len()).then_some(SolvedGraph { support, edges })
    }
}

impl<P, VS: VersionSet> SolvedGraph<'_, P, VS> {
    /// The union of labels that reach this package. Returns [`None`] for the
    /// root and packages outside the solution.
    pub fn support(&self, package: Id<P>) -> Option<u64> {
        self.support.get(&package).copied()
    }

    /// Active outgoing requirements of a selected package. Each dependency
    /// range borrows from the solver's incompatibility arena.
    pub fn requirements(&self, parent: Id<P>) -> impl Iterator<Item = (Id<P>, &VS)> {
        self.edges.get(&parent).into_iter().flatten().copied()
    }
}
