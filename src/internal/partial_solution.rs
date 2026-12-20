// SPDX-License-Identifier: MPL-2.0

//! A Memory acts like a structured partial solution
//! where terms are regrouped by package in a [Map](crate::type_aliases::Map).

use std::cmp::Reverse;
use std::fmt::{Debug, Display};
use std::hash::BuildHasherDefault;
use std::num::NonZeroU32;

use priority_queue::PriorityQueue;
use rustc_hash::FxHasher;

use crate::internal::removed::Removed;
use crate::internal::{
    Arena, HashArena, Id, IncompDpId, IncompId, Incompatibility, Relation, SmallMap, SmallVec,
};
use crate::{DependencyProvider, Package, Term, VersionSet};

type FnvIndexMap<K, V> = indexmap::IndexMap<K, V, BuildHasherDefault<FxHasher>>;
type FnvIndexSet<T> = indexmap::IndexSet<T, BuildHasherDefault<FxHasher>>;

/// The number of decisions that have been made at some point in solving.
///
/// The logical level is zero-based, but it is stored as `level + 1` in a
/// `NonZeroU32` so that `Option<DecisionLevel>` fits in the same 4 bytes as a
/// bare `u32`, with `None` occupying the all-zero niche.
#[derive(Copy, Clone, Ord, PartialOrd, Eq, PartialEq)]
pub(crate) struct DecisionLevel(NonZeroU32);

impl DecisionLevel {
    /// Decision level zero: no decisions have been made yet.
    pub(crate) const ZERO: DecisionLevel = DecisionLevel(NonZeroU32::MIN);
    /// Sentinel greater than any decision level the solver can reach.
    pub(crate) const MAX: DecisionLevel = DecisionLevel(NonZeroU32::MAX);

    /// Build a `DecisionLevel` from its zero-based logical value.
    pub(crate) fn new(level: u32) -> Self {
        // `level + 1` is always >= 1; the only overflow would be `u32::MAX`
        // decisions, which the solver cannot reach.
        Self(NonZeroU32::new(level + 1).expect("decision level overflow"))
    }

    /// The zero-based logical decision level.
    pub(crate) fn get(self) -> u32 {
        self.0.get() - 1
    }

    /// Advances to the next decision level, panicking if the representation is exhausted.
    pub(crate) fn increment(self) -> Self {
        Self(self.0.checked_add(1).expect("decision level overflow"))
    }
}

impl Debug for DecisionLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DecisionLevel({})", self.get())
    }
}

// Preserve the niche so `Option<DecisionLevel>` stays as small as a bare `u32`.
const _: () = assert!(std::mem::size_of::<Option<DecisionLevel>>() == std::mem::size_of::<u32>());

#[derive(Debug, Clone)]
struct ContradictionCache {
    /// The decision level where this incompatibility became contradicted.
    decision_level: DecisionLevel,
    /// The backtrack generation for that decision level.
    backtrack_generation: u32,
}

impl ContradictionCache {
    fn not_contradicted() -> Self {
        Self {
            decision_level: DecisionLevel::MAX,
            backtrack_generation: 0,
        }
    }

    fn is_contradicted(&self, last_valid_decision_levels: &[DecisionLevel]) -> bool {
        // The active generation has no backtrack target yet, so every contradiction recorded in
        // it remains valid. Completed generations store the highest decision level that survived
        // their first invalidating backtrack.
        last_valid_decision_levels
            .get(self.backtrack_generation as usize)
            .map(|&level| self.decision_level <= level)
            .unwrap_or(true)
    }
}

/// The partial solution contains all package assignments,
/// organized by package and historically ordered.
#[derive(Clone, Debug)]
pub struct PartialSolution<DP: DependencyProvider> {
    next_global_index: u32,
    /// The number of decisions that have been made, equal to the number of packages with decisions.
    current_decision_level: DecisionLevel,
    /// The first `current_decision_level` entries are decided packages in
    /// decision order. Their current terms are the decided versions.
    ///
    /// The remaining packages have only derivations. Each package's last
    /// derivation stores the intersection of its constraints.
    #[allow(clippy::type_complexity)]
    package_assignments: FnvIndexMap<Id<DP::P>, PackageAssignments<DP::P, DP::VS, DP::M>>,
    #[allow(clippy::type_complexity)]
    removed: Removed<Id<DP::P>, DatedDerivation<DP::P, DP::VS, DP::M>>,
    /// The undecided packages order by their `Priority`.
    ///
    /// The max heap allows quickly `pop`ing the highest priority package.
    ///
    /// The `Reverse<u32>` is the discovery order of packages used as tiebreaker. Its order is that
    /// of a breadth-first search.
    #[allow(clippy::type_complexity)]
    prioritized_potential_packages:
        PriorityQueue<Id<DP::P>, (DP::Priority, Reverse<u32>), BuildHasherDefault<FxHasher>>,
    /// Packages whose derivations changed since the last time `prioritize` was called and need
    /// their priorities to be updated.
    outdated_priorities: FnvIndexSet<Id<DP::P>>,
    /// For each completed backtrack generation, the highest decision level that remains valid.
    /// The active generation is represented by the missing entry after the end of this vector.
    last_valid_decision_levels: Vec<DecisionLevel>,
    /// Cached contradictions belong to this partial solution, indexed by incompatibility ID.
    /// Missing entries have not been marked contradicted.
    contradiction_cache: Vec<ContradictionCache>,
}

/// A package assignment is either a decision or a list of (accumulated) derivations without a
/// decision.
#[derive(Clone, Debug)]
struct PackageAssignments<P: Package, VS: VersionSet, M: Eq + Clone + Debug + Display> {
    /// A decision, if the package has been decided since the last derivation.
    decision: Option<Decision<VS>>,
    /// All constraints on the package version from previous decisions, accumulated by decision
    /// level.
    dated_derivations: SmallVec<DatedDerivation<P, VS, M>>,
    /// Smallest [`DecisionLevel`] in `dated_derivations`.
    smallest_decision_level: DecisionLevel,
    /// Highest [`DecisionLevel`] in `dated_derivations`.
    highest_decision_level: DecisionLevel,
}

impl<P: Package, VS: VersionSet, M: Eq + Clone + Debug + Display> Display
    for PackageAssignments<P, VS, M>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let derivations: Vec<_> = self
            .dated_derivations
            .iter()
            .map(|dd| dd.to_string())
            .collect();
        write!(
            f,
            "decision range: {:?}..{:?}\nderivations:\n  {}\n,assignments_intersection: ",
            self.smallest_decision_level,
            self.highest_decision_level,
            derivations.join("\n  "),
        )?;
        match &self.decision {
            Some(Decision {
                global_index,
                version,
                ..
            }) => write!(f, "Decision: level {global_index}, v = {version}"),
            None => write!(f, "Derivations term: {}", self.derived_term()),
        }
    }
}

#[derive(Clone, Debug)]
struct DatedDerivation<P: Package, VS: VersionSet, M: Eq + Clone + Debug + Display> {
    global_index: u32,
    /// Only decisions up this level has been used to compute the accumulated term.
    decision_level: DecisionLevel,
    cause: IncompId<P, VS, M>,
    /// The intersection of all terms up to `decision_level`.
    ///
    /// It may not contain all terms of this `decision_level`, there may be more than one
    /// `DatedDerivation` per decision level.
    accumulated_intersection: Term<VS>,
}

impl<P: Package, VS: VersionSet, M: Eq + Clone + Debug + Display> Display
    for DatedDerivation<P, VS, M>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}, cause: {:?}", self.decision_level, self.cause)
    }
}

#[derive(Clone, Debug)]
struct Decision<VS: VersionSet> {
    global_index: u32,
    version: VS::V,
    /// The selected version as a positive singleton term.
    term: Term<VS>,
}

#[derive(Clone, Debug)]
pub(crate) enum SatisfierSearch<P: Package, VS: VersionSet, M: Eq + Clone + Debug + Display> {
    DifferentDecisionLevels {
        previous_satisfier_level: DecisionLevel,
    },
    SameDecisionLevels {
        satisfier_cause: IncompId<P, VS, M>,
    },
}

type SatisfiedMap<P, VS, M> = SmallMap<Id<P>, (Option<IncompId<P, VS, M>>, u32, DecisionLevel)>;

impl<DP: DependencyProvider> PartialSolution<DP> {
    /// Initialize an empty PartialSolution.
    pub(crate) fn empty() -> Self {
        Self {
            next_global_index: 0,
            current_decision_level: DecisionLevel::ZERO,
            removed: Removed::default(),
            package_assignments: FnvIndexMap::default(),
            prioritized_potential_packages: PriorityQueue::default(),
            outdated_priorities: FnvIndexSet::default(),
            last_valid_decision_levels: vec![DecisionLevel::ZERO],
            contradiction_cache: Vec::new(),
        }
    }

    /// Return whether a cached contradiction remains valid after this fork's backtracks.
    pub(crate) fn is_contradicted(&self, incompatibility: IncompDpId<DP>) -> bool {
        self.contradiction_cache
            .get(incompatibility.into_raw())
            .is_some_and(|cache| cache.is_contradicted(&self.last_valid_decision_levels))
    }

    /// Cache a contradiction without mutating the shared incompatibility record.
    pub(crate) fn mark_contradicted(&mut self, incompatibility: IncompDpId<DP>) {
        let index = incompatibility.into_raw();
        if self.contradiction_cache.len() <= index {
            self.contradiction_cache
                .resize(index + 1, ContradictionCache::not_contradicted());
        }
        self.contradiction_cache[index] = ContradictionCache {
            decision_level: self.current_decision_level(),
            backtrack_generation: self.last_valid_decision_levels.len() as u32,
        };
    }

    /// Returns whether at least one backtrack generation has completed.
    pub(crate) fn has_backtracked(&self) -> bool {
        self.last_valid_decision_levels.len() > 1
    }

    pub(crate) fn display<'a>(&'a self, package_store: &'a HashArena<DP::P>) -> impl Display + 'a {
        struct PSDisplay<'a, DP: DependencyProvider>(&'a PartialSolution<DP>, &'a HashArena<DP::P>);

        impl<DP: DependencyProvider> Display for PSDisplay<'_, DP> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let mut assignments: Vec<_> = self
                    .0
                    .package_assignments
                    .iter()
                    .map(|(p, pa)| format!("{:?} = '{}': {}", p, self.1[*p], pa))
                    .collect();
                assignments.sort();
                write!(
                    f,
                    "next_global_index: {}\ncurrent_decision_level: {:?}\npackage_assignments:\n{}",
                    self.0.next_global_index,
                    self.0.current_decision_level,
                    assignments.join("\t\n")
                )
            }
        }

        PSDisplay(self, package_store)
    }

    /// Add a decision.
    pub fn add_decision(&mut self, package: Id<DP::P>, version: DP::V) {
        let new_idx = self.current_decision_level.get() as usize;

        let (old_idx, _, pa) = self
            .package_assignments
            .get_full_mut(&package)
            .expect("Derivations must already exist");
        if cfg!(debug_assertions) {
            debug_assert!(pa.decision.is_none(), "Already existing decision");
            let term = pa.derived_term();
            debug_assert!(
                term.contains(&version),
                "{package:?}: {version} was expected to be contained in {term}"
            );
        }
        self.current_decision_level = self.current_decision_level.increment();
        pa.highest_decision_level = self.current_decision_level;
        pa.decision = Some(Decision {
            global_index: self.next_global_index,
            version: version.clone(),
            term: Term::exact(version),
        });
        // Maintain that the beginning of the `package_assignments` Have all decisions in sorted order.
        if new_idx != old_idx {
            self.package_assignments.swap_indices(new_idx, old_idx);
        }
        self.next_global_index += 1;
    }

    /// The list of package that have not been selected after the last prioritization.
    ///
    /// This list gets updated by [`Self::pick_highest_priority_pkg`] and cleared by backtracking.
    #[cfg(feature = "unstable-state-api")]
    #[allow(clippy::type_complexity)]
    pub fn undecided_packages(
        &self,
    ) -> impl Iterator<
        Item = (
            &Id<DP::P>,
            &(<DP as DependencyProvider>::Priority, Reverse<u32>),
        ),
    > {
        self.prioritized_potential_packages.iter()
    }

    /// Add a derivation.
    pub(crate) fn add_derivation(
        &mut self,
        package: Id<DP::P>,
        cause: IncompDpId<DP>,
        store: &Arena<Incompatibility<DP::P, DP::VS, DP::M>>,
    ) {
        let level = self.current_decision_level;
        let pa = self
            .package_assignments
            .entry(package)
            .or_insert_with(|| PackageAssignments {
                decision: None,
                dated_derivations: SmallVec::empty(),
                smallest_decision_level: level,
                highest_decision_level: level,
            });
        assert!(
            pa.decision.is_none(),
            "add_derivation should not be called after a decision"
        );
        pa.highest_decision_level = level;
        let term = match self.removed.next(&package, |d| d.cause == cause) {
            Some(record) => record.accumulated_intersection,
            None => {
                let rhs = store[cause].get(package).unwrap().negate();
                match pa.dated_derivations.last() {
                    Some(prev) => prev.accumulated_intersection.intersection(&rhs),
                    None => rhs,
                }
            }
        };
        if term.is_positive() {
            self.outdated_priorities.insert(package);
        }
        pa.dated_derivations.push(DatedDerivation {
            cause,
            accumulated_intersection: term,
            global_index: self.next_global_index,
            decision_level: self.current_decision_level,
        });
        self.next_global_index += 1;
    }

    #[cfg(feature = "unstable-state-api")]
    #[cold]
    pub fn prioritized_packages(&self) -> impl Iterator<Item = (Id<DP::P>, &DP::VS)> {
        // TODO(konsti): Should we use `self.outdated_priorities` instead?
        let current_decision_level = self.current_decision_level;
        self.package_assignments
            .get_range(self.current_decision_level.get() as usize..)
            .unwrap()
            .iter()
            .filter(move |(_, pa)| pa.highest_decision_level == current_decision_level)
            .filter_map(|(&p, pa)| Some((p, pa.potential_package_filter()?)))
    }

    #[cold]
    pub fn pick_highest_priority_pkg(
        &mut self,
        mut prioritizer: impl FnMut(Id<DP::P>, &DP::VS) -> DP::Priority,
    ) -> Option<(Id<DP::P>, &DP::VS)> {
        let prioritized_potential_packages = &mut self.prioritized_potential_packages;
        while let Some(p) = self.outdated_priorities.pop() {
            let Some(pa) = self.package_assignments.get(&p) else {
                continue;
            };
            let Some(r) = pa.potential_package_filter() else {
                continue;
            };
            let priority = prioritizer(p, r);
            prioritized_potential_packages.push(p, (priority, Reverse(p.into_raw() as u32)));
        }
        while let Some(p) = self.prioritized_potential_packages.pop().map(|(p, _)| p) {
            let Some(pa) = self.package_assignments.get(&p) else {
                continue;
            };
            if let Some(r) = pa.potential_package_filter() {
                return Some((p, r));
            }
        }
        None
    }

    /// If a partial solution has, for every positive derivation,
    /// a corresponding decision that satisfies that assignment,
    /// it's a total solution and version solving has succeeded.
    pub fn extract_solution(&self) -> impl Iterator<Item = (Id<DP::P>, DP::V)> + '_ {
        self.package_assignments
            .iter()
            .take(self.current_decision_level.get() as usize)
            .map(|(&p, pa)| match &pa.decision {
                Some(d) => (p, d.version.clone()),
                None => {
                    // The invariant on the order in `self.package_assignments` was broken.
                    let mut context = String::new();
                    for (id, assignment) in self
                        .package_assignments
                        .iter()
                        .take(self.current_decision_level.get() as usize)
                    {
                        context.push_str(&format!(" * {id:?} {assignment}\n"));
                    }
                    panic!(
                        "Derivations in the Decision part. Decision level {}\n{}",
                        self.current_decision_level.get(),
                        context
                    )
                }
            })
    }

    /// Backtrack the partial solution to a given decision level.
    pub(crate) fn backtrack(&mut self, decision_level: DecisionLevel) {
        self.current_decision_level = decision_level;
        let mut slots = self.removed.backtrack();
        self.package_assignments.retain(|p, pa| {
            if pa.smallest_decision_level > decision_level {
                self.removed
                    .retain(*p, &mut pa.dated_derivations, &mut slots);
                // Remove all entries that have a smallest decision level higher than the backtrack target.
                false
            } else if pa.highest_decision_level <= decision_level {
                // Do not change entries older than the backtrack decision level target.
                if pa.potential_package_filter().is_some()
                    && self.prioritized_potential_packages.get(p).is_none()
                {
                    self.outdated_priorities.insert(*p);
                }
                true
            } else {
                // smallest_decision_level <= decision_level < highest_decision_level
                //
                // Since decision_level < highest_decision_level,
                // We can be certain that there will be no decision in this package assignments
                // after backtracking, because such decision would have been the last
                // assignment and it would have the "highest_decision_level".

                // Truncate the history.
                while pa.dated_derivations.last().map(|dd| dd.decision_level) > Some(decision_level)
                {
                    pa.dated_derivations.pop();
                }
                debug_assert!(!pa.dated_derivations.is_empty());

                let last = pa.dated_derivations.last().unwrap();

                // Update highest_decision_level.
                pa.highest_decision_level = last.decision_level;
                pa.decision = None;

                self.prioritized_potential_packages.remove(p);
                if last.accumulated_intersection.is_positive() {
                    self.outdated_priorities.insert(*p);
                }
                true
            }
        });

        // Close the active generation, then lower every generation invalidated by this backtrack
        // to the new highest valid decision level.
        self.last_valid_decision_levels.push(DecisionLevel::MAX);
        let index = self
            .last_valid_decision_levels
            .partition_point(|&level| level <= decision_level);
        self.last_valid_decision_levels[index..].fill(decision_level);
    }

    /// Backtrack the partial solution before a particular package was selected.
    ///
    /// This can be used to switch the order of packages if the previous prioritization was bad.
    ///
    /// Returns the new decision level on success and an error if the package was not decided on
    /// yet.
    #[cfg(feature = "unstable-state-api")]
    pub(crate) fn backtrack_package(&mut self, package: Id<DP::P>) -> Result<DecisionLevel, ()> {
        let Some(decision_level) = self.package_assignments.get_index_of(&package) else {
            return Err(());
        };
        let decision_level = DecisionLevel::new(decision_level as u32);
        // Decisions occupy indices strictly below the current decision level.
        if decision_level >= self.current_decision_level {
            return Err(());
        }
        log::debug!(
            "Package backtracking ot decision level {}",
            decision_level.get()
        );
        self.backtrack(decision_level);
        Ok(decision_level)
    }

    /// Add a package version as decision if none of its dependencies conflicts with the partial
    /// solution.
    ///
    /// If the resolution never backtracked before, a fast path adds the package version directly
    /// without checking dependencies.
    ///
    /// Returns the incompatibility that caused the current version to be rejected, if a conflict
    /// in the dependencies was found.
    pub(crate) fn add_package_version_incompatibilities(
        &mut self,
        package: Id<DP::P>,
        version: DP::V,
        new_incompatibilities: std::ops::Range<IncompId<DP::P, DP::VS, DP::M>>,
        store: &Arena<Incompatibility<DP::P, DP::VS, DP::M>>,
    ) -> Option<IncompId<DP::P, DP::VS, DP::M>> {
        if !self.has_backtracked() {
            // Fast path: Nothing has yet gone wrong during this resolution. This call is unlikely to be the first problem.
            // So let's live with a little bit of risk and add the decision without checking the dependencies.
            // The worst that can happen is we will have to do a full backtrack which only removes this one decision.
            log::info!("add_decision: {package:?} @ {version} without checking dependencies");
            self.add_decision(package, version);
            return None;
        }

        // Check if any of the dependencies preclude deciding on this crate version.
        let package_term = Term::exact(version.clone());
        let relation = |incompat: IncompId<DP::P, DP::VS, DP::M>| {
            store[incompat].relation(|p| {
                // The current package isn't part of the package assignments yet.
                if p == package {
                    Some(&package_term)
                } else {
                    self.term_intersection_for_package(p)
                }
            })
        };
        if let Some(satisfied) = Id::range_to_iter(new_incompatibilities)
            .find(|incompat| relation(*incompat) == Relation::Satisfied)
        {
            log::info!(
                "rejecting decision {package:?} @ {version} because its dependencies conflict"
            );
            Some(satisfied)
        } else {
            log::info!("adding decision: {package:?} @ {version}");
            self.add_decision(package, version);
            None
        }
    }

    /// Check if the terms in the partial solution satisfy the incompatibility.
    pub(crate) fn relation(
        &self,
        incompat: &Incompatibility<DP::P, DP::VS, DP::M>,
    ) -> Relation<DP::P> {
        incompat.relation(|package| self.term_intersection_for_package(package))
    }

    /// Retrieve intersection of terms related to package.
    pub fn term_intersection_for_package(&self, package: Id<DP::P>) -> Option<&Term<DP::VS>> {
        self.package_assignments
            .get(&package)
            .map(PackageAssignments::term)
    }

    /// Figure out if the satisfier and previous satisfier are of different decision levels.
    #[allow(clippy::type_complexity)]
    pub(crate) fn satisfier_search(
        &self,
        incompat: &Incompatibility<DP::P, DP::VS, DP::M>,
        store: &Arena<Incompatibility<DP::P, DP::VS, DP::M>>,
    ) -> (Id<DP::P>, SatisfierSearch<DP::P, DP::VS, DP::M>) {
        let satisfied_map = Self::find_satisfier(incompat, &self.package_assignments);
        let (&satisfier_package, &(satisfier_cause, _, satisfier_decision_level)) = satisfied_map
            .iter()
            .max_by_key(|(_p, (_, global_index, _))| global_index)
            .unwrap();
        let previous_satisfier_level = Self::find_previous_satisfier(
            incompat,
            satisfier_package,
            satisfied_map,
            &self.package_assignments,
            store,
        );
        let search_result = if previous_satisfier_level >= satisfier_decision_level {
            SatisfierSearch::SameDecisionLevels {
                satisfier_cause: satisfier_cause.unwrap(),
            }
        } else {
            SatisfierSearch::DifferentDecisionLevels {
                previous_satisfier_level,
            }
        };
        (satisfier_package, search_result)
    }

    /// A satisfier is the earliest assignment in partial solution such that the incompatibility
    /// is satisfied by the partial solution up to and including that assignment.
    ///
    /// Returns a map indicating for each package term, when that was first satisfied in history.
    /// If we effectively found a satisfier, the returned map must be the same size that incompat.
    ///
    /// Question: This is possible since we added a "global_index" to every dated_derivation.
    /// It would be nice if we could get rid of it, but I don't know if then it will be possible
    /// to return a coherent previous_satisfier_level.
    #[allow(clippy::type_complexity)]
    fn find_satisfier(
        incompat: &Incompatibility<DP::P, DP::VS, DP::M>,
        package_assignments: &FnvIndexMap<Id<DP::P>, PackageAssignments<DP::P, DP::VS, DP::M>>,
    ) -> SatisfiedMap<DP::P, DP::VS, DP::M> {
        let mut satisfied = SmallMap::Empty;
        for (package, incompat_term) in incompat.iter() {
            let pa = package_assignments.get(&package).expect("Must exist");
            satisfied.insert(package, pa.satisfier(package, &incompat_term.negate()));
        }
        satisfied
    }

    /// Earliest assignment in the partial solution before satisfier
    /// such that incompatibility is satisfied by the partial solution up to
    /// and including that assignment plus satisfier.
    #[allow(clippy::type_complexity)]
    fn find_previous_satisfier(
        incompat: &Incompatibility<DP::P, DP::VS, DP::M>,
        satisfier_package: Id<DP::P>,
        mut satisfied_map: SatisfiedMap<DP::P, DP::VS, DP::M>,
        package_assignments: &FnvIndexMap<Id<DP::P>, PackageAssignments<DP::P, DP::VS, DP::M>>,
        store: &Arena<Incompatibility<DP::P, DP::VS, DP::M>>,
    ) -> DecisionLevel {
        // First, let's retrieve the previous derivations and the initial accum_term.
        let satisfier_pa = package_assignments.get(&satisfier_package).unwrap();
        let (satisfier_cause, _gidx, _dl) = satisfied_map.get(&satisfier_package).unwrap();

        let accum_term = if let &Some(cause) = satisfier_cause {
            store[cause].get(satisfier_package).unwrap().negate()
        } else {
            satisfier_pa
                .decision
                .as_ref()
                .expect("must be a decision")
                .term
                .clone()
        };

        let incompat_term = incompat
            .get(satisfier_package)
            .expect("satisfier package not in incompat");

        satisfied_map.insert(
            satisfier_package,
            satisfier_pa.satisfier(
                satisfier_package,
                &accum_term.intersection(&incompat_term.negate()),
            ),
        );

        // Finally, let's identify the decision level of that previous satisfier.
        let (_, &(_, _, decision_level)) = satisfied_map
            .iter()
            .max_by_key(|(_p, (_, global_index, _))| global_index)
            .unwrap();
        decision_level.max(DecisionLevel::new(1))
    }

    pub(crate) fn current_decision_level(&self) -> DecisionLevel {
        self.current_decision_level
    }

    /// Retrieve the constraints on a package that will not change.
    #[cfg(feature = "unstable-state-api")]
    pub fn unchanging_term_for_package(&self, package: Id<DP::P>) -> Option<&Term<DP::VS>> {
        let pa = self.package_assignments.get(&package)?;

        let idx_newer = pa
            .dated_derivations
            .as_slice()
            .partition_point(|dd| dd.decision_level <= DecisionLevel::new(1));
        let idx = idx_newer.checked_sub(1)?;
        Some(&pa.dated_derivations[idx].accumulated_intersection)
    }
}

impl<P: Package, VS: VersionSet, M: Eq + Clone + Debug + Display> PackageAssignments<P, VS, M> {
    fn satisfier(
        &self,
        package: Id<P>,
        start_term: &Term<VS>,
    ) -> (Option<IncompId<P, VS, M>>, u32, DecisionLevel) {
        let empty = Term::empty();
        // Indicate if we found a satisfier in the list of derivations, otherwise it will be the decision.
        let idx = self
            .dated_derivations
            .as_slice()
            .partition_point(|dd| !dd.accumulated_intersection.is_disjoint(start_term));
        if let Some(dd) = self.dated_derivations.get(idx) {
            debug_assert_eq!(dd.accumulated_intersection.intersection(start_term), empty);
            return (Some(dd.cause), dd.global_index, dd.decision_level);
        }
        // If it wasn't found in the derivations,
        // it must be the decision which is last (if called in the right context).
        match &self.decision {
            Some(d) => (None, d.global_index, self.highest_decision_level),
            None => {
                unreachable!(
                    concat!(
                        "while processing package {:?}: ",
                        "accum_term = {} has overlap with incompat_term = {}, ",
                        "which means the last assignment should have been a decision, ",
                        "but instead it was a derivation. This shouldn't be possible! ",
                        "(Maybe your Version ordering is broken?)"
                    ),
                    package,
                    self.derived_term(),
                    start_term
                )
            }
        }
    }

    fn derived_term(&self) -> &Term<VS> {
        // The first derivation creates the package assignment. Removing that
        // derivation on backtrack removes the entire entry.
        &self
            .dated_derivations
            .last()
            .unwrap()
            .accumulated_intersection
    }

    fn term(&self) -> &Term<VS> {
        match &self.decision {
            Some(d) => &d.term,
            None => self.derived_term(),
        }
    }

    fn potential_package_filter(&self) -> Option<&VS> {
        if self.decision.is_some() {
            return None;
        }
        match self.derived_term() {
            Term::Positive(versions) => Some(versions),
            Term::Negative(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contradiction_cache_tracks_backtrack_generations() {
        let current_generation = ContradictionCache {
            decision_level: DecisionLevel::new(3),
            backtrack_generation: 1,
        };

        // A generation without a recorded backtrack target is still active.
        assert!(current_generation.is_contradicted(&[DecisionLevel::ZERO]));
        // Backtracking below the contradiction's decision level invalidates it.
        assert!(!current_generation.is_contradicted(&[DecisionLevel::ZERO, DecisionLevel::new(2)]));
        // Backtracking to or above that decision level preserves it.
        assert!(current_generation.is_contradicted(&[DecisionLevel::ZERO, DecisionLevel::new(3)]));

        let later_generation = ContradictionCache {
            decision_level: DecisionLevel::new(5),
            backtrack_generation: 2,
        };
        assert!(later_generation.is_contradicted(&[DecisionLevel::ZERO, DecisionLevel::new(3)]));
        assert!(!later_generation.is_contradicted(&[
            DecisionLevel::ZERO,
            DecisionLevel::new(3),
            DecisionLevel::new(4),
        ]));
    }
}
