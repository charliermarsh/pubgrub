// SPDX-License-Identifier: MPL-2.0

use pubgrub::{
    Dependencies, DependencyProvider, OfflineDependencyProvider, Package,
    PackageResolutionStatistics, PubGrubError, Ranges, VersionSet, resolve,
};
use std::convert::Infallible;

type NumVS = Ranges<u32>;

/// On a return to the same package, its saved terms may still be useful
/// even though the indices and levels of their derivations have changed.
#[cfg(feature = "unstable-state-api")]
#[test]
fn conflict_after_recreating_a_removed_history() {
    use pubgrub::{State, Term};

    type Solver = State<OfflineDependencyProvider<&'static str, NumVS>>;
    let mut initial = Solver::init("root", 1);
    let root = initial.root_package;
    initial.unit_propagation(root).unwrap();
    initial.add_package_version_dependencies(
        root,
        1,
        NumVS::singleton(1u32),
        ["gate", "a", "b", "c", "d"].map(|p| (p, NumVS::full())),
    );
    initial.unit_propagation(root).unwrap();
    let gate = initial.package_store.alloc("gate");
    initial.add_package_version_dependencies(gate, 1, NumVS::singleton(1u32), []);
    initial.unit_propagation(gate).unwrap();

    // Narrow the leaf in four steps to 5..7.
    let leaf = initial.package_store.alloc("leaf");
    for (p, r) in [("a", 1u32..100), ("b", 0..10), ("c", 5..100), ("d", 0..7)] {
        let id = initial.package_store.alloc(p);
        initial.add_package_version_dependencies(
            id,
            1,
            NumVS::singleton(1u32),
            [("leaf", NumVS::from_range_bounds(r))],
        );
        initial.unit_propagation(id).unwrap();
    }

    for suffix in [["c", "d"], ["d", "c"]] {
        let mut state = initial.clone();
        assert_eq!(state.backtrack_package(gate), Some(5));
        assert!(
            state
                .partial_solution
                .term_intersection_for_package(leaf)
                .is_none()
        );
        // Start one level earlier. In one run, diverge after the first two causes.
        for p in ["a", "b", suffix[0], suffix[1]] {
            let id = state.package_store.alloc(p);
            state.partial_solution.add_decision(id, 1);
            state.unit_propagation(id).unwrap();
            if p == suffix[0] {
                let range = if p == "c" { 5u32..10 } else { 1u32..7 };
                let expected = Term::Positive(NumVS::from_range_bounds(range));
                assert_eq!(
                    state.partial_solution.term_intersection_for_package(leaf),
                    Some(&expected)
                );
            }
        }
        let term = Term::Positive(NumVS::from_range_bounds(5u32..7));
        assert_eq!(
            state.partial_solution.term_intersection_for_package(leaf),
            Some(&term)
        );

        // A conflict undoes the last decision at its new level.
        let kept = state.package_store.alloc(suffix[0]);
        state.add_dependency(
            kept,
            NumVS::singleton(1u32),
            (leaf, NumVS::from_range_bounds(5u32..7).complement()),
        );
        assert!(
            state
                .unit_propagation(leaf)
                .unwrap()
                .into_iter()
                .next()
                .is_some()
        );
        let undone = state.package_store.alloc(suffix[1]);
        let decisions: Vec<_> = state.partial_solution.extract_solution().collect();
        assert!(decisions.contains(&(kept, 1)));
        assert!(!decisions.contains(&(undone, 1)));
    }
}

/// Sibling forks can reuse incompatibility IDs without sharing cached contradictions.
#[cfg(feature = "unstable-state-api")]
#[test]
fn sibling_forks_keep_contradiction_caches_independent() {
    use pubgrub::State;

    type Provider = OfflineDependencyProvider<&'static str, NumVS>;

    let mut base: State<Provider> = State::init("root", 0);
    base.unit_propagation(base.root_package).unwrap();
    base.add_package_version_dependencies(
        base.root_package,
        0,
        Ranges::singleton(0u32),
        [("foo", Ranges::full())],
    );
    base.unit_propagation(base.root_package).unwrap();
    let foo = base.package_store.alloc("foo");

    let arena = base.take_incompatibility_arena();
    let mut sibling = base.clone();
    base.restore_incompatibility_arena(arena);
    base.add_unavailable(
        foo,
        Ranges::singleton(1u32),
        "foo 1 is unavailable".to_string(),
    );
    base.add_package_version_dependencies(foo, 2, Ranges::singleton(2u32), []);
    assert!(
        base.unit_propagation(foo)
            .unwrap()
            .into_iter()
            .next()
            .is_none()
    );

    let mut first = base.clone();
    let arena = base.take_incompatibility_arena();
    sibling.restore_incompatibility_arena(arena);
    // This incompatibility reuses the ID cached by the first branch.
    sibling.add_unavailable(
        foo,
        Ranges::singleton(1u32),
        "foo 1 is unavailable".to_string(),
    );
    sibling.add_package_version_dependencies(foo, 1, Ranges::singleton(1u32), []);
    assert!(
        sibling
            .unit_propagation(foo)
            .unwrap()
            .into_iter()
            .next()
            .is_some()
    );
    assert!(
        first
            .unit_propagation(foo)
            .unwrap()
            .into_iter()
            .next()
            .is_none()
    );

    // Inherit a valid cached contradiction, then invalidate it only in the new fork.
    let mut backtracked = first.clone();
    assert_eq!(backtracked.backtrack_package(foo), Some(1));
    backtracked.add_package_version_dependencies(foo, 1, Ranges::singleton(1u32), []);
    assert!(
        backtracked
            .unit_propagation(foo)
            .unwrap()
            .into_iter()
            .next()
            .is_some()
    );
    assert!(
        first
            .unit_propagation(foo)
            .unwrap()
            .into_iter()
            .next()
            .is_none()
    );
}

#[test]
fn same_result_on_repeated_runs() {
    let mut dependency_provider = OfflineDependencyProvider::<_, NumVS>::new();

    dependency_provider.add_dependencies("c", 0u32, []);
    dependency_provider.add_dependencies("c", 2u32, []);
    dependency_provider.add_dependencies("b", 0u32, []);
    dependency_provider.add_dependencies("b", 1u32, [("c", Ranges::between(0u32, 1u32))]);

    dependency_provider.add_dependencies("a", 0u32, [("b", Ranges::full()), ("c", Ranges::full())]);

    let name = "a";
    let ver: u32 = 0;
    let one = resolve(&dependency_provider, name, ver);
    for _ in 0..10 {
        match (&one, &resolve(&dependency_provider, name, ver)) {
            (Ok(l), Ok(r)) => assert_eq!(l, r),
            _ => panic!("not the same result"),
        }
    }
}

#[test]
fn should_always_find_a_satisfier() {
    let mut dependency_provider = OfflineDependencyProvider::<_, NumVS>::new();
    dependency_provider.add_dependencies("a", 0u32, [("b", Ranges::empty())]);
    assert!(matches!(
        resolve(&dependency_provider, "a", 0u32),
        Err(PubGrubError::NoSolution { .. })
    ));

    dependency_provider.add_dependencies("c", 0u32, [("a", Ranges::full())]);
    assert!(matches!(
        resolve(&dependency_provider, "c", 0u32),
        Err(PubGrubError::NoSolution { .. })
    ));
}

#[test]
fn depend_on_self() {
    let mut dependency_provider = OfflineDependencyProvider::<_, NumVS>::new();
    dependency_provider.add_dependencies("a", 0u32, [("a", Ranges::full())]);
    assert!(resolve(&dependency_provider, "a", 0u32).is_ok());
    dependency_provider.add_dependencies("a", 66u32, [("a", Ranges::singleton(111u32))]);
    assert!(resolve(&dependency_provider, "a", 66u32).is_err());
}

/// Even if backtracking past an unavailable dependency with an incompatible self-dependency,
/// all required packages must be part of the solution.
#[test]
fn self_dependency_after_backtracking() {
    let mut dependency_provider = OfflineDependencyProvider::<_, NumVS>::new();
    dependency_provider.add_dependencies("root", 1u32, [("a", Ranges::full())]);
    dependency_provider.add_dependencies("a", 2u32, [("b", Ranges::singleton(1u32))]);
    dependency_provider.add_dependencies("a", 1u32, [("a", Ranges::higher_than(2u32))]);

    assert!(matches!(
        resolve(&dependency_provider, "root", 1u32),
        Err(PubGrubError::NoSolution(_))
    ));
}

/// Test the prioritization is stable across platforms.
///
/// https://github.com/pubgrub-rs/pubgrub/issues/373#issuecomment-3384608891
#[test]
fn same_result_across_platforms() {
    struct UnprioritizingDependencyProvider<P: Package, VS: VersionSet> {
        dependency_provider: OfflineDependencyProvider<P, VS>,
    }

    impl<P: Package, VS: VersionSet> UnprioritizingDependencyProvider<P, VS> {
        fn new() -> Self {
            Self {
                dependency_provider: OfflineDependencyProvider::new(),
            }
        }

        pub fn add_dependencies<I: IntoIterator<Item = (P, VS)>>(
            &mut self,
            package: P,
            version: impl Into<VS::V>,
            dependencies: I,
        ) {
            self.dependency_provider
                .add_dependencies(package, version, dependencies);
        }
    }

    impl<P: Package, VS: VersionSet> DependencyProvider for UnprioritizingDependencyProvider<P, VS> {
        type P = P;
        type V = VS::V;
        type VS = VS;
        type M = String;
        type Priority = u32;
        type Err = Infallible;

        fn choose_version(&self, package: &P, range: &VS) -> Result<Option<VS::V>, Infallible> {
            self.dependency_provider.choose_version(package, range)
        }

        fn prioritize(
            &self,
            _package: &Self::P,
            _range: &Self::VS,
            _package_statistics: &PackageResolutionStatistics,
        ) -> Self::Priority {
            0
        }

        fn get_dependencies(
            &self,
            package: &P,
            version: &VS::V,
        ) -> Result<Dependencies<P, VS, Self::M>, Infallible> {
            self.dependency_provider.get_dependencies(package, version)
        }
    }

    let mut dependency_provider = UnprioritizingDependencyProvider::<_, NumVS>::new();

    let x = (0..1000)
        .map(|i| (i.to_string(), Ranges::full()))
        .collect::<Vec<_>>();
    dependency_provider.add_dependencies("root".to_string(), 1u32, x);

    for i in 0..1000 {
        let x = (0..1000)
            .filter(|j| *j != i)
            .map(|i| (i.to_string(), Ranges::<u32>::singleton(1u32)))
            .collect::<Vec<_>>();
        dependency_provider.add_dependencies(i.to_string(), 2u32, x);
        dependency_provider.add_dependencies(i.to_string(), 1u32, []);
    }

    let name = "root".to_string();
    let ver: u32 = 1;
    let resolution = resolve(&dependency_provider, name, ver).unwrap();
    let (p, _v) = resolution.into_iter().find(|(_p, v)| *v == 2).unwrap();
    assert_eq!(p, "0".to_string());
}
