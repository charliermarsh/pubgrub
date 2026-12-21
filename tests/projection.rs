// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "unstable-state-api")]

use pubgrub::{Map, OfflineDependencyProvider, Ranges, State};

type Provider = OfflineDependencyProvider<&'static str, Ranges<u32>>;

#[test]
fn active_edges_and_support_in_a_diamond_with_a_cycle() {
    let mut state = State::<Provider>::init("root", 1);
    let root = state.root_package;
    let left = state.package_store.alloc("left");
    let right = state.package_store.alloc("right");
    let proxy = state.package_store.alloc("proxy");
    let shared = state.package_store.alloc("shared");
    let child = state.package_store.alloc("child");
    let one = Ranges::singleton(1u32);
    state.add_dependency(root, one.clone(), (left, one.clone()));
    state.add_dependency(root, one.clone(), (right, one.clone()));
    state.add_dependency(left, one.clone(), (proxy, Ranges::higher_than(1u32)));
    state.add_dependency(right, one.clone(), (shared, one.clone()));
    state.add_dependency(proxy, one.clone(), (shared, one.clone()));
    state.add_dependency(shared, one.clone(), (child, one.clone()));
    state.add_dependency(child, one.clone(), (shared, Ranges::full()));
    // A constraint from a different version must stay inactive.
    state.add_dependency(
        left,
        Ranges::singleton(2u32),
        (shared, Ranges::singleton(3u32)),
    );
    let solution: Map<_, _> = [root, left, right, proxy, shared, child]
        .into_iter()
        .map(|id| (id, 1))
        .collect();
    let graph = state
        .solved_graph(&solution, |id| Some(if id == left { 1 } else { 2 }))
        .unwrap();
    assert_eq!(graph.support(root), None);
    assert_eq!(graph.support(proxy), Some(1));
    assert_eq!(graph.support(shared), Some(3));
    assert_eq!(graph.support(child), Some(3));
    assert_eq!(
        graph.requirements(left).collect::<Vec<_>>(),
        vec![(proxy, &Ranges::higher_than(1u32))]
    );
    assert_eq!(
        graph.requirements(right).collect::<Vec<_>>(),
        vec![(shared, &one)]
    );
}

#[test]
fn rejects_missing_incompatible_and_unreachable_assignments() {
    let mut state = State::<Provider>::init("root", 1);
    let root = state.root_package;
    let child = state.package_store.alloc("child");
    let stray = state.package_store.alloc("other");
    state.add_dependency(root, Ranges::full(), (child, Ranges::singleton(1u32)));
    let mut solution: Map<_, _> = [(root, 1)].into_iter().collect();
    assert!(state.solved_graph(&solution, |_| Some(1)).is_none());
    solution.insert(child, 2);
    assert!(state.solved_graph(&solution, |_| Some(1)).is_none());
    solution.insert(child, 1);
    assert!(state.solved_graph(&solution, |_| Some(1)).is_some());
    solution.insert(stray, 1);
    assert!(state.solved_graph(&solution, |_| Some(1)).is_none());
}

#[test]
fn labels_each_direct_dependency_once() {
    let mut state = State::<Provider>::init("root", 1);
    let root = state.root_package;
    let child = state.package_store.alloc("child");
    state.add_dependency(root, Ranges::full(), (child, Ranges::higher_than(1u32)));
    state.add_dependency(
        root,
        Ranges::full(),
        (child, Ranges::strictly_lower_than(3u32)),
    );
    let solution: Map<_, _> = [(root, 1), (child, 2)].into_iter().collect();
    assert!(state.solved_graph(&solution, |_| None).is_none());
    assert!(state.solved_graph(&solution, |_| Some(0)).is_none());
    let mut label = Some(4);
    let graph = state.solved_graph(&solution, |_| label.take()).unwrap();
    assert_eq!(graph.support(child), Some(4));
    assert_eq!(graph.requirements(root).count(), 2);
}
