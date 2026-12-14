//! Recursive saturation, after
//!
//! > T. van Dijk, J. Meijer, J. van de Pol, *Multi-core on-the-fly
//! > saturation*, TACAS 2019
//! > ([doi:10.1007/978-3-030-17465-1_4](https://doi.org/10.1007/978-3-030-17465-1_4)).
//!
//! Given a set of vectors and a list of events, saturation computes the vectors
//! that are reachable by firing the events in any order. An event is a
//! transition relation that only touches the positions from its `top` on (see
//! [`SaturationEvent`]). Saturation closes the set under the events of the
//! deeper levels before those of a level are fired, which keeps the
//! intermediate diagrams small.
//!
//! Unlike the node-wise saturation of Ciardo et al., this never updates nodes
//! in place and fires the events with the ordinary relational product, so the
//! only extra state is the memoization of the saturated nodes. At the `top`
//! level of a group of events, the node is closed by firing each event on the
//! whole node, and saturating the children again whenever that grew it. Above
//! it, the children of a node are independent and saturated in parallel.
//!
//! The relations of the events are provided by a closure that is called with
//! the node an event is about to fire on. This allows learning the relations
//! on the fly, for exactly the states that saturation reaches.

use oxidd_core::error::OutOfMemory;
use oxidd_core::util::{EdgeDropGuard, Own, Ref};
use oxidd_core::{ApplyCache, LevelNo, Node};

use crate::apply_rec::{
    apply_relational_predecessors, apply_relational_successors, apply_union, spine,
};
use crate::recursor::{Recursor, SequentialRecursor};
use crate::{LDDManager, LDDOp, LDDTerminal, SaturationEvent, make_node, stat};

/// Returns `N*(q)`, the smallest superset of the vectors denoted by `q` that is
/// closed under every event in `events` whose `top` is `>= level`, where `q`
/// resides at `level`.
///
/// Before event `e` fires on a node `set` at its `top` level, saturation calls
/// `relation(e, set)` and fires the relation it returns. The relation may grow
/// between calls, for example by learning the transitions of the vectors in
/// `set`. With a parallel recursor, `relation` is called from any worker, also
/// concurrently.
///
/// An error returned by `relation` stops saturation and is returned; running
/// out of memory is converted into `E`.
///
/// With `progress = Some((max_level, report))`, `report(level, node)` is
/// called with the node saturation is working on at every `level <=
/// max_level`, after its children were saturated and after every round of
/// firing that grew it. At `level` 0, every such node is a subset of the
/// result, and the nodes reported for one call only grow.
///
/// The results are memoized in the apply cache, keyed on `epoch`, which stands
/// in for the relations: calls with the same `epoch` share their cached
/// results, so it has to differ whenever the relations differ. In particular, a
/// result that was memoized before a relation grew does not include the new
/// transitions, so a caller that learns relations has to repeat the call with a
/// new epoch until the relations no longer change.
#[allow(clippy::too_many_arguments)]
pub(crate) fn saturate<M, R, F, E>(
    manager: &M,
    rec: R,
    level: LevelNo,
    q: Ref<'_, M::Edge>,
    events: &[SaturationEvent<Ref<'_, M::Edge>>],
    epoch: u32,
    relation: &F,
    progress: Option<(LevelNo, &Progress<'_, M>)>,
) -> Result<Own<M::Edge>, E>
where
    M: LDDManager,
    R: SatRecursor<M, F, E>,
    F: ?Sized + Fn(usize, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E>,
    E: From<OutOfMemory>,
{
    let levels = events.iter().map(|e| e.top as usize + 1).max().unwrap_or(0);
    let mut events_at = vec![Vec::new(); levels];
    for (index, event) in events.iter().enumerate() {
        events_at[event.top as usize].push(index);
    }

    let saturation = Saturation {
        manager,
        events,
        events_at,
        epoch,
        relation,
        progress,
    };
    saturation.saturate(rec, level, q)
}

/// Called with a node at a level of at most the given one every time
/// saturation changes it, see [`saturate`].
pub(crate) type Progress<'a, M> =
    dyn for<'r> Fn(LevelNo, Ref<'r, <M as oxidd_core::Manager>::Edge>) + Sync + 'a;

/// The information that stays the same during a whole saturation run.
pub(crate) struct Saturation<'a, M: LDDManager, F: ?Sized> {
    manager: &'a M,
    events: &'a [SaturationEvent<Ref<'a, M::Edge>>],
    /// The indices of the events per `top` level.
    events_at: Vec<Vec<usize>>,
    /// The number that the cache entries of this call are keyed on.
    epoch: u32,
    /// Returns the relation of an event, see [`saturate`].
    relation: &'a F,
    /// Reports the nodes at the levels up to the given one as they grow.
    progress: Option<(LevelNo, &'a Progress<'a, M>)>,
}

/// The `(value, saturated child)` pairs of a node, in spine order.
type Children<M> = Vec<(
    <M as oxidd_core::Manager>::InnerNodeValue,
    Own<<M as oxidd_core::Manager>::Edge>,
)>;

/// How saturation recurses on the independent sub-problems: one after the
/// other, or forked onto the worker pool.
pub(crate) trait SatRecursor<M: LDDManager, F: ?Sized, E>: Recursor<M> {
    /// Saturates the first `len` children of the spine `spine` at `level + 1`.
    fn saturate_children(
        self,
        sat: &Saturation<'_, M, F>,
        level: LevelNo,
        spine: Ref<'_, M::Edge>,
        len: usize,
    ) -> Result<Children<M>, E>;

    /// Fires the events `events` of `level` on `current`, and returns
    /// `current` united with the successors.
    ///
    /// Not every successor of a successor needs to be included: the caller
    /// repeats this until nothing changes.
    fn fire_events(
        self,
        sat: &Saturation<'_, M, F>,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        events: &[usize],
    ) -> Result<Own<M::Edge>, E>;
}

impl<M, F, E> SatRecursor<M, F, E> for SequentialRecursor
where
    M: LDDManager,
    F: ?Sized + Fn(usize, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E>,
    E: From<OutOfMemory>,
{
    fn saturate_children(
        self,
        sat: &Saturation<'_, M, F>,
        level: LevelNo,
        spine: Ref<'_, M::Edge>,
        len: usize,
    ) -> Result<Children<M>, E> {
        sat.saturate_children_seq(self, level, spine, len)
    }

    fn fire_events(
        self,
        sat: &Saturation<'_, M, F>,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        events: &[usize],
    ) -> Result<Own<M::Edge>, E> {
        sat.fire_events_seq(self, level, current, events)
    }
}

impl<M, F, E> Saturation<'_, M, F>
where
    M: LDDManager,
    F: ?Sized + Fn(usize, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E>,
    E: From<OutOfMemory>,
{
    /// Returns `N*(q)` for `q` at `level`, memoized on `q` and the epoch.
    fn saturate<R: SatRecursor<M, F, E>>(
        &self,
        rec: R,
        level: LevelNo,
        q: Ref<'_, M::Edge>,
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        stat!(call LDDOp::Saturate);

        // Terminals are fixed points, and below the deepest top no event applies.
        if matches!(manager.get_node(q), Node::Terminal(_))
            || level as usize >= self.events_at.len()
        {
            return Ok(manager.clone_edge(q));
        }

        stat!(cache_query LDDOp::Saturate);
        if let Some(([result], [])) =
            manager
                .apply_cache()
                .get_extended(manager, LDDOp::Saturate, (&[q], &[self.epoch]))
        {
            stat!(cache_hit LDDOp::Saturate);
            return Ok(result);
        }

        let mut current = EdgeDropGuard::new(manager, self.saturate_below(rec, level, q)?);
        self.report(level, current.borrowed());
        let events_here = &self.events_at[level as usize];
        if !events_here.is_empty() {
            // Fire the events of this level until nothing changes, saturating
            // the children again after a round that grew the node.
            loop {
                let before = EdgeDropGuard::new(manager, manager.clone_edge(current.borrowed()));
                current = EdgeDropGuard::new(
                    manager,
                    rec.fire_events(self, level, current.borrowed(), events_here)?,
                );

                if current.borrowed() == before.borrowed() {
                    break;
                }
                self.report(level, current.borrowed());
                current = EdgeDropGuard::new(
                    manager,
                    self.saturate_below(rec, level, current.borrowed())?,
                );
                self.report(level, current.borrowed());
            }
        }

        let result = current.into_edge();
        manager.apply_cache().add_extended(
            manager,
            LDDOp::Saturate,
            (&[q], &[self.epoch]),
            (&[result.borrowed()], &[]),
        );
        Ok(result)
    }

    /// Calls the progress report with `node` at `level`, if it asks for that
    /// level.
    fn report(&self, level: LevelNo, node: Ref<'_, M::Edge>) {
        if let Some((max_level, report)) = self.progress
            && level <= max_level
        {
            report(level, node);
        }
    }

    /// Fires event `e` (of `level`) on `current` and returns `current` united
    /// with its successors.
    fn fire<R: Recursor<M>>(
        &self,
        rec: R,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        e: usize,
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        let relation = EdgeDropGuard::new(manager, (self.relation)(e, current)?);
        let successors = EdgeDropGuard::new(
            manager,
            apply_relational_successors(
                manager,
                rec,
                level,
                current,
                relation.borrowed(),
                self.events[e].meta_at_top,
            )?,
        );
        Ok(apply_union(
            manager,
            rec,
            level,
            current,
            successors.borrowed(),
        )?)
    }

    /// Returns the node at `level` with the values of `q` and their children
    /// saturated, which is `q` closed under the events below `level`.
    fn saturate_below<R: SatRecursor<M, F, E>>(
        &self,
        rec: R,
        level: LevelNo,
        q: Ref<'_, M::Edge>,
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        let len = spine(manager, q).count();
        let mut children = rec
            .saturate_children(self, level, q, len)?
            .into_iter()
            .rev();

        let mut result = EdgeDropGuard::new(manager, manager.get_terminal(LDDTerminal::Empty)?);
        while let Some((value, down)) = children.next() {
            match make_node(manager, level, &value, down, result.into_edge()) {
                Ok(node) => result = EdgeDropGuard::new(manager, node),
                Err(err) => {
                    for (_, down) in children {
                        manager.drop_edge(down);
                    }
                    return Err(err.into());
                }
            }
        }
        Ok(result.into_edge())
    }

    /// Implements [`SatRecursor::fire_events`] without splitting: each event
    /// fires on the result of the previous one.
    fn fire_events_seq<R: Recursor<M>>(
        &self,
        rec: R,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        events: &[usize],
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        let mut current = EdgeDropGuard::new(manager, manager.clone_edge(current));
        for &e in events {
            current = EdgeDropGuard::new(manager, self.fire(rec, level, current.borrowed(), e)?);
        }
        Ok(current.into_edge())
    }

    /// Implements [`SatRecursor::saturate_children`] without splitting.
    fn saturate_children_seq<R: SatRecursor<M, F, E>>(
        &self,
        rec: R,
        level: LevelNo,
        q: Ref<'_, M::Edge>,
        len: usize,
    ) -> Result<Children<M>, E> {
        let mut children = Vec::with_capacity(len);
        for (value, down) in spine(self.manager, q).take(len) {
            match self.saturate(rec, level + 1, down) {
                Ok(down) => children.push((value.clone(), down)),
                Err(err) => {
                    for (_, down) in children {
                        self.manager.drop_edge(down);
                    }
                    return Err(err);
                }
            }
        }
        Ok(children)
    }
}

/// Returns `μX. q ∪ (constraint ∩ pre(X))`, the vectors of `q` and those of
/// `constraint` that reach `q` through vectors of `constraint` only, where
/// `pre` takes one step back along any event in `events` whose `top` is
/// `>= level`.
///
/// Computed by constrained saturation:
///
/// > Y. Zhao, G. Ciardo, *Symbolic CTL model checking of asynchronous systems
/// > using constrained saturation*, ATVA 2009.
///
/// Both `q` and `constraint` reside at `level`. Before event `e` fires backward
/// on a node `set` within `constraint` at its `top` level, saturation calls
/// `relation(e, set, constraint)` and fires the relation it returns. The
/// relation may grow between calls, for example by learning transitions from
/// the source states in `constraint` or target states in `set`. With a parallel
/// recursor, `relation` is called from any worker, also concurrently.
///
/// An error returned by `relation` stops saturation and is returned; running
/// out of memory is converted into `E`.
///
/// With `progress = Some((max_level, report))`, `report(level, node)` is
/// called with the node saturation is working on at every `level <=
/// max_level`, after its children were saturated and after every round of
/// firing that grew it. At `level` 0, every such node is a subset of the
/// result, and the nodes reported for one call only grow.
///
/// Results are memoized in the apply cache under `(node, constraint, epoch)`,
/// where `epoch` stands in for the relations: calls with the same `epoch` share
/// their cached results, so it has to differ whenever the relations differ. In
/// particular, a result that was memoized before a relation grew does not
/// include the new transitions, so a caller that learns relations has to repeat
/// the call with a new epoch until the relations no longer change.
#[allow(clippy::too_many_arguments)]
pub(crate) fn saturate_predecessors<M, R, F, E>(
    manager: &M,
    rec: R,
    level: LevelNo,
    q: Ref<'_, M::Edge>,
    constraint: Ref<'_, M::Edge>,
    events: &[SaturationEvent<Ref<'_, M::Edge>>],
    epoch: u32,
    relation: &F,
    progress: Option<(LevelNo, &Progress<'_, M>)>,
) -> Result<Own<M::Edge>, E>
where
    M: LDDManager,
    R: ConstrainedSatRecursor<M, F, E>,
    F: ?Sized + Fn(usize, Ref<'_, M::Edge>, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E>,
    E: From<OutOfMemory>,
{
    let levels = events.iter().map(|e| e.top as usize + 1).max().unwrap_or(0);
    let mut events_at = vec![Vec::new(); levels];
    for (index, event) in events.iter().enumerate() {
        debug_assert!(
            event.top >= level,
            "every event must have top >= level ({} < {level})",
            event.top
        );
        events_at[event.top as usize].push(index);
    }

    let saturation = ConstrainedSaturation {
        manager,
        events,
        events_at,
        epoch,
        relation,
        progress,
    };
    saturation.saturate(rec, level, q, constraint)
}

/// The information that stays the same during a constrained predecessor
/// saturation run.
pub(crate) struct ConstrainedSaturation<'a, M: LDDManager, F: ?Sized> {
    manager: &'a M,
    events: &'a [SaturationEvent<Ref<'a, M::Edge>>],
    /// The indices of the events per `top` level.
    events_at: Vec<Vec<usize>>,
    /// The number that the cache entries of this call are keyed on.
    epoch: u32,
    /// Returns the relation of an event, see [`saturate_predecessors`].
    relation: &'a F,
    /// Reports the nodes at the levels up to the given one as they grow.
    progress: Option<(LevelNo, &'a Progress<'a, M>)>,
}

/// One entry of a node's spine paired with the matching down-branch of
/// `constraint`, if `constraint` contains the same value.
type ChildPair<'a, M> = (
    &'a <M as oxidd_core::Manager>::InnerNodeValue,
    Ref<'a, <M as oxidd_core::Manager>::Edge>,
    Option<Ref<'a, <M as oxidd_core::Manager>::Edge>>,
);

/// How constrained predecessor saturation recurses on independent sub-problems:
/// sequentially, or forked onto the worker pool.
pub(crate) trait ConstrainedSatRecursor<M: LDDManager, F: ?Sized, E>: Recursor<M> {
    /// Saturates the child pairs `pairs` at `level + 1`.
    fn saturate_children(
        self,
        sat: &ConstrainedSaturation<'_, M, F>,
        level: LevelNo,
        pairs: &[ChildPair<'_, M>],
    ) -> Result<Children<M>, E>;

    /// Fires the events `events` of `level` backward on `current` within
    /// `constraint`, and returns `current` united with the predecessors.
    fn fire_events(
        self,
        sat: &ConstrainedSaturation<'_, M, F>,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        constraint: Ref<'_, M::Edge>,
        events: &[usize],
    ) -> Result<Own<M::Edge>, E>;
}

impl<M, F, E> ConstrainedSatRecursor<M, F, E> for SequentialRecursor
where
    M: LDDManager,
    F: ?Sized + Fn(usize, Ref<'_, M::Edge>, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E>,
    E: From<OutOfMemory>,
{
    fn saturate_children(
        self,
        sat: &ConstrainedSaturation<'_, M, F>,
        level: LevelNo,
        pairs: &[ChildPair<'_, M>],
    ) -> Result<Children<M>, E> {
        sat.saturate_children_seq(self, level, pairs)
    }

    fn fire_events(
        self,
        sat: &ConstrainedSaturation<'_, M, F>,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        constraint: Ref<'_, M::Edge>,
        events: &[usize],
    ) -> Result<Own<M::Edge>, E> {
        sat.fire_events_seq(self, level, current, constraint, events)
    }
}

impl<M, F, E> ConstrainedSaturation<'_, M, F>
where
    M: LDDManager,
    F: ?Sized + Fn(usize, Ref<'_, M::Edge>, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E>,
    E: From<OutOfMemory>,
{
    /// Returns `q` closed under the events at `level` and below within
    /// `constraint`, memoized on `(q, constraint, epoch)`.
    fn saturate<R: ConstrainedSatRecursor<M, F, E>>(
        &self,
        rec: R,
        level: LevelNo,
        q: Ref<'_, M::Edge>,
        constraint: Ref<'_, M::Edge>,
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        stat!(call LDDOp::SaturatePredecessors);

        // Terminals are fixed points, an empty constraint admits no
        // predecessors, and below the deepest top no event applies.
        if level as usize >= self.events_at.len()
            || matches!(manager.get_node(q), Node::Terminal(_))
            || matches!(manager.get_node(constraint), Node::Terminal(_))
        {
            return Ok(manager.clone_edge(q));
        }

        stat!(cache_query LDDOp::SaturatePredecessors);
        if let Some(([result], [])) = manager.apply_cache().get_extended(
            manager,
            LDDOp::SaturatePredecessors,
            (&[q, constraint], &[self.epoch]),
        ) {
            stat!(cache_hit LDDOp::SaturatePredecessors);
            return Ok(result);
        }

        let mut current =
            EdgeDropGuard::new(manager, self.saturate_below(rec, level, q, constraint)?);
        self.report(level, current.borrowed());
        let events_here = &self.events_at[level as usize];
        if !events_here.is_empty() {
            // Fire the events of this level until nothing changes, saturating
            // the children again after a round that grew the node.
            loop {
                let before = EdgeDropGuard::new(manager, manager.clone_edge(current.borrowed()));
                current = EdgeDropGuard::new(
                    manager,
                    rec.fire_events(self, level, current.borrowed(), constraint, events_here)?,
                );

                if current.borrowed() == before.borrowed() {
                    break;
                }
                self.report(level, current.borrowed());
                current = EdgeDropGuard::new(
                    manager,
                    self.saturate_below(rec, level, current.borrowed(), constraint)?,
                );
                self.report(level, current.borrowed());
            }
        }

        let result = current.into_edge();
        manager.apply_cache().add_extended(
            manager,
            LDDOp::SaturatePredecessors,
            (&[q, constraint], &[self.epoch]),
            (&[result.borrowed()], &[]),
        );
        Ok(result)
    }

    /// Calls the progress report with `node` at `level`, if it asks for that
    /// level.
    fn report(&self, level: LevelNo, node: Ref<'_, M::Edge>) {
        if let Some((max_level, report)) = self.progress
            && level <= max_level
        {
            report(level, node);
        }
    }

    /// Fires event `e` (of `level`) backward on `current` within `constraint`
    /// and returns `current` united with its predecessors.
    fn fire<R: Recursor<M>>(
        &self,
        rec: R,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        constraint: Ref<'_, M::Edge>,
        e: usize,
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        let relation = EdgeDropGuard::new(manager, (self.relation)(e, current, constraint)?);
        let predecessors = EdgeDropGuard::new(
            manager,
            apply_relational_predecessors(
                manager,
                rec,
                level,
                current,
                relation.borrowed(),
                self.events[e].meta_at_top,
                constraint,
            )?,
        );
        Ok(apply_union(
            manager,
            rec,
            level,
            current,
            predecessors.borrowed(),
        )?)
    }

    /// Returns the node at `level` with the values of `q` and every child
    /// saturated against the matching child of `constraint`.
    fn saturate_below<R: ConstrainedSatRecursor<M, F, E>>(
        &self,
        rec: R,
        level: LevelNo,
        q: Ref<'_, M::Edge>,
        constraint: Ref<'_, M::Edge>,
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        if level as usize + 1 >= self.events_at.len() {
            return Ok(manager.clone_edge(q));
        }

        let mut pairs = Vec::new();
        let mut c_spine = spine(manager, constraint).peekable();
        for (value, down) in spine(manager, q) {
            // Both spines are strictly increasing in value, so `constraint` is
            // walked once.
            while c_spine.peek().is_some_and(|(cv, _)| *cv < value) {
                c_spine.next();
            }
            let c_down = match c_spine.peek() {
                Some((cv, cd)) if *cv == value => {
                    let cd = *cd;
                    c_spine.next();
                    Some(cd)
                }
                _ => None,
            };
            pairs.push((value, down, c_down));
        }

        let mut children = rec
            .saturate_children(self, level, &pairs)?
            .into_iter()
            .rev();

        let mut result = EdgeDropGuard::new(manager, manager.get_terminal(LDDTerminal::Empty)?);
        while let Some((value, down)) = children.next() {
            match make_node(manager, level, &value, down, result.into_edge()) {
                Ok(node) => result = EdgeDropGuard::new(manager, node),
                Err(err) => {
                    for (_, down) in children {
                        manager.drop_edge(down);
                    }
                    return Err(err.into());
                }
            }
        }
        Ok(result.into_edge())
    }

    /// Implements [`ConstrainedSatRecursor::fire_events`] without splitting:
    /// each event fires on the result of the previous one.
    fn fire_events_seq<R: Recursor<M>>(
        &self,
        rec: R,
        level: LevelNo,
        current: Ref<'_, M::Edge>,
        constraint: Ref<'_, M::Edge>,
        events: &[usize],
    ) -> Result<Own<M::Edge>, E> {
        let manager = self.manager;
        let mut current = EdgeDropGuard::new(manager, manager.clone_edge(current));
        for &e in events {
            current = EdgeDropGuard::new(
                manager,
                self.fire(rec, level, current.borrowed(), constraint, e)?,
            );
        }
        Ok(current.into_edge())
    }

    /// Implements [`ConstrainedSatRecursor::saturate_children`] without
    /// splitting.
    fn saturate_children_seq<R: ConstrainedSatRecursor<M, F, E>>(
        &self,
        rec: R,
        level: LevelNo,
        pairs: &[ChildPair<'_, M>],
    ) -> Result<Children<M>, E> {
        let mut children = Vec::with_capacity(pairs.len());
        for &(value, down, c_down) in pairs {
            let sat_down = match c_down {
                Some(c_down) => self.saturate(rec, level + 1, down, c_down),
                None => Ok(self.manager.clone_edge(down)),
            };
            match sat_down {
                Ok(down) => children.push((value.clone(), down)),
                Err(err) => {
                    for (_, down) in children {
                        self.manager.drop_edge(down);
                    }
                    return Err(err);
                }
            }
        }
        Ok(children)
    }
}

#[cfg(feature = "multi-threading")]
mod mt {
    use oxidd_core::error::OutOfMemory;
    use oxidd_core::util::{EdgeDropGuard, Own, Ref};
    use oxidd_core::{HasWorkers, LevelNo};

    use crate::apply_rec::apply_union;
    use crate::recursor::mt::ParallelRecursor;
    use crate::recursor::{Recursor, SequentialRecursor};
    use crate::{LDDManager, collect_children};

    use super::{
        ChildPair, Children, ConstrainedSatRecursor, ConstrainedSaturation, SatRecursor, Saturation,
    };

    /// Returns the spine of `set` without its first `n` entries.
    fn spine_skip<'a, M: LDDManager>(
        manager: &'a M,
        mut set: Ref<'a, M::Edge>,
        n: usize,
    ) -> Ref<'a, M::Edge> {
        for _ in 0..n {
            let (_, right) = collect_children(manager.get_node(set).unwrap_inner());
            set = right;
        }
        set
    }

    /// Splits the children of a node, and the events of a level, in two halves
    /// that are processed in parallel, until the split depth is reached. The
    /// relation closure is called from every worker, so it must be `Sync`.
    impl<M, F, E> SatRecursor<M, F, E> for ParallelRecursor
    where
        M: LDDManager + HasWorkers,
        M::Edge: Send + Sync,
        M::InnerNodeValue: Send + Sync,
        F: ?Sized + Fn(usize, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E> + Sync,
        E: From<OutOfMemory> + Send,
    {
        fn saturate_children(
            self,
            sat: &Saturation<'_, M, F>,
            level: LevelNo,
            spine: Ref<'_, M::Edge>,
            len: usize,
        ) -> Result<Children<M>, E> {
            if Recursor::<M>::should_switch_to_sequential(self) {
                return sat.saturate_children_seq(SequentialRecursor, level, spine, len);
            }
            if len < 2 {
                return sat.saturate_children_seq(self, level, spine, len);
            }

            let manager = sat.manager;
            let mid = len / 2;
            let rest = spine_skip(manager, spine, mid);
            let (first, second) = self.join(
                manager,
                |rec| SatRecursor::saturate_children(rec, sat, level, spine, mid),
                |rec| SatRecursor::saturate_children(rec, sat, level, rest, len - mid),
            );
            match (first, second) {
                (Ok(mut first), Ok(second)) => {
                    first.extend(second);
                    Ok(first)
                }
                (Err(error), other) | (other, Err(error)) => {
                    for (_, down) in other.into_iter().flatten() {
                        manager.drop_edge(down);
                    }
                    Err(error)
                }
            }
        }

        /// Fires both halves of the events on `current` (Jacobi) and unites
        /// the results; within a half, the events fire one after the other.
        fn fire_events(
            self,
            sat: &Saturation<'_, M, F>,
            level: LevelNo,
            current: Ref<'_, M::Edge>,
            events: &[usize],
        ) -> Result<Own<M::Edge>, E> {
            if Recursor::<M>::should_switch_to_sequential(self) {
                return sat.fire_events_seq(SequentialRecursor, level, current, events);
            }
            if events.len() < 2 {
                return sat.fire_events_seq(self, level, current, events);
            }

            let manager = sat.manager;
            let (first, second) = events.split_at(events.len() / 2);
            let (first, second) = self.join(
                manager,
                |rec| SatRecursor::fire_events(rec, sat, level, current, first),
                |rec| SatRecursor::fire_events(rec, sat, level, current, second),
            );
            // Guard both halves before propagating an error, so that the
            // result of the other half is dropped.
            let first = first.map(|edge| EdgeDropGuard::new(manager, edge));
            let second = second.map(|edge| EdgeDropGuard::new(manager, edge));
            let (first, second) = (first?, second?);
            Ok(apply_union(
                manager,
                self,
                level,
                first.borrowed(),
                second.borrowed(),
            )?)
        }
    }

    /// Splits the child pairs of a node, and the events of a level, in two
    /// halves that are processed in parallel, until the split depth is reached.
    /// The relation closure is called from every worker, so it must be `Sync`.
    impl<M, F, E> ConstrainedSatRecursor<M, F, E> for ParallelRecursor
    where
        M: LDDManager + HasWorkers,
        M::Edge: Send + Sync,
        M::InnerNodeValue: Send + Sync,
        F: ?Sized + Fn(usize, Ref<'_, M::Edge>, Ref<'_, M::Edge>) -> Result<Own<M::Edge>, E> + Sync,
        E: From<OutOfMemory> + Send,
    {
        fn saturate_children(
            self,
            sat: &ConstrainedSaturation<'_, M, F>,
            level: LevelNo,
            pairs: &[ChildPair<'_, M>],
        ) -> Result<Children<M>, E> {
            if Recursor::<M>::should_switch_to_sequential(self) {
                return sat.saturate_children_seq(SequentialRecursor, level, pairs);
            }
            if pairs.len() < 2 {
                return sat.saturate_children_seq(self, level, pairs);
            }

            let manager = sat.manager;
            let (first, second) = pairs.split_at(pairs.len() / 2);
            let (first, second) = self.join(
                manager,
                |rec| ConstrainedSatRecursor::saturate_children(rec, sat, level, first),
                |rec| ConstrainedSatRecursor::saturate_children(rec, sat, level, second),
            );
            match (first, second) {
                (Ok(mut first), Ok(second)) => {
                    first.extend(second);
                    Ok(first)
                }
                (Err(error), other) | (other, Err(error)) => {
                    for (_, down) in other.into_iter().flatten() {
                        manager.drop_edge(down);
                    }
                    Err(error)
                }
            }
        }

        /// Fires both halves of the events on `current` (Jacobi) and unites
        /// the results; within a half, the events fire one after the other.
        fn fire_events(
            self,
            sat: &ConstrainedSaturation<'_, M, F>,
            level: LevelNo,
            current: Ref<'_, M::Edge>,
            constraint: Ref<'_, M::Edge>,
            events: &[usize],
        ) -> Result<Own<M::Edge>, E> {
            if Recursor::<M>::should_switch_to_sequential(self) {
                return sat.fire_events_seq(SequentialRecursor, level, current, constraint, events);
            }
            if events.len() < 2 {
                return sat.fire_events_seq(self, level, current, constraint, events);
            }

            let manager = sat.manager;
            let (first, second) = events.split_at(events.len() / 2);
            let (first, second) = self.join(
                manager,
                |rec| {
                    ConstrainedSatRecursor::fire_events(rec, sat, level, current, constraint, first)
                },
                |rec| {
                    ConstrainedSatRecursor::fire_events(
                        rec, sat, level, current, constraint, second,
                    )
                },
            );
            // Guard both halves before propagating an error, so that the
            // result of the other half is dropped.
            let first = first.map(|edge| EdgeDropGuard::new(manager, edge));
            let second = second.map(|edge| EdgeDropGuard::new(manager, edge));
            let (first, second) = (first?, second?);
            Ok(apply_union(
                manager,
                self,
                level,
                first.borrowed(),
                second.borrowed(),
            )?)
        }
    }
}
