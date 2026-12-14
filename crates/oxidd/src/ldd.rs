//! List decision diagrams (LDDs)

// spell-checker:ignore Ciardo,Marmorstein,Siminiceanu,STTT

cfg_if::cfg_if! {
    if #[cfg(feature = "manager-pointer")] {
        pub use pointer::{LDDFunction, LDDManagerRef};
    } else if #[cfg(feature = "manager-index")] {
        pub use index::{LDDFunction, LDDManagerRef};
    } else {
        pub type LDDFunction = ();
        pub type LDDManagerRef = ();
    }
}

/// Create a new manager for a list decision diagram
///
/// This function may return an error, e.g., if there is insufficient memory or
/// the creation of the worker thread pool fails.
#[allow(unused_variables)]
pub fn try_new_manager(
    inner_node_capacity: usize,
    apply_cache_capacity: usize,
    threads: u32,
) -> std::io::Result<LDDManagerRef> {
    cfg_if::cfg_if! {
        if #[cfg(feature = "manager-pointer")] {
            pointer::LDDManagerRef::new_manager(apply_cache_capacity, threads)
        } else if #[cfg(feature = "manager-index")] {
            index::LDDManagerRef::new_manager(inner_node_capacity, 2, apply_cache_capacity, threads)
        } else {
            unreachable!()
        }
    }
}

/// Create a new manager for a list decision diagram
///
/// The manager initially has no levels, so it can only represent the empty set
/// and the set containing the empty vector. Use
/// [`Manager::add_vars()`][oxidd_core::Manager::add_vars()] or
/// [`Manager::add_named_vars()`][oxidd_core::Manager::add_named_vars()] to make
/// room for longer vectors.
///
/// This function may panic, e.g., if there is insufficient memory or the
/// creation of the worker thread pool fails. If you wish to handle such errors,
/// consider using [`try_new_manager()`] instead.
pub fn new_manager(
    inner_node_capacity: usize,
    apply_cache_capacity: usize,
    threads: u32,
) -> LDDManagerRef {
    match try_new_manager(inner_node_capacity, apply_cache_capacity, threads) {
        Ok(mgr) => mgr,
        Err(err) => crate::report_manager_creation_err(err),
    }
}

/// Print statistics to stderr
pub fn print_stats() {
    #[cfg(not(feature = "statistics"))]
    eprintln!("[statistics feature disabled]");

    #[cfg(feature = "statistics")]
    oxidd_rules_ldd::print_stats();
}

/// We only expose a hard coded u32 valued LDDManager.
pub type Value = u32;

/// Result of [`LDDFunction::relation_meta`].
///
/// Bundles the meta-LDD encoding the read/write projection together with the
/// positions of the read and write values in the relation vectors.
pub struct RelationMeta {
    /// The meta-LDD encoding the read/write projection.
    pub meta: LDDFunction,
    /// The positions of the read values in the relation vectors.
    pub read_positions: Vec<::oxidd_core::LevelNo>,
    /// The positions of the write values in the relation vectors.
    pub write_positions: Vec<::oxidd_core::LevelNo>,
}

/// One event (transition group) used by [`LDDFunction::saturate`].
/// [`LDDFunction::saturate`].
pub struct SaturationEvent {
    /// The event's relation meta-LDD, descended `top` times, so that its root
    /// describes position `top` of the vectors.
    pub(crate) meta_at_top: LDDFunction,
    /// First (topmost) position of the vectors that this event reads or writes.
    pub(crate) top: ::oxidd_core::LevelNo,
}

#[cfg(any(feature = "manager-pointer", feature = "manager-index"))]
impl SaturationEvent {
    /// Returns the event with relation meta-LDD `meta` (see
    /// [`LDDFunction::relation_meta`]) whose first read or written position is
    /// `top`.
    ///
    /// # Panics
    ///
    /// If `meta` does not cover the positions up to `top`.
    pub fn new(meta: &LDDFunction, top: ::oxidd_core::LevelNo) -> Self {
        let mut meta_at_top = meta.clone();
        for _ in 0..top {
            let (_, down, _) = meta_at_top
                .node()
                .expect("a meta-LDD covers every position up to its last one");
            meta_at_top = down;
        }
        Self { meta_at_top, top }
    }

    /// Returns the first (topmost) position of the vectors that this event
    /// reads or writes.
    pub fn top(&self) -> ::oxidd_core::LevelNo {
        self.top
    }
}

/// Generates the inherent methods of the public `LDDFunction` wrapper by
/// delegating to the inner [`oxidd_rules_ldd::LDDFunction`].
///
/// This is a macro because the concrete inner function type (`FunctionInner`)
/// differs between the index- and pointer-based managers and is only nameable
/// inside their respective modules.
macro_rules! ldd_function_methods {
    () => {
        impl LDDFunction {
            /// Returns the empty set `∅`.
            pub fn empty_set(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'_>,
            ) -> Self {
                Self(FunctionInner::empty_set(manager))
            }

            /// Returns the set containing only the empty vector.
            pub fn empty_vector(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'_>,
            ) -> Self {
                Self(FunctionInner::empty_vector(manager))
            }

            /// Returns the LDD containing only `vector`, i.e., `{ vector }`.
            pub fn singleton(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'_>,
                vector: &[$crate::ldd::Value],
            ) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(FunctionInner::singleton(manager, vector)?))
            }

            /// Computes the union `self ∪ other`.
            pub fn union(&self, other: &Self) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(self.0.union(&other.0)?))
            }

            /// Computes the union `f ∪ g` using the already-borrowed `manager`.
            ///
            /// Unlike [`Self::union()`], this does not acquire the manager lock itself,
            /// so it can be called from within a
            /// [`with_manager_shared`][::oxidd_core::ManagerRef::with_manager_shared]
            /// block (e.g. to build many nodes under a single lock).
            ///
            /// `f` and `g` must reside at `level`: 0 for an LDD built from
            /// vectors, `d` for a sub-LDD reached by descending `d` times from
            /// such a root (e.g. via [`Self::node()`]). The same holds for the
            /// `level` argument of the other `*_edge` operations.
            pub fn union_edge<'id>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                a: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                b: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::union_edge(manager, level, a, b)?,
                )))
            }

            /// Computes the intersection `self ∩ other`.
            pub fn intsec(&self, other: &Self) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(self.0.intsec(&other.0)?))
            }

            /// Computes the intersection `a ∩ b` using the already-borrowed
            /// `manager`; the lock-free counterpart of [`Self::intsec()`].
            pub fn intsec_edge<'id>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                a: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                b: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::intsec_edge(manager, level, a, b)?,
                )))
            }

            /// Computes the set difference `self \ other`.
            pub fn diff(&self, other: &Self) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(self.0.diff(&other.0)?))
            }

            /// Computes the set difference `a \ b` using the already-borrowed
            /// `manager`; the lock-free counterpart of [`Self::diff()`].
            pub fn diff_edge<'id>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                a: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                b: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::diff_edge(manager, level, a, b)?,
                )))
            }

            /// Computes a meta-LDD encoding the projection onto the indices in
            /// `proj`, suitable as the argument of [`project`][Self::project].
            pub fn projection_meta(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'_>,
                proj: &[::oxidd_core::LevelNo],
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::projection_meta(manager, proj)?,
                )))
            }

            /// Projects the vectors in `self` onto the indices encoded by `proj`
            /// (produced by [`projection_meta`][Self::projection_meta]).
            pub fn project(&self, proj: &Self) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(self.0.project(&proj.0)?))
            }

            /// Projects the vectors in `set` onto the indices encoded by `proj`
            /// using the already-borrowed `manager`; the lock-free counterpart
            /// of [`project`][Self::project].
            pub fn project_edge<'id>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                set: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                proj: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::project_edge(manager, set, proj)?,
                )))
            }

            /// Computes a meta-LDD for
            /// [`relational_successors`][Self::relational_successors]
            /// from the `read` and `write` projection indices, together with the
            /// resulting read and write positions.
            pub fn relation_meta(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'_>,
                read: &[::oxidd_core::LevelNo],
                write: &[::oxidd_core::LevelNo],
            ) -> ::oxidd_core::util::AllocResult<$crate::ldd::RelationMeta> {
                use ::oxidd_core::function::Function;
                let ::oxidd_rules_ldd::RelationMeta {
                    meta,
                    read_positions,
                    write_positions,
                } = FunctionInner::relation_meta(manager, read, write)?;
                Ok($crate::ldd::RelationMeta {
                    meta: Self(FunctionInner::from_edge(manager, meta)),
                    read_positions,
                    write_positions,
                })
            }

            /// Computes the set of vectors reachable in one step from `self` via
            /// the sparse relation `rel`, guided by `meta` (produced by
            /// [`relation_meta`][Self::relation_meta]).
            ///
            /// This is also known as the relational product.
            pub fn relational_successors(
                &self,
                rel: &Self,
                meta: &Self,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(self.0.relational_successors(&rel.0, &meta.0)?))
            }

            /// Computes the relational successors using the already-borrowed
            /// `manager`; the lock-free counterpart of
            /// [`relational_successors`][Self::relational_successors].
            pub fn relational_successors_edge<'id>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                set: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                rel: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                meta: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::relational_successors_edge(manager, level, set, rel, meta)?,
                )))
            }

            /// Computes the set of source vectors in `universe` from which a
            /// vector in `self` is reachable in one step via the sparse relation
            /// `rel`, guided by `meta` (produced by
            /// [`relation_meta`][Self::relation_meta]).
            ///
            /// This is the inverse of
            /// [`relational_successors`][Self::relational_successors].
            pub fn relational_predecessors(
                &self,
                rel: &Self,
                meta: &Self,
                universe: &Self,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                Ok(Self(self.0.relational_predecessors(
                    &rel.0,
                    &meta.0,
                    &universe.0,
                )?))
            }

            /// Computes the relational predecessors using the already-borrowed
            /// `manager`; the lock-free counterpart of
            /// [`relational_predecessors`][Self::relational_predecessors].
            pub fn relational_predecessors_edge<'id>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                set: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                rel: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                meta: ::oxidd_core::util::Ref<'_, ::oxidd_core::function::EdgeOfFunc<'id, Self>>,
                universe: ::oxidd_core::util::Ref<
                    '_,
                    ::oxidd_core::function::EdgeOfFunc<'id, Self>,
                >,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::relational_predecessors_edge(
                        manager, level, set, rel, meta, universe,
                    )?,
                )))
            }

            /// Returns the number of vectors (lists) contained in `self`.
            ///
            /// The count is computed in the number type `N`, for example `u128`
            /// or [`num::F64`][crate::util::num::F64]. The counts per node are
            /// kept in `cache`, which can be reused for other sets.
            pub fn len<N: ::oxidd_core::util::SatCountNumber, S: ::std::hash::BuildHasher>(
                &self,
                cache: &mut ::oxidd_core::util::SatCountCache<N, S>,
            ) -> N {
                self.0.len(cache)
            }

            /// Returns `N*(self)`, the smallest superset of `self` closed under
            /// every event in `events`, computed by saturation.
            ///
            /// > T. van Dijk, J. Meijer, J. van de Pol, *Multi-core on-the-fly
            /// > saturation*, TACAS 2019.
            ///
            /// Every vector in `self` must have the same length, and the events
            /// must fit within it. Before event `e` fires on a node `node` at
            /// its `top` level, saturation fires the relation returned by
            /// `relation(manager, e, node)`, which may learn the relation on the
            /// fly for the vectors of `node`. `manager` is the manager that
            /// saturation runs on, so that `relation` can use the `_edge`
            /// variants of the operations instead of locking the manager again.
            /// An error of `relation` stops saturation and is returned, and
            /// running out of memory is converted into `E`.
            ///
            /// With the `multi-threading` feature,
            /// `relation` is called from the workers of the manager, also
            /// concurrently, hence [`MaybeSync`][$crate::util::MaybeSync];
            /// without it, on the calling thread. It is called while the
            /// manager is in use, so it must not lock the manager exclusively.
            ///
            /// Intermediate results are memoized in the apply cache, and the
            /// key does not contain the relations. `epoch` stands in for them,
            /// and must be changed whenever a relation changes, also when it
            /// was learned during the previous call.
            pub fn saturate<F, E>(
                &self,
                events: &[$crate::ldd::SaturationEvent],
                epoch: u32,
                relation: F,
            ) -> ::std::result::Result<Self, E>
            where
                F: for<'id> Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        usize,
                        &Self,
                    ) -> ::std::result::Result<Self, E>
                    + $crate::util::MaybeSync,
                E: ::std::convert::From<::oxidd_core::error::OutOfMemory> + $crate::util::MaybeSend,
            {
                use ::oxidd_core::function::Function;
                self.with_manager_shared(|manager, _| {
                    Self::saturate_edge(manager, 0, self, events, epoch, relation, None)
                })
            }

            /// Like [`saturate`][Self::saturate], and calls `progress(manager,
            /// level, node)` with the node that saturation works on at every
            /// `level <= max_level`, after its children were saturated and
            /// after every round of firing that grew it. At level 0, every such
            /// node is a subset of the result, and they only grow. It can be
            /// called from any worker.
            pub fn saturate_with_progress<F, E, P>(
                &self,
                events: &[$crate::ldd::SaturationEvent],
                epoch: u32,
                relation: F,
                max_level: ::oxidd_core::LevelNo,
                progress: P,
            ) -> ::std::result::Result<Self, E>
            where
                F: for<'id> Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        usize,
                        &Self,
                    ) -> ::std::result::Result<Self, E>
                    + $crate::util::MaybeSync,
                P: for<'id> Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        ::oxidd_core::LevelNo,
                        &Self,
                    ) + Sync,
                E: ::std::convert::From<::oxidd_core::error::OutOfMemory> + $crate::util::MaybeSend,
            {
                use ::oxidd_core::function::Function;
                self.with_manager_shared(|manager, _| {
                    let progress = |level: ::oxidd_core::LevelNo, node: &Self| progress(manager, level, node);
                    Self::saturate_edge(manager, 0, self, events, epoch, relation, Some((max_level, &progress)))
                })
            }

            /// Computes the saturation of `set`, which resides at `level`,
            /// using the already-borrowed `manager`; the lock-free counterpart
            /// of [`saturate`][Self::saturate]. Every event must have
            /// `top >= level`.
            pub fn saturate_edge<'id, F, E>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                set: &Self,
                events: &[$crate::ldd::SaturationEvent],
                epoch: u32,
                relation: F,
                progress: ::std::option::Option<(
                    ::oxidd_core::LevelNo,
                    &(dyn Fn(::oxidd_core::LevelNo, &Self) + Sync + '_),
                )>,
            ) -> ::std::result::Result<Self, E>
            where
                F: Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        usize,
                        &Self,
                    ) -> ::std::result::Result<Self, E>
                    + $crate::util::MaybeSync,
                E: ::std::convert::From<::oxidd_core::error::OutOfMemory> + $crate::util::MaybeSend,
            {
                use ::oxidd_core::{Manager, function::Function};
                let events: Vec<_> = events
                    .iter()
                    .map(|event| ::oxidd_rules_ldd::SaturationEvent {
                        meta_at_top: event.meta_at_top.as_edge(manager),
                        top: event.top,
                    })
                    .collect();
                let relation = |e: usize,
                                node: ::oxidd_core::util::Ref<'_, _>|
                 -> ::std::result::Result<_, E> {
                    let node = Self::from_edge_ref(manager, node);
                    let relation = relation(manager, e, &node)?;
                    Ok(manager.clone_edge(relation.as_edge(manager)))
                };
                let report = progress.map(|(max_level, report)| {
                    (max_level, move |level: ::oxidd_core::LevelNo, node: ::oxidd_core::util::Ref<'_, _>| {
                        report(level, &Self::from_edge_ref(manager, node))
                    })
                });
                let report = report
                    .as_ref()
                    .map(|(max_level, report)| (*max_level, report as &(dyn for<'r> Fn(::oxidd_core::LevelNo, ::oxidd_core::util::Ref<'r, _>) + Sync)));
                let set = set.as_edge(manager);
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::saturate_edge(manager, level, set, &events, epoch, &relation, report)?,
                )))
            }

            /// Returns `μX. self ∪ (constraint ∩ pre(X))`, the vectors of
            /// `self` and those of `constraint` that reach `self` through
            /// vectors of `constraint` only, where `pre` takes one step back
            /// along any event in `events`. In CTL this is `E[constraint U self]`.
            ///
            /// Computed by constrained saturation:
            ///
            /// > Y. Zhao, G. Ciardo, *Symbolic CTL model checking of
            /// > asynchronous systems using constrained saturation*, ATVA 2009.
            ///
            /// Every vector in `self` and `constraint` must have the same
            /// length, and the events must fit within it. `self` need not be a
            /// subset of `constraint`. Before event `e` fires backward on a
            /// node `node` within `constraint` at its `top` level, saturation
            /// fires the relation returned by
            /// `relation(manager, e, node, constraint)`, which may learn the
            /// relation on the fly. `manager` is the manager that saturation
            /// runs on, so that `relation` can use the `_edge` variants of the
            /// operations instead of locking the manager again. An error of
            /// `relation` stops saturation and is returned, and running out of
            /// memory is converted into `E`.
            ///
            /// With the `multi-threading` feature, `relation` is called from
            /// the workers of the manager, also concurrently, hence
            /// [`MaybeSync`][$crate::util::MaybeSync]; without it, on the
            /// calling thread. It is called while the manager is in use, so it
            /// must not lock the manager exclusively.
            ///
            /// Intermediate results are memoized in the apply cache under
            /// `(node, constraint, epoch)`, where `epoch` stands in for the
            /// relations. Every call with the same `epoch` on a manager shares
            /// its cached results, so `epoch` must be changed whenever a
            /// relation changes, also when it was learned during the previous
            /// call.
            pub fn saturate_predecessors<F, E>(
                &self,
                constraint: &Self,
                events: &[$crate::ldd::SaturationEvent],
                epoch: u32,
                relation: F,
            ) -> ::std::result::Result<Self, E>
            where
                F: for<'id> Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        usize,
                        &Self,
                        &Self,
                    ) -> ::std::result::Result<Self, E>
                    + $crate::util::MaybeSync,
                E: ::std::convert::From<::oxidd_core::error::OutOfMemory> + $crate::util::MaybeSend,
            {
                use ::oxidd_core::function::Function;
                self.with_manager_shared(|manager, _| {
                    Self::saturate_predecessors_edge(
                        manager, 0, self, constraint, events, epoch, relation, None,
                    )
                })
            }

            /// Like [`saturate_predecessors`][Self::saturate_predecessors], and
            /// calls `progress(manager, level, node)` with the node that
            /// saturation works on at every `level <= max_level`, after its
            /// children were saturated and after every round of firing that
            /// grew it. At level 0, every such node is a subset of the result,
            /// and they only grow. It can be called from any worker.
            pub fn saturate_predecessors_with_progress<F, E, P>(
                &self,
                constraint: &Self,
                events: &[$crate::ldd::SaturationEvent],
                epoch: u32,
                relation: F,
                max_level: ::oxidd_core::LevelNo,
                progress: P,
            ) -> ::std::result::Result<Self, E>
            where
                F: for<'id> Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        usize,
                        &Self,
                        &Self,
                    ) -> ::std::result::Result<Self, E>
                    + $crate::util::MaybeSync,
                P: for<'id> Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        ::oxidd_core::LevelNo,
                        &Self,
                    ) + Sync,
                E: ::std::convert::From<::oxidd_core::error::OutOfMemory> + $crate::util::MaybeSend,
            {
                use ::oxidd_core::function::Function;
                self.with_manager_shared(|manager, _| {
                    let progress =
                        |level: ::oxidd_core::LevelNo, node: &Self| progress(manager, level, node);
                    Self::saturate_predecessors_edge(
                        manager,
                        0,
                        self,
                        constraint,
                        events,
                        epoch,
                        relation,
                        Some((max_level, &progress)),
                    )
                })
            }

            /// Computes the constrained predecessor saturation of `set` within
            /// `constraint`, both residing at `level`, using the
            /// already-borrowed `manager`; the lock-free counterpart of
            /// [`saturate_predecessors`][Self::saturate_predecessors]. Every
            /// event must have `top >= level`.
            #[allow(clippy::too_many_arguments)]
            pub fn saturate_predecessors_edge<'id, F, E>(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                level: ::oxidd_core::LevelNo,
                set: &Self,
                constraint: &Self,
                events: &[$crate::ldd::SaturationEvent],
                epoch: u32,
                relation: F,
                progress: ::std::option::Option<(
                    ::oxidd_core::LevelNo,
                    &(dyn Fn(::oxidd_core::LevelNo, &Self) + Sync + '_),
                )>,
            ) -> ::std::result::Result<Self, E>
            where
                F: Fn(
                        &<Self as ::oxidd_core::function::Function>::Manager<'id>,
                        usize,
                        &Self,
                        &Self,
                    ) -> ::std::result::Result<Self, E>
                    + $crate::util::MaybeSync,
                E: ::std::convert::From<::oxidd_core::error::OutOfMemory> + $crate::util::MaybeSend,
            {
                use ::oxidd_core::{Manager, function::Function};
                let events: Vec<_> = events
                    .iter()
                    .map(|event| ::oxidd_rules_ldd::SaturationEvent {
                        meta_at_top: event.meta_at_top.as_edge(manager),
                        top: event.top,
                    })
                    .collect();
                let relation = |e: usize,
                                node: ::oxidd_core::util::Ref<'_, _>,
                                constraint: ::oxidd_core::util::Ref<'_, _>|
                 -> ::std::result::Result<_, E> {
                    let node = Self::from_edge_ref(manager, node);
                    let constraint = Self::from_edge_ref(manager, constraint);
                    let relation = relation(manager, e, &node, &constraint)?;
                    Ok(manager.clone_edge(relation.as_edge(manager)))
                };
                let report = progress.map(|(max_level, report)| {
                    (
                        max_level,
                        move |level: ::oxidd_core::LevelNo, node: ::oxidd_core::util::Ref<'_, _>| {
                            report(level, &Self::from_edge_ref(manager, node))
                        },
                    )
                });
                let report = report.as_ref().map(|(max_level, report)| {
                    (
                        *max_level,
                        report
                            as &(dyn for<'r> Fn(
                                ::oxidd_core::LevelNo,
                                ::oxidd_core::util::Ref<'r, _>,
                            ) + Sync),
                    )
                });
                Ok(Self(FunctionInner::from_edge(
                    manager,
                    FunctionInner::saturate_predecessors_edge(
                        manager,
                        level,
                        set.as_edge(manager),
                        constraint.as_edge(manager),
                        &events,
                        epoch,
                        &relation,
                        report,
                    )?,
                )))
            }

            /// Returns `self ∪ {cube}`, where the vectors of `self` have the
            /// length of `cube`.
            ///
            /// Only the path of `cube` is visited, sequentially, so this never
            /// waits for the worker pool: it can be used while a worker holds
            /// per-worker state.
            pub fn union_cube(
                &self,
                cube: &[$crate::ldd::Value],
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::function::Function;
                self.with_manager_shared(|manager, edge| {
                    Ok(Self(FunctionInner::from_edge(
                        manager,
                        FunctionInner::union_cube_edge(manager, 0, edge, cube)?,
                    )))
                })
            }

            /// Returns `true` if `self` is the empty set `∅`, i.e., contains no
            /// vectors.
            pub fn is_empty(&self) -> bool {
                self.0.is_empty()
            }

            /// Returns `true` if `self` is the set containing only the empty
            /// vector, i.e., the `true` terminal.
            pub fn is_empty_vector(&self) -> bool {
                use ::oxidd_core::{Manager, function::Function};
                self.with_manager_shared(|manager, edge| {
                    manager
                        .get_node(edge)
                        .is_terminal(&::oxidd_rules_ldd::LDDTerminal::True)
                })
            }

            /// Returns the `(value, down, right)` triple of the root node, or
            /// `None` if `self` is a terminal (the empty set or empty vector).
            pub fn node(&self) -> Option<($crate::ldd::Value, Self, Self)> {
                use ::oxidd_core::{InnerNode, Manager, Node, function::Function};
                self.with_manager_shared(|manager, edge| match manager.get_node(edge) {
                    Node::Terminal(_) => None,
                    Node::Inner(node) => {
                        let value = *node.value();
                        let mut children = node.children();
                        let down = children.next().unwrap();
                        let right = children.next().unwrap();
                        Some((
                            value,
                            Self::from_edge(manager, manager.clone_edge(down)),
                            Self::from_edge(manager, manager.clone_edge(right)),
                        ))
                    }
                })
            }

            /// Creates the LDD node `(value, down, right)` at `level`, i.e., for
            /// position `level` of the vectors.
            ///
            /// `down` must reside at `level + 1` and `right` at `level`. Nodes
            /// do not store their level, so this is not checked.
            ///
            /// Panics if `level` is out of bounds (see, e.g.,
            /// [`Manager::add_vars()`][oxidd_core::Manager::add_vars()]).
            pub fn make_node(
                manager: &<Self as ::oxidd_core::function::Function>::Manager<'_>,
                level: ::oxidd_core::LevelNo,
                value: $crate::ldd::Value,
                down: &Self,
                right: &Self,
            ) -> ::oxidd_core::util::AllocResult<Self> {
                use ::oxidd_core::{Manager, function::Function};
                assert!(
                    level < manager.num_levels(),
                    "level {level} exceeds the {} reserved levels",
                    manager.num_levels()
                );
                let down = down.as_edge(manager);
                let right = right.as_edge(manager);
                let children = [manager.clone_edge(down), manager.clone_edge(right)];
                let edge = manager.get_or_insert(level, children, value)?;
                Ok(Self::from_edge(manager, edge))
            }

            /// Returns a stable identifier for the root node of `self`, suitable
            /// for distinguishing nodes (e.g. when emitting DOT output).
            pub fn id(&self) -> ::oxidd_core::NodeID {
                use ::oxidd_core::function::Function;
                self.with_manager_shared(|_, edge| edge.node_id())
            }
        }
    };
}

#[cfg(all(feature = "manager-index", not(feature = "manager-pointer")))]
mod index {
    use oxidd_manager_index::node::NoLevel;
    use oxidd_rules_ldd::{LDDOp, LDDRules, LDDTerminal};

    use crate::util::type_cons::{DD, IndexDD};

    pub struct LDDInfo;
    impl oxidd_manager_index::DiagramInfo for LDDInfo {
        type EdgeTag = ();
        type InnerNode<'id> = oxidd_manager_index::node::fixed_arity::Node<'id, Self, NoLevel, 2>;
        type InnerNodeValue = super::Value;
        const TERMINALS: u32 = 2;
        type TerminalNode = LDDTerminal;
        type TerminalManager<'id> =
            oxidd_manager_index::terminal_manager::StaticTerminalManager<'id, Self>;
        type Rules = LDDRules;
        type ManagerData<'id> = LDDManagerData<'id>;
        type Hasher = rustc_hash::FxHasher;
    }
    type LDD = IndexDD<LDDInfo>;

    crate::util::manager_data!(LDDManagerData for LDD, operator: LDDOp, cache_entry_capacity: 6);

    crate::util::manager_ref_index_based!(pub struct LDDManagerRef(<LDD as DD>::ManagerRef) with LDDManagerData);

    #[cfg(not(feature = "multi-threading"))]
    type FunctionInner = oxidd_rules_ldd::LDDFunction<<LDD as DD>::Function>;
    #[cfg(feature = "multi-threading")]
    type FunctionInner = oxidd_rules_ldd::LDDFunctionMT<<LDD as DD>::Function>;

    /// Function represented as LDD
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, oxidd_derive::Function)]
    #[use_manager_ref(LDDManagerRef, LDDManagerRef(inner))]
    pub struct LDDFunction(FunctionInner);
    crate::util::derive_raw_function_index_based!(for: LDDFunction, inner: FunctionInner);

    // Default implementation suffices
    impl oxidd_dump::dot::DotStyle<()> for LDDFunction {}

    ldd_function_methods!();
}

#[cfg(feature = "manager-pointer")]
mod pointer {
    use oxidd_manager_pointer::node::{NoLevel, fixed_arity::Node};
    use oxidd_manager_pointer::terminal_manager::StaticTerminalManager;
    use oxidd_rules_ldd::{LDDOp, LDDRules, LDDTerminal};

    use crate::util::type_cons::{DD, PointerDD};

    pub struct LDDInfo;
    impl oxidd_manager_pointer::DiagramInfo for LDDInfo {
        type PageSizeInfo = crate::PageSizeInfo;
        type EdgeTag = ();
        const TAG_BITS: u32 = 0;
        type InnerNode<'id> = Node<'id, Self, NoLevel, 2>;
        type InnerNodeValue = super::Value;
        type TerminalNode = LDDTerminal;
        type TerminalManager<'id> = StaticTerminalManager<'id, Self>;
        type Rules = LDDRules;
        type ManagerData<'id> = LDDManagerData<'id>;
        type Hasher = rustc_hash::FxHasher;
    }
    type LDD = PointerDD<LDDInfo>;

    crate::util::manager_data!(LDDManagerData for LDD, operator: LDDOp, cache_entry_capacity: 6);

    crate::util::manager_ref_pointer_based!(pub struct LDDManagerRef(<LDD as DD>::ManagerRef) with LDDManagerData);

    #[cfg(not(feature = "multi-threading"))]
    type FunctionInner = oxidd_rules_ldd::LDDFunction<<LDD as DD>::Function>;
    #[cfg(feature = "multi-threading")]
    type FunctionInner = oxidd_rules_ldd::LDDFunctionMT<<LDD as DD>::Function>;

    /// Function represented as LDD
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, oxidd_derive::Function)]
    #[use_manager_ref(LDDManagerRef, LDDManagerRef(inner))]
    pub struct LDDFunction(FunctionInner);
    crate::util::derive_raw_function_pointer_based!(for: LDDFunction, inner: FunctionInner);

    // Default implementation suffices
    impl oxidd_dump::dot::DotStyle<()> for LDDFunction {}

    ldd_function_methods!();
}
