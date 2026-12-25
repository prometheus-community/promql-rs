//! PromQL evaluation as DataFusion plans.
//!
//! The engine sits between two things it does not own: a parser
//! ([`promql_parser`]) and a store. The store is anyone's — parquet,
//! vortex, a remote service — so the one thing this crate specifies about
//! it is a Rust trait, [`SeriesSource`], and the ID-contiguous Arrow shape
//! [`series`]. Everything PromQL — lookback, staleness, the
//! step grid, `offset`, `@`, functions and aggregations — happens on the
//! engine's side of that trait as ordinary DataFusion plans and functions.
//!
//! A series' samples are floats, native histograms ([`histogram`]), or both
//! over time, in two sibling list columns. A query over floats alone has no
//! histograms column and plans as if there were no such thing.
//!
//! `docs/series-source.md` is the design note for the trait and the shape.
//! Above them, `plan` turns a parsed expression into a `LogicalPlan`
//! over the store's plan, with typed selector/range evaluation that lowers
//! to one series-contiguous executor. [`aggregate`]
//! combines evaluated series above that boundary, and `engine` runs it.
//!
//! ```text
//! PromQL text ─► parser ─► Expr ─► plan::plan ─► LogicalPlan ─► DataFusion
//!                                      │                          ▲
//!                                      └── SeriesSource::select ──┘
//!                                          (the store's ExecutionPlan)
//! ```
//!
//! # Arrow through DataFusion only
//!
//! This crate reaches Arrow exclusively through `datafusion::arrow`. A
//! direct `arrow` dependency would pin a second Arrow version for any
//! consumer that patches DataFusion to a fork, and every `RecordBatch` a
//! store hands over would then be a type mismatch.

pub mod absent;
pub mod aggregate; // benches/kernels.rs
pub mod binary; // benches/kernels.rs
mod buffer;
pub(crate) mod drop_name;
pub mod elementwise; // benches/kernels.rs
pub(crate) mod engine;
pub(crate) mod error;
pub(crate) mod explain;
mod extended;
pub(crate) mod function;
pub mod histogram;
pub(crate) mod histogram_agg;
pub(crate) mod histogram_classic;
pub mod histogram_fn;
pub(crate) mod labels;
mod labelset;
mod matcher;
pub mod math; // benches/kernels.rs
pub(crate) mod matrix;
pub(crate) mod memory;
mod mixed;
pub(crate) mod params;
pub(crate) mod plan;
pub mod range; // benches/kernels.rs
pub(crate) mod relabel;
pub(crate) mod scalar;
pub mod selector; // benches/kernels.rs
pub mod series;
mod series_eval;
pub(crate) mod sort;
pub mod source;
pub(crate) mod to_scalar;
pub mod value_type;

pub use engine::{
    Engine, EngineOptions, ExecutionOptions, InstantResult, PreparedQuery, RangeQuery,
};
pub use error::{EngineError, SeriesError};
pub use explain::{render as explain_plan, render_physical as explain_physical_plan};
pub use matcher::{CompiledMatcher, METRIC_NAME};
pub use memory::{MemorySeriesSource, SeriesIdEncoding};
pub use params::{Params, Reach};
pub use series::Series;
pub use source::{Grouping, SelectHints, SelectorTable, SeriesSource, Shard};
pub use value_type::{value_type, ValueType};
