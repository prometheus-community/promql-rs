//! The engine refuses a subquery before it asks the store for the series
//! inside it.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::physical_plan::ExecutionPlan;
use promql_engine::{Engine, EngineError, RangeQuery, SelectHints, SeriesSource};
use promql_parser::ast::LabelMatcher;

#[derive(Debug)]
struct Untouched;

#[async_trait]
impl SeriesSource for Untouched {
    async fn select(
        &self,
        _state: &dyn Session,
        matchers: &[LabelMatcher],
        _hints: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        panic!("the store was asked for {matchers:?}");
    }
}

#[tokio::test]
async fn a_subquery_is_refused_before_the_store_is_asked() {
    let engine = Engine::new();
    let range = RangeQuery::new(600_000, 1_200_000, 60_000);
    for query in [
        "max_over_time(a[5m:1m])",
        "max_over_time(rate(a[5m])[1h:])",
        "max_over_time(max_over_time(a[5m:1m])[1h:5m])",
        "sum by (pod) (max_over_time(a[5m:1m] @ end() offset 1m))",
        // No grid can be made for this one, which is not looked at either.
        "max_over_time(a[30d:1ms])",
    ] {
        for err in [
            engine
                .range_query_async(&Untouched, query, &range)
                .await
                .err(),
            engine
                .instant_query_async(&Untouched, query, 600_000)
                .await
                .err(),
        ] {
            assert!(
                matches!(&err, Some(EngineError::Unsupported(what)) if what == "a subquery"),
                "{query}: {err:?}"
            );
        }
    }
}
