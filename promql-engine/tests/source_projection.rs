//! Projection negotiation with accepting and declining sources.
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::error::Result;
use datafusion::physical_expr::projection::ProjectionExprs;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::ExecutionPlan;
use promql_engine::series;
use promql_engine::source::SeriesSetExec;
use promql_engine::{Engine, MemorySeriesSource, RangeQuery, SelectHints, SeriesSource};
use promql_parser::ast::LabelMatcher;

#[derive(Debug)]
struct ProjectingSource<'a>(&'a MemorySeriesSource);

#[async_trait]
impl SeriesSource for ProjectingSource<'_> {
    async fn select(
        &self,
        state: &dyn Session,
        matchers: &[LabelMatcher],
        hints: SelectHints,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input = self.0.select(state, matchers, hints).await?;
        let schema = input.schema();
        let indices = (0..schema.fields().len()).collect::<Vec<_>>();
        let identity = ProjectionExprs::from_indices(&indices, &schema);
        // Native composition accepts computed projections that memory alone declines.
        Ok(Arc::new(ProjectionExec::try_new(
            identity.iter().cloned(),
            input,
        )?))
    }
}

fn source_labels(plan: &Arc<dyn ExecutionPlan>) -> Vec<Vec<String>> {
    if let Some(boundary) = plan.downcast_ref::<SeriesSetExec>() {
        vec![series::label_names(&boundary.source_plan().schema())]
    } else {
        plan.children()
            .into_iter()
            .flat_map(source_labels)
            .collect()
    }
}

#[tokio::test]
async fn source_projection_preserves_identity_matchers_and_answers() {
    // Dropping instance must not merge counters before evaluating each reset.
    let rows = [
        r#"x{env="prod",instance="i1",job="api"} 100 160 220 60 120 180"#,
        r#"x{env="prod",instance="i2",job="api"} 200+120x5"#,
        r#"x{env="dev",instance="i3",job="api"} 0+180x5"#,
        r#"y{env="copied",instance="lookup",job="api"} 2+0x5"#,
    ]
    .map(|line| promql_parser::parse_series_desc(line).unwrap());
    let memory = MemorySeriesSource::from_descriptions(&rows, 60.).chunked(0);
    let accepting = ProjectingSource(&memory);
    let engine = Engine::new();
    let range = RangeQuery::new(300_000, 300_000, 60_000);
    let full = &["__name__", "env", "instance", "job"][..];
    for (accept, source) in [(false, &memory as &dyn SeriesSource), (true, &accepting)] {
        for (query, narrowed, labels, value) in [
            (r#"count(x{env="prod"})"#, &[][..], &[][..], 2.),
            (
                r#"sum by(job)(rate(x{env="prod"}[5m]))"#,
                &["job"][..],
                &[("job", "api")][..],
                3.,
            ),
        ] {
            let prepared = engine.prepare_async(source, query, &range).await.unwrap();
            let expected = if accept { narrowed } else { full };
            assert_eq!(
                source_labels(prepared.physical_plan()),
                [expected.to_vec()],
                "{query}"
            );
            let batches = engine.execute_async(&prepared).await.unwrap();
            let rows = series::decode(&batches).unwrap();
            assert_eq!(rows.len(), 1, "{query}, accept={accept}");
            assert_eq!(rows[0].labels().collect::<Vec<_>>(), labels);
            assert_eq!(rows[0].timestamps(), [300_000]);
            assert_eq!(rows[0].values(), [value]);
        }
    }
    // Binary answer/error suites use declining sources; check both accepting leaves.
    for (query, count) in [
        ("x", 1),
        (r#"x{env="prod"} * on(job) group_left(env) y"#, 2),
    ] {
        let prepared = engine
            .prepare_async(&accepting, query, &range)
            .await
            .unwrap();
        assert_eq!(
            source_labels(prepared.physical_plan()),
            vec![full.to_vec(); count]
        );
    }
}

/// Checks which labels each query asks the source for. The answers must match a
/// source that returns every label.
#[tokio::test]
async fn a_by_narrows_the_labels_asked_of_the_source() {
    let rows = [
        r#"x{env="prod",instance="i1",job="api"} 100 160 220 60 120 180"#,
        r#"x{env="prod",instance="i2",job="api"} 200+120x5"#,
        r#"x{env="dev",instance="i3",job="web"} 0+180x5"#,
    ]
    .map(|line| promql_parser::parse_series_desc(line).unwrap());
    let memory = MemorySeriesSource::from_descriptions(&rows, 60.).chunked(0);
    let accepting = ProjectingSource(&memory);
    let engine = Engine::new();
    let range = RangeQuery::new(300_000, 300_000, 60_000);
    let full = &["__name__", "env", "instance", "job"][..];
    let unnamed = &["env", "instance", "job"][..];
    for (query, asked) in [
        ("sum by(job)(x)", &["job"][..]),
        ("sum by(job)(timestamp(x))", &["job"]),
        ("sum by(job)(rate(x[5m]))", &["job"]),
        ("sum by(job)(last_over_time(x[5m]))", &["job"]),
        ("sum by(job)(abs(-rate(x[5m])))", &["job"]),
        ("sum by(__name__)(x)", &["__name__"]),
        ("sum by(job, missing)(x)", &["job"]),
        ("sum by(job)(max by(env, job)(x))", &["env", "job"]),
        ("sum by(job)(rate(x[5m]) * 2)", &["job"]),
        ("sum by(job)(2 * abs(x))", &["job"]),
        ("count by(job)(x > 100)", &["job"]),
        ("sum by(job)(sort(x))", &["job"]),
        ("sum by(job)(sort_desc(x) * 2)", &["job"]),
        // These ask for more labels than they need.
        ("sum without(instance)(rate(x[5m]))", unnamed),
        (
            r#"sum by(to)(label_replace(x, "to", "$1", "job", "(.*)"))"#,
            full,
        ),
        // Nothing reads a label here.
        ("sum(x * 2)", &[]),
        ("count(sort(x))", &[]),
        (r#"sum(label_replace(x, "to", "$1", "job", "(.*)"))"#, &[]),
        ("absent(sum(x) > 1e9)", &[]),
    ] {
        let mut answers = Vec::new();
        for source in [&accepting as &dyn SeriesSource, &memory] {
            let prepared = engine.prepare_async(source, query, &range).await.unwrap();
            if answers.is_empty() {
                assert_eq!(
                    source_labels(prepared.physical_plan()),
                    [asked.to_vec()],
                    "{query}"
                );
            }
            let batches = engine.execute_async(&prepared).await.unwrap();
            let mut rows: Vec<String> = series::decode(&batches)
                .unwrap()
                .iter()
                .map(|row| format!("{:?} {:?}", row.labels().collect::<Vec<_>>(), row.values()))
                .collect();
            rows.sort();
            assert!(!rows.is_empty(), "{query}");
            answers.push(rows);
        }
        assert_eq!(answers[0], answers[1], "{query}");
    }
}
