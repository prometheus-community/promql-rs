//! Every entry of `benches/queries.toml` plans onto the path its `kernel`
//! names and answers on the bench's own source, so `EngineQuery` cannot keep
//! a name while timing something else, or panic partway through a long run.
use promql_engine::{explain_plan, Engine, EngineOptions, RangeQuery};
use serde::Deserialize;

#[allow(dead_code)] // The bench reads accessors this test does not.
#[path = "../benches/support/scale.rs"]
mod scale;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    query: Vec<Query>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    name: String,
    expr: String,
    kernel: Kernel,
    #[allow(dead_code)]
    covers: Option<String>,
}

/// One text, or several that must all appear.
#[derive(Deserialize)]
#[serde(untagged)]
enum Kernel {
    One(String),
    All(Vec<String>),
}

impl Kernel {
    fn missing<'a>(&'a self, plan: &str) -> Vec<&'a str> {
        let texts = match self {
            Kernel::One(t) => std::slice::from_ref(t),
            Kernel::All(ts) => ts.as_slice(),
        };
        texts
            .iter()
            .map(String::as_str)
            .filter(|t| !plan.contains(t))
            .collect()
    }
}

#[tokio::test]
async fn every_bench_query_reaches_its_kernel_and_answers() {
    let catalog: Catalog = toml::from_str(include_str!("../benches/queries.toml")).unwrap();
    let mut names = std::collections::HashSet::new();
    for q in &catalog.query {
        assert!(names.insert(q.name.as_str()), "{} is listed twice", q.name);
    }

    let engine = Engine::with_options(
        EngineOptions::new()
            .with_parser_options(promql_parser::ParserOptions::all())
            .with_delayed_name_removal(true),
    );
    let library = scale::Library::new(4, 3_600_000);
    let source = scale::Scale::new(&library, 40, 2);
    let range = RangeQuery::new(300_000, 2 * 3_600_000, 300_000);
    // Every mismatch at once: a planner change usually moves several entries.
    let mut wrong = Vec::new();
    for q in &catalog.query {
        let plan = engine
            .plan_async(&source, &q.expr, &range)
            .await
            .unwrap_or_else(|e| panic!("{}: {e}", q.name));
        let text = explain_plan(&plan);
        let missing = q.kernel.missing(&text);
        if !missing.is_empty() {
            wrong.push(format!("{}: no {missing:?} in\n{text}", q.name));
        }
        let out = engine
            .range_query_async(&source, &q.expr, &range)
            .await
            .unwrap_or_else(|e| panic!("{}: {e}", q.name));
        assert!(
            out.iter().any(|b| b.num_rows() > 0),
            "{}: no result",
            q.name
        );
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
