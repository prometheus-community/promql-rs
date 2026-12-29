//! A float-seconds `@`, offset or range that does not fit `i64`
//! milliseconds is an error instead of a clamped or zeroed value.

use promql_engine::{Engine, EngineError, MemorySeriesSource, RangeQuery};

fn run(query: &str) -> Result<(), EngineError> {
    let desc = promql_parser::parse_series_desc("x _ 5").expect("series line parses");
    let source = MemorySeriesSource::from_descriptions(&[desc], 1.0);
    let engine = Engine::blocking().unwrap();
    engine
        .range_query(&source, query, &RangeQuery::new(1001, 1001, 1000))
        .map(|_| ())
}

#[test]
fn an_at_the_parser_rejects_is_an_error() {
    // `1e400` overflows f64, so the number literal itself is the error.
    for q in ["x @ 1e400", "x @ NaN", "x @ Inf", "x @ -Inf", "x @ 1e300"] {
        let err = run(q).unwrap_err();
        assert!(matches!(err, EngineError::Parse(_)), "{q}: {err}");
    }
}

#[test]
fn an_offset_or_range_that_overflows_is_a_query_error() {
    for q in [
        "x offset Inf",
        "x offset NaN",
        "x offset -1e300",
        "count_over_time(x[Inf])",
        "count_over_time(x[1e300])",
    ] {
        let err = run(q).unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{q}: {err}");
    }
}

/// Go rounds a duration to the nanosecond, then drops what is below the
/// millisecond (`durationMilliseconds`). `x` has a sample at every
/// millisecond with that time as its value; Go's engine gives these answers.
#[test]
fn a_part_of_a_millisecond_is_dropped() {
    let desc = promql_parser::parse_series_desc("x 0+1x20").expect("series line parses");
    let source = MemorySeriesSource::from_descriptions(&[desc], 0.001);
    let engine = Engine::blocking().unwrap();
    for (query, want) in [
        ("x offset 0.0004", 10.0),
        ("x offset 0.0006", 10.0),
        ("x offset 0.0015", 9.0),
        ("x offset -0.0006", 10.0),
        ("x offset -0.0015", 11.0),
        ("sum_over_time(x[0.0026])", 19.0),
        ("sum_over_time(x[0.003])", 27.0),
        ("count_over_time(x[0.0036] offset 0.0016)", 3.0),
    ] {
        let answer = engine.range_query(&source, query, &RangeQuery::new(10, 10, 1));
        let decoded = promql_engine::series::decode(&answer.unwrap()).unwrap();
        assert_eq!(decoded.len(), 1, "{query}");
        assert_eq!(decoded[0].values(), [want], "{query}");
    }
}
