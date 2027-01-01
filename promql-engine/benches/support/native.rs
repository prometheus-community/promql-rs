//! The timing and heap suites use the same 15s native counter scrapes.

use promql_engine::{MemorySeriesSource, RangeQuery, Series};
use promql_histogram::{CounterResetHint, FloatHistogram, Span};

pub const SERIES: usize = 1_000;
pub const SAMPLES: usize = 300;
pub const BUCKETS: usize = 20;
pub const ROUTES: usize = 8;
const SCRAPE_MS: i64 = 15_000;

pub fn range() -> RangeQuery {
    let end = (SAMPLES - 1) as i64 * SCRAPE_MS;
    RangeQuery::new(end - 3_600_000, end, 30_000)
}

pub fn histogram_at(series: usize, sample: usize) -> FloatHistogram {
    // Bucket b gains 1 + (series + b) % 5 observations per scrape.
    let buckets: Vec<_> = (0..BUCKETS)
        .map(|b| ((sample + 1) * (1 + (series + b) % 5)) as f64)
        .collect();
    let count: f64 = buckets.iter().sum();
    FloatHistogram {
        counter_reset_hint: match sample {
            0 => CounterResetHint::Unknown,
            _ => CounterResetHint::NotReset,
        },
        schema: 3,
        count,
        sum: count * 0.25,
        positive_spans: vec![Span {
            offset: -8,
            length: BUCKETS as u32,
        }],
        positive_buckets: buckets,
        ..FloatHistogram::default()
    }
}

pub fn labels(i: usize) -> (String, String) {
    (format!("nginx-{i}"), format!("/{}", i % ROUTES))
}

pub fn series(labels: &[(&str, &str)], i: usize, samples: usize) -> Series {
    let histograms = (0..samples)
        .map(|j| (j as i64 * SCRAPE_MS, histogram_at(i, j)))
        .collect();
    Series::new(labels, Vec::new(), Vec::new())
        .unwrap()
        .with_histograms(histograms)
        .unwrap()
}

pub fn source() -> MemorySeriesSource {
    let all = (0..SERIES)
        .map(|i| {
            let (pod, route) = labels(i);
            series(
                &[
                    ("__name__", "http_request_duration_seconds"),
                    ("pod", &pod),
                    ("route", &route),
                ],
                i,
                SAMPLES,
            )
        })
        .collect();
    MemorySeriesSource::try_new(all).unwrap()
}
