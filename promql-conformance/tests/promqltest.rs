//! Prometheus's promqltest corpus, replayed against the Rust engine.
//!
//! 2,552 evals across 23 vendored `.test` files, each carrying its own
//! expected values. Unlike [the differential suite](differential.rs)
//! there is nothing to ask at runtime — no oracle, no Go, no network —
//! so this is the conformance suite that actually runs in CI.
//!
//! # What green means
//!
//! Everything named in `testdata/prometheus/SUPPORTED.toml` and
//! `testdata/promql-rs/SUPPORTED.toml` still passes. Those files are the
//! list of what this engine is expected to do *right now*, and nothing on
//! them may ever stop working.
//!
//! It is an allowlist, so the rest of the corpus runs without gating
//! anything. Three things turn CI red: a listed eval stops passing, an
//! unlisted eval starts passing (declare it), or a listed eval stops
//! existing after an upstream re-pin.
//!
//! # Seeing where we stand
//!
//! Just run it. The per-file scoreboard and the missing-feature table
//! print on every run, gated or not — a green tick never hides how much
//! of PromQL is left.
//!
//! ```sh
//! cargo test -p promql-conformance --test promqltest
//!
//! # every eval as its own trial, failing as it really is
//! PROMQL_PROMQLTEST_ALL=1 cargo test -p promql-conformance --test promqltest
//!
//! # ...narrowed to one file, or one feature you are implementing
//! PROMQL_PROMQLTEST_ALL=1 cargo test -p promql-conformance --test promqltest -- operators/
//! PROMQL_PROMQLTEST_ALL=1 cargo test -p promql-conformance --test promqltest -- topk
//! ```
//!
//! `PROMQL_PROMQLTEST_BLESS=1` rewrites `SUPPORTED.toml` and
//! `UNSUPPORTED.md` from what actually passes.
//!
//! # Cases written for promql-rs
//!
//! `testdata/promql-rs/` holds `.test` files written here, for behaviour
//! the vendored corpus does not reach, such as where Rust and Go regex
//! syntax disagree. They run under the same rules against their own
//! `SUPPORTED.toml`, so the vendored corpus's pass count stays its own.
//! Each trial name holds its corpus directory, `prometheus/` or
//! `promql-rs/`, before the file name.
//!
//! # What is not asserted
//!
//! `expect warn` / `info` / `no_warn` / `no_info` — 628 evals — need an
//! annotation channel the engine does not have. They are parsed, counted
//! and reported, but not checked; the count is printed so the gap stays
//! visible rather than silently passing.

use std::io::ErrorKind;
use std::path::Path;
use std::process::ExitCode;
use std::sync::OnceLock;

use libtest_mimic::{Arguments, Failed, Trial};
use promql_conformance::prometheus::script::{CORPUS_SUBDIR, PROMQL_RS_SUBDIR};
use promql_conformance::prometheus::supported::{self, Supported};
use promql_conformance::prometheus::{
    inventory_markdown, load_corpus, run_script, scoreboard, Outcome, Verdict,
};
use promql_conformance::DataFusionEngine;

/// Each corpus: its directory in this crate, and the prefix of its trial
/// names.
const CORPORA: [(&str, &str); 2] = [
    (CORPUS_SUBDIR, "prometheus/"),
    (PROMQL_RS_SUBDIR, "promql-rs/"),
];

fn main() -> ExitCode {
    let args = Arguments::from_args();
    let blessing = supported::bless_requested();
    let mut trials = Vec::new();

    for (name, prefix) in CORPORA {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
        let corpus = match load_corpus(&dir) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("cannot load the promqltest corpus {name}: {e}");
                return ExitCode::FAILURE;
            }
        };

        let outcomes: Vec<Outcome> = corpus
            .iter()
            .flat_map(|script| run_script(engine(), script))
            .collect();

        // Read it even when blessing: the "all" batches in it are human
        // choices that a bless has to preserve rather than overwrite.
        let declared = match Supported::load(&supported::path(&dir)) {
            Ok(s) => s,
            // A bless can create the file, but must not paper over a
            // corrupt one: losing the "all" batches in it would silently
            // weaken the gate.
            Err(supported::Error::Read { source, .. })
                if blessing && source.kind() == ErrorKind::NotFound =>
            {
                eprintln!("no {name}/{} yet — creating it", supported::FILE_NAME);
                Supported::default()
            }
            Err(e) => {
                eprintln!("cannot read the supported list: {e}");
                return ExitCode::FAILURE;
            }
        };

        eprint!("\n{name}:{}", scoreboard(&outcomes, &declared));
        annotations_note(&outcomes);

        if blessing {
            if let Err(e) = bless(&dir, &outcomes, &declared) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        } else if all_requested() {
            trials.extend(every_eval(prefix, &outcomes));
        } else {
            trials.extend(gated(prefix, &declared, &outcomes));
        }
    }

    if blessing {
        return ExitCode::SUCCESS;
    }
    libtest_mimic::run(&args, trials).exit_code()
}

/// Rewrite both generated files in `dir` from this run.
fn bless(dir: &Path, outcomes: &[Outcome], previous: &Supported) -> Result<(), String> {
    let (next, downgrades) = Supported::from_outcomes(outcomes, previous);

    for warning in &downgrades {
        eprintln!("  warning: {warning}");
    }

    let list = supported::path(dir);
    next.save(&list)
        .map_err(|e| format!("cannot write the supported list: {e}"))?;

    let inventory = dir.join("UNSUPPORTED.md");
    std::fs::write(&inventory, inventory_markdown(outcomes))
        .map_err(|e| format!("cannot write {}: {e}", inventory.display()))?;

    eprintln!(
        "\nwrote {} declared case(s) to {}\nwrote {}",
        next.len(),
        list.display(),
        inventory.display(),
    );
    Ok(())
}

/// One trial per declared eval, plus one per violation.
///
/// Undeclared evals get no trial. Registering several hundred
/// permanently-red ones would bury the few that mean something, and they
/// are already accounted for in the scoreboard above.
fn gated(prefix: &str, declared: &Supported, outcomes: &[Outcome]) -> Vec<Trial> {
    let violations = supported::check(declared, outcomes);

    // A violation and a passing trial can collide on one eval — an
    // unlisted case that passes is both. The violation is the one to
    // report, and two trials cannot share a name.
    let flagged: std::collections::BTreeSet<String> =
        violations.iter().map(|v| v.trial_name(prefix)).collect();

    let mut trials: Vec<Trial> = outcomes
        .iter()
        .filter(|o| o.verdict.is_pass() && declared.covers(&o.file, &o.id))
        .map(|o| format!("{prefix}{}/{}", o.file, o.id))
        .filter(|name| !flagged.contains(&format!("SUPPORTED {name}")))
        .map(|name| Trial::test(name, || Ok(())))
        .collect();

    trials.extend(violations.into_iter().map(|v| {
        let name = v.trial_name(prefix);
        Trial::test(name, move || Err(Failed::from(v.to_string())))
    }));

    trials
}

/// Every eval on its own, allowlist ignored: the view for working on the
/// engine rather than for guarding it.
fn every_eval(prefix: &str, outcomes: &[Outcome]) -> Vec<Trial> {
    outcomes
        .iter()
        .filter(|o| !matches!(o.verdict, Verdict::Skipped(_) | Verdict::Gated { .. }))
        .map(|o| {
            let name = format!("{prefix}{}/{}", o.file, o.id);
            let at = format!("{prefix}{}.test:{}", o.file, o.line);
            let query = o.query.clone();
            let verdict = o.verdict.clone();
            Trial::test(name, move || match verdict {
                Verdict::Pass => Ok(()),
                Verdict::Fail(detail) => Err(Failed::from(format!(
                    "{detail}\n  query: {query}\n  at:    {at}"
                ))),
                Verdict::Unsupported(feature) => Err(Failed::from(format!(
                    "{feature} is not supported yet\n  query: {query}\n  at:    {at}"
                ))),
                Verdict::Skipped(_) | Verdict::Gated { .. } => Ok(()),
            })
        })
        .collect()
}

/// Say how many assertions we parse but do not check, so the gap stays
/// visible instead of reading as coverage.
fn annotations_note(outcomes: &[Outcome]) {
    let unchecked = outcomes.iter().filter(|o| o.unchecked_annotations).count();
    if unchecked > 0 {
        eprintln!(
            "\n{unchecked} evals carry warn/info assertions that are parsed but not \
             checked — the engine has no annotation channel yet."
        );
    }
}

/// Ignore the allowlist and give every eval its own trial.
const ALL_ENV: &str = "PROMQL_PROMQLTEST_ALL";

fn all_requested() -> bool {
    std::env::var_os(ALL_ENV).is_some_and(|v| !v.is_empty() && v != "0")
}

fn engine() -> &'static DataFusionEngine {
    static ENGINE: OnceLock<DataFusionEngine> = OnceLock::new();
    ENGINE.get_or_init(|| DataFusionEngine::new().expect("the engine constructs"))
}
