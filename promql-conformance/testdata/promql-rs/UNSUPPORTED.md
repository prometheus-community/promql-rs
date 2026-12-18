# What the engine is missing

Generated — do not edit by hand. Regenerated alongside `SUPPORTED.toml` by:

```sh
PROMQL_PROMQLTEST_BLESS=1 cargo test -p promql-conformance --test promqltest
```

Nothing here gates CI. This file is the roadmap, and the core line below is the target: it reads 100% when the engine passes every eval that is neither native histograms, subquery nor experimental syntax. An eval is flag-gated if a stock parser refuses its query at a feature gate, or by its file where the grammar has no productions to reach the gate with (`docs/feature-flags.md`, Conformance). An eval is native-histogram if an expected row is a native histogram sample or a selector in its query matches, by its label matchers, a series the active load blocks load with native histogram samples (`{{…}}`, or derived by `load_with_nhcb`). Each eval is in exactly one category, first match wins: flag-gated, native histograms, subquery, core. The category comes from the eval, never from whether it passes, so the denominators hold still.

**Core: 4 of 7 evals pass (57.1%).**

- Native histograms: 0 of 0 pass.
- Subqueries: 0 of 0 pass.
- Experimental (flag-gated): 0 of 0 pass, run with every gate open and never in `SUPPORTED.toml`; `docs/feature-flags.md` lists the flags.
  - `promql-experimental-functions`: 0 of 0
  - `promql-duration-expr`: 0 of 0
  - `promql-extended-range-selectors`: 0 of 0
  - `promql-binop-fill-modifiers`: 0 of 0

All but the flag-gated: **4 of 7 evals pass** (57.1%).

## Core evals

| | evals |
|---|---:|
| total | 7 |
| passing | 4 |
| not passing | 3 |

The not-passing ones are the missing features and the unattributed failures below. Fixing those is what takes the core to 100%.

## Why core evals fail

Each failing core eval is filed under a missing feature the engine names, or left unattributed: what is left there is the work nobody has named yet.

| failing evals | reason |
|---:|---|
| 0 | missing features |
| 3 | unattributed |
| 3 | **total** |

## Missing features

| evals blocked | feature |
|---:|---|

## Unattributed failures

Core evals the engine does not name a missing feature for: wrong results, panics, errors nobody has classified. Ids are spelled as in `SUPPORTED.toml`.

### regex (2)

- `regex_digit{v=~"\\d"} @ 0`
- `regex_digit{v!~"\\d"} @ 0`

### regex_refused (1)

- `regex_bad{v=~"(?x)a"} @ 0`

## By file

| file | evals | native histograms | subquery | flag-gated | passing | passing core | |
|---|---:|---:|---:|---:|---:|---:|---|
| regex | 5 | 0 | 0 | 0 | 3 (60%) | 3 of 5 (60%) |  |
| regex_refused | 2 | 0 | 0 | 0 | 1 (50%) | 1 of 2 (50%) |  |

---

Some failures are one cause wearing many hats — a single lexer gap can account for hundreds of rows above. Read a handful before picking, with:

```sh
PROMQL_PROMQLTEST_ALL=1 cargo test -p promql-conformance --test promqltest -- <file>/
```
