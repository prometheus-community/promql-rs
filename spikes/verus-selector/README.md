# Verus spike: the selector lookback walk

A Verus-verified copy of the non-`@` path of `advance_selector`
(`promql-engine/src/selector.rs`). Not part of the workspace or CI.

    # Verus 0.2026.12.13.c2ee748 needs rustup with Rust 1.100.1
    verus src/lib.rs --crate-type=lib          # ~1.5 s
    cargo verus focus                          # ~25 s warm, 2.5 min cold
    VERUS=$(which verus) python3 -I mutate.py src/lib.rs   # each seeded bug must fail
