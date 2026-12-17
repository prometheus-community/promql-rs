"""Mutation check: each plausible bug must make Verus reject selector.rs."""
import os, subprocess, sys

V = os.environ.get("VERUS", "verus")
src = open(sys.argv[1]).read()
MUTANTS = [
    ("closed lookback (>= instead of >)", "if t > ref_time - p.window_ms", "if t >= ref_time - p.window_ms"),
    ("walk stops before equal timestamp", "ts[h] <= ref_time", "ts[h] < ref_time"),
    ("sortedness not required", "        sorted(ts@),\n        // `hi`", "        // `hi`"),
    ("offset unbounded", "&&& -MAX_TIME_MS <= self.offset_ms <= MAX_TIME_MS", "&&& -MAX_TIME_MS <= self.offset_ms"),
    ("window unbounded", "&&& 0 <= self.window_ms <= MAX_TIME_MS", "&&& 0 <= self.window_ms"),
    ("stale marker not checked", "&& !is_stale(v)", ""),
    ("lo not saturated", "it.lo = if it.hi >= 1 { it.hi - 1 } else { 0 };", "it.lo = it.hi - 1;"),
    ("hi not required consistent", "        old(it).next_step < steps && old(it).hi > old(it).base\n", "        false && old(it).next_step < steps && old(it).hi > old(it).base\n"),
]
for name, a, b in MUTANTS:
    assert a in src, name
    open("/tmp/m.rs", "w").write(src.replace(a, b, 1))
    out = subprocess.run([V, "/tmp/m.rs", "--crate-type=lib"], capture_output=True, text=True, env=os.environ).stdout + \
        subprocess.run([V, "/tmp/m.rs", "--crate-type=lib"], capture_output=True, text=True, env=os.environ).stderr
    res = [l for l in out.splitlines() if l.startswith("verification results") or l.startswith("error:")][:2]
    print(f"{name}: {' | '.join(res)}")
