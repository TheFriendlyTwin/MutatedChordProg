"""Stage 4.5: per-progression delta (mutated - original) with bootstrap 95% CI and tolerance check.
Tolerances (fixed after the pilot) go in results/mutations/tolerances.json, e.g. {"ctd_mean": 0.5}."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results" / "mutations"
METRICS = ["novel_4gram", "nn_edit", "ctd_mean", "ctd_max", "large_jump_rate", "longest_jump_run", "mean_excess_distance",
           "dissonant_chord_rate", "dissonant_run_length", "transition_plausibility", "illegal_transition_rate", "repetition_rate"]


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    df = pd.read_csv(M / "mutation_comparison.csv")
    tol_path = M / "tolerances.json"
    tol = json.load(open(tol_path)) if tol_path.exists() else {}
    rows = []
    for m in METRICS:
        a, b = (f"{m}_orig", f"{m}_mut") if f"{m}_orig" in df else (None, None)
        if a is None:
            continue
        d = (df[b] - df[a]).to_numpy(dtype=float)
        lo, hi = boot_ci(d)
        row = dict(metric=m, mean_delta=d.mean(), ci_low=lo, ci_high=hi, n=len(d))
        if m in tol:
            row["tolerance"] = tol[m]; row["within_tolerance"] = bool(hi <= tol[m])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(M / "mutation_deltas.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
