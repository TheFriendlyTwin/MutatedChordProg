"""Key-agnostic harmonic coherence metrics (Stage 3.4). No key estimation, no cadence checks."""
import argparse
import json

import numpy as np
import pandas as pd

import config as C
from chord_utils import chord_dissonance, tonal_distance
from data_io import load_progressions, load_split, load_transitions, load_vocab


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


class CoherenceScorer:
    def __init__(self, tau, diss_threshold, alpha=1.0):
        self.tau, self.dth = tau, diss_threshold
        chords, self.cid = load_vocab()
        counts, _ = load_transitions()
        self.counts = counts
        self.logP = np.log((counts + alpha) / (counts + alpha).sum(1, keepdims=True))

    def score(self, prog):
        d = [tonal_distance(a, b) for a, b in zip(prog[:-1], prog[1:])]
        jumps = [x > self.tau for x in d]
        diss = [chord_dissonance(c) for c in prog]
        dflags = [x > self.dth for x in diss]
        ids = [self.cid[c] for c in prog]
        pairs = list(zip(ids[:-1], ids[1:]))
        bigrams = list(zip(prog[:-1], prog[1:]))
        rep = [a == b or bigrams[i] in bigrams[:i] for i, (a, b) in enumerate(bigrams)]
        return {
            "ctd_mean": float(np.mean(d)),
            "ctd_max": float(np.max(d)),
            "large_jump_rate": float(np.mean(jumps)),
            "longest_jump_run": longest_run(jumps),
            "mean_excess_distance": float(np.mean([max(0.0, x - self.tau) for x in d])),
            "dissonant_chord_rate": float(np.mean(dflags)),
            "dissonant_run_length": longest_run(dflags),
            "transition_plausibility": float(np.mean([self.logP[a, b] for a, b in pairs])),
            "illegal_transition_rate": float(np.mean([self.counts[a, b] == 0 for a, b in pairs])),
            "repetition_rate": float(np.mean(rep)),
        }

    def score_many(self, progs):
        return pd.DataFrame([self.score(p) for p in progs])


def load_scorer():
    t = json.load(open(C.PROC / "thresholds.json"))
    return CoherenceScorer(t["tau"], t["dissonance_threshold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["markov", "gru", "lstm", "transformer"])
    ap.add_argument("--file", default="filtered.csv")
    a = ap.parse_args()
    sc = load_scorer()
    rows = []
    for m in a.models:
        path = C.RESULTS / "generations" / m / a.file
        if path.exists():
            df = sc.score_many(load_progressions(path))
            df.to_csv(C.RESULTS / "generations" / m / "coherence_per_item.csv", index=False)
            rows.append({"source": m, **df.mean().to_dict()})
    test = load_split("test")
    rng = np.random.default_rng(C.SEED)
    ref = [test[i] for i in rng.choice(len(test), min(len(test), 500), replace=False)]
    rows.append({"source": "real_test", **sc.score_many(ref).mean().to_dict()})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "coherence_metrics.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
