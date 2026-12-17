"""Stage 1.6: fix tau (large-jump threshold), dissonance threshold and real-data reference ranges.
Run BEFORE evaluating any model."""
import json
import numpy as np

import config as C
from chord_utils import chord_dissonance, tonal_distance
from data_io import load_split


def main(pct=C.THRESHOLD_PERCENTILE):
    test = load_split("test")
    deltas = [tonal_distance(a, b) for p in test for a, b in zip(p[:-1], p[1:])]
    diss = [chord_dissonance(c) for p in test for c in p]
    t = {
        "percentile": pct,
        "tau": float(np.percentile(deltas, pct)),
        "dissonance_threshold": float(np.percentile(diss, pct)),
        "delta_mean_real": float(np.mean(deltas)),
        "delta_p5_p95": [float(np.percentile(deltas, 5)), float(np.percentile(deltas, 95))],
    }
    json.dump(t, open(C.PROC / "thresholds.json", "w"), indent=1)
    print(t)


if __name__ == "__main__":
    main()
