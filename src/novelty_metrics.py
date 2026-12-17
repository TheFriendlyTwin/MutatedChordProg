"""Novelty metrics (Stage 3.3). All inputs are lists of progressions (lists of chord strings)."""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

import config as C
from data_io import load_progressions, load_split, load_vocab


def ngram_set(progs, n=C.NGRAM):
    return {tuple(p[i:i + n]) for p in progs for i in range(len(p) - n + 1)}


def exact_copy_rate(gen, train):
    t = {tuple(p) for p in train}
    return float(np.mean([tuple(p) in t for p in gen]))


def novel_ngram_rate(gen, train_ngrams, n=C.NGRAM):
    grams = [tuple(p[i:i + n]) for p in gen for i in range(len(p) - n + 1)]
    return float(np.mean([g not in train_ngrams for g in grams]))


def novel_ngram_rate_single(p, train_ngrams, n=C.NGRAM):
    g = [tuple(p[i:i + n]) for i in range(len(p) - n + 1)]
    return float(np.mean([x not in train_ngrams for x in g])) if g else 0.0


def chord_histogram_entropy(progs):
    c = Counter(ch for p in progs for ch in p)
    pr = np.array(list(c.values()), dtype=float); pr /= pr.sum()
    return float(-(pr * np.log(pr)).sum())


def chord_coverage(progs):
    return len({ch for p in progs for ch in p})


def distinct_rate(progs):
    return len({tuple(p) for p in progs}) / len(progs)


def encode_matrix(progs, cid):
    return np.array([[cid[c] for c in p] for p in progs], dtype=np.int16)


def nn_edit_distance(query, train_arr):
    """Vectorised Levenshtein distance from one query to every row of train_arr (equal lengths)."""
    L, M = len(query), train_arr.shape[0]
    prev = [np.full(M, j, dtype=np.int16) for j in range(L + 1)]
    for i in range(1, L + 1):
        cur = [np.full(M, i, dtype=np.int16)]
        for j in range(1, L + 1):
            cost = (train_arr[:, j - 1] != query[i - 1]).astype(np.int16)
            cur.append(np.minimum(np.minimum(prev[j] + 1, cur[j - 1] + 1), prev[j - 1] + cost))
        prev = cur
    return int(prev[L].min())


def mean_nn_distance(gen, train_arr, cid):
    return float(np.mean([nn_edit_distance([cid[c] for c in p], train_arr) for p in gen]))


def novelty_report(gen, train, cid, train_ngrams, train_arr):
    return {
        "n": len(gen),
        "exact_copy_rate": exact_copy_rate(gen, train),
        "novel_4gram_rate": novel_ngram_rate(gen, train_ngrams),
        "CHE_pooled": chord_histogram_entropy(gen),
        "CHE_mean_per_progression": float(np.mean([chord_histogram_entropy([p]) for p in gen])),
        "chord_coverage_pooled": chord_coverage(gen),
        "chord_coverage_mean": float(np.mean([len(set(p)) for p in gen])),
        "distinct_generation_rate": distinct_rate(gen),
        "nn_edit_distance_mean": mean_nn_distance(gen, train_arr, cid),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["markov", "gru", "lstm", "transformer"])
    ap.add_argument("--file", default="filtered.csv")
    ap.add_argument("--nn_sample", type=int, default=50000, help="training rows used for NN distance (0 = all)")
    a = ap.parse_args()
    chords, cid = load_vocab()
    train = load_split("train")
    grams = ngram_set(train)
    rng = np.random.default_rng(C.SEED)
    arr = encode_matrix(train, cid)
    if a.nn_sample and len(arr) > a.nn_sample:
        arr = arr[rng.choice(len(arr), a.nn_sample, replace=False)]
    rows = []
    for m in a.models:
        path = C.RESULTS / "generations" / m / a.file
        if path.exists():
            rows.append({"source": m, **novelty_report(load_progressions(path), train, cid, grams, arr)})
    test = load_split("test")
    ref = [test[i] for i in rng.choice(len(test), min(len(test), 200), replace=False)]
    rows.append({"source": "real_test", **novelty_report(ref, train, cid, grams, arr)})
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "novelty_metrics.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
