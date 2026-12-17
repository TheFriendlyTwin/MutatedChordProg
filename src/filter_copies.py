"""Stage 3.2: remove exact copies of training progressions (and optionally high 4-gram overlap)."""
import argparse
import pandas as pd

import config as C
from data_io import load_progressions, load_split, save_progressions


def ngrams(p, n=C.NGRAM):
    return [tuple(p[i:i + n]) for i in range(len(p) - n + 1)]


def train_sets(n=C.NGRAM):
    train = load_split("train")
    return {tuple(p) for p in train}, {g for p in train for g in ngrams(p, n)}


def overlap(p, train_ngrams, n=C.NGRAM):
    g = ngrams(p, n)
    return sum(x in train_ngrams for x in g) / max(len(g), 1)


def filter_progressions(progs, train_exact, train_ngrams, max_overlap=1.01):
    """max_overlap > 1 disables the 4-gram filter (exact-copy filtering only)."""
    keep = [p for p in progs if tuple(p) not in train_exact and overlap(p, train_ngrams) <= max_overlap]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["markov", "gru", "lstm", "transformer"])
    ap.add_argument("--max_overlap", type=float, default=1.01)
    a = ap.parse_args()
    exact, grams = train_sets()
    rows = []
    for m in a.models:
        path = C.RESULTS / "generations" / m / "raw.csv"
        if not path.exists():
            continue
        progs = load_progressions(path)
        kept = filter_progressions(progs, exact, grams, a.max_overlap)
        save_progressions(kept, C.RESULTS / "generations" / m / "filtered.csv")
        n_exact = sum(tuple(p) in exact for p in progs)
        rows.append(dict(model=m, generated=len(progs), exact_copy_rate=n_exact / len(progs),
                         kept=len(kept), removed=len(progs) - len(kept)))
    pd.DataFrame(rows).to_csv(C.RESULTS / "copy_rate_table.csv", index=False)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
