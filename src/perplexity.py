"""Stage 2.4: test perplexity and next-chord accuracy for all models (BOS masked, same context for all)."""
import numpy as np
import pandas as pd

import config as C
from data_io import load_split, load_vocab
from model_loader import load_model


def evaluate(model, progs, cid):
    nll, hits, n = 0.0, 0, 0
    for p in progs:
        ids = [cid[c] for c in p]
        for t, y in enumerate(ids):
            probs = model.next_probs(ids[:t])
            nll -= np.log(max(probs[y], 1e-12))
            hits += int(np.argmax(probs) == y); n += 1
    return float(np.exp(nll / n)), nll / n, hits / n


def main(models=("markov", "gru", "lstm", "transformer")):
    chords, cid = load_vocab()
    test = load_split("test")
    rows = []
    for m in models:
        try:
            ppl, ce, acc = evaluate(load_model(m), test, cid)
            rows.append(dict(model=m, perplexity=ppl, cross_entropy=ce, next_chord_accuracy=acc))
            print(rows[-1])
        except (FileNotFoundError, ModuleNotFoundError):
            print("missing model", m)
    pd.DataFrame(rows).to_csv(C.RESULTS / "perplexity.csv", index=False)


if __name__ == "__main__":
    main()
