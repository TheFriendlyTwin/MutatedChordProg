"""Stage 3.1: sample progressions with temperature and nucleus (top-p) sampling.
Usage: python generate.py --model gru --n 200"""
import argparse
import numpy as np

import config as C
from data_io import load_vocab, save_progressions
from model_loader import load_model


def sample_next(probs, temperature, top_p, rng):
    p = np.asarray(probs, dtype="float64")
    p = np.power(np.clip(p, 1e-12, None), 1.0 / temperature)
    p /= p.sum()
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    keep = order[: int(np.searchsorted(cum, top_p)) + 1]
    q = p[keep] / p[keep].sum()
    return int(rng.choice(keep, p=q))


def generate(model, n, length=C.SEQ_LEN, temperature=C.TEMPERATURE, top_p=C.TOP_P, seed=C.SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        seq = []
        for _ in range(length):
            seq.append(sample_next(model.next_probs(seq), temperature, top_p, rng))
        out.append(seq)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=C.N_GENERATE)
    ap.add_argument("--temperature", type=float, default=C.TEMPERATURE)
    ap.add_argument("--top_p", type=float, default=C.TOP_P)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    chords, _ = load_vocab()
    seqs = generate(load_model(a.model), a.n, temperature=a.temperature, top_p=a.top_p, seed=a.seed)
    save_progressions([[chords[i] for i in s] for s in seqs], C.RESULTS / "generations" / a.model / "raw.csv")
    print("saved", len(seqs), "progressions for", a.model)


if __name__ == "__main__":
    main()
