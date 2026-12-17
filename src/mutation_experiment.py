"""Stage 4: generate a fresh batch from the best model, create mutants, select by fitness, compare with originals.
Usage: python mutation_experiment.py [--model gru] [--control]"""
import argparse
import random

import numpy as np
import pandas as pd

import config as C
from coherence_metrics import load_scorer
from data_io import load_split, load_vocab, save_progressions
from filter_copies import train_sets
from fitness import fitness
from generate import generate
from model_loader import load_model
from mutation import Vocab, mutate, mutate_unconstrained
from novelty_metrics import encode_matrix, nn_edit_distance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=C.N_MUTATION_BATCH)
    ap.add_argument("--mutants", type=int, default=C.N_MUTANTS)
    ap.add_argument("--control", action="store_true", help="add unconstrained random-mutation control")
    ap.add_argument("--seed", type=int, default=C.SEED + 1)
    a = ap.parse_args()
    name = a.model or (C.RESULTS / "best_model.txt").read_text().strip()
    chords, cid = load_vocab()
    exact, grams = train_sets()
    scorer = load_scorer()
    from collections import Counter
    train = load_split("train")
    vocab = Vocab(chords, Counter(c for p in train for c in p))
    rng = random.Random(a.seed)

    model = load_model(name)
    batch = [[chords[i] for i in s] for s in generate(model, a.n, seed=a.seed)]
    batch = [p for p in batch if tuple(p) not in exact]
    save_progressions(batch, C.RESULTS / "mutations" / "batch.csv")

    arr = encode_matrix(train, cid)
    arr = arr[np.random.default_rng(C.SEED).choice(len(arr), min(len(arr), 50000), replace=False)]
    cand_rows, sel_rows = [], []
    for k, orig in enumerate(batch):
        f0, n0, s0 = fitness(orig, scorer, grams)
        cands = []
        for _ in range(a.mutants):
            m, ops = mutate(orig, vocab, rng)
            if m == orig:
                continue
            f, n, s = fitness(m, scorer, grams)
            cands.append((f, m, ops, n, s))
            cand_rows.append({"item": k, "original": " ".join(orig), "mutant": " ".join(m), "ops": ";".join(ops), "fitness": f})
        if not cands:
            continue
        f, m, ops, n, s = max(cands, key=lambda c: c[0])
        row = {"item": k, "original": " ".join(orig), "mutated": " ".join(m), "ops": ";".join(ops), "fitness_orig": f0, "fitness_mut": f}
        row["novel_4gram_orig"], row["novel_4gram_mut"] = n0, n
        row["nn_edit_orig"] = nn_edit_distance([cid[c] for c in orig], arr)
        row["nn_edit_mut"] = nn_edit_distance([cid[c] for c in m], arr)
        for key in s0:
            row[f"{key}_orig"], row[f"{key}_mut"] = s0[key], s[key]
        if a.control:
            r, _ = mutate_unconstrained(orig, vocab, rng)
            _, nr, sr = fitness(r, scorer, grams)
            row["control_mutated"] = " ".join(r); row["novel_4gram_ctrl"] = nr
            for key in sr:
                row[f"{key}_ctrl"] = sr[key]
        sel_rows.append(row)
    out = C.RESULTS / "mutations"
    pd.DataFrame(cand_rows).to_csv(out / "mutated_candidates.csv", index=False)
    pd.DataFrame(cand_rows).groupby("item").fitness.max().to_csv(out / "fitness_scores.csv")
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(out / "selected.csv", index=False)
    sel.to_csv(out / "mutation_comparison.csv", index=False)
    print("mutated", len(sel), "of", len(batch), "progressions from", name)


if __name__ == "__main__":
    main()
