"""Stage 1: clean Chordonomicon, build vocabulary, split by song, tokenise, transition matrix."""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

import config as C
from chord_utils import split_chord

TAG_RE = re.compile(r"<[^>]+>")


def song_to_chords(text):
    toks = [t.split("/")[0] for t in TAG_RE.sub(" ", str(text)).split()
            if split_chord(t) is not None]
    out = []
    for t in toks:
        if not out or out[-1] != t:
            out.append(t)
    return out


def windows(chords, L=C.SEQ_LEN, stride=C.STRIDE):
    return [chords[i:i + L] for i in range(0, len(chords) - L + 1, stride)]


def main(raw=C.RAW):
    df = pd.read_csv(raw, usecols=lambda c: c in ("id", "chords"))
    if "id" not in df:
        df["id"] = np.arange(len(df))
    df["chord_list"] = df["chords"].map(song_to_chords)
    df = df[df["chord_list"].map(len) >= C.SEQ_LEN].reset_index(drop=True)

    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(len(df))
    n_tr = int(C.SPLIT[0] * len(df)); n_va = int(C.SPLIT[1] * len(df))
    split = np.empty(len(df), dtype=object)
    split[perm[:n_tr]] = "train"
    split[perm[n_tr:n_tr + n_va]] = "val"
    split[perm[n_tr + n_va:]] = "test"
    df["split"] = split

    counts = Counter(c for cl in df.loc[df.split == "train", "chord_list"] for c in cl)
    chords = sorted(c for c, n in counts.items() if n >= C.MIN_CHORD_COUNT)
    cid = {c: i for i, c in enumerate(chords)}

    rows = []
    for song_id, sp, cl in zip(df["id"], df["split"], df["chord_list"]):
        for w in windows(cl):
            if all(c in cid for c in w):
                rows.append((song_id, sp, " ".join(w)))
    out = pd.DataFrame(rows, columns=["song_id", "split", "progression"])
    out.to_csv(C.PROC / "clean_progressions.csv", index=False)
    for sp in ("train", "val", "test"):
        out[out.split == sp][["song_id", "progression"]].to_csv(C.TOK / f"{sp}.csv", index=False)

    json.dump({"chords": chords, "bos": len(chords)}, open(C.PROC / "chord_vocabulary.json", "w"), indent=1)

    V = len(chords)
    T = np.zeros((V, V)); start = np.zeros(V)
    for p in out.loc[out.split == "train", "progression"]:
        ids = [cid[c] for c in p.split()]
        start[ids[0]] += 1
        for a, b in zip(ids[:-1], ids[1:]):
            T[a, b] += 1
    np.savez(C.PROC / "transition_matrix.npz", counts=T, start=start, chords=np.array(chords))
    print(out.split.value_counts().to_dict(), "vocab", V)


if __name__ == "__main__":
    main()
