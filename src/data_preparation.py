"""Stage 1: clean Chordonomicon with chord_cleaning.py, split by song, build the vocabulary from the
TRAINING split only, create 8-chord windows, tokenise, and build the Markov transition matrix.

Cleaning order per song:
 1. chord_cleaning.normalize_chord_sequence  (section labels, typos, s->#, min->m, flats->sharps, bass removed)
 2. drop songs that contain an invalid chord (INVALID_CHORDS or a label the chord parser cannot read)
 3. collapse consecutive repeats (bass removal creates new ones)
 4. drop songs shorter than SEQ_LEN
 5. split songs 80/10/10; vocabulary = chords with frequency >= MIN_CHORD_COUNT in the training songs
 6. windows (SEQ_LEN, STRIDE) are kept only if every chord is in the vocabulary (unknown chords removed, not <UNK>)
"""
import json
from collections import Counter

import numpy as np
import pandas as pd

import config as C
from chord_cleaning import (INVALID_CHORDS, build_chord_vocabulary, clean_chord_sequences,
                            collapse_consecutive_repeats, find_suspicious_labels, find_unknown_chords,
                            remove_empty_or_short_progressions, remove_invalid_chord_progressions,
                            save_vocabulary)
from chord_utils import split_chord

SEQ = "chord_sequence_without_bass"


def windows(chords, L=C.SEQ_LEN, stride=C.STRIDE):
    return [chords[i:i + L] for i in range(0, len(chords) - L + 1, stride)]


def main(raw=C.RAW):
    df = pd.read_csv(raw, usecols=lambda c: c in ("id", "chords"))
    if "id" not in df:
        df["id"] = np.arange(len(df))
    report = {"songs_in_file": int(len(df))}

    df = clean_chord_sequences(df, chord_column="chords", output_column=SEQ)
    labels = {c for seq in df[SEQ] for c in set(seq)}
    unparseable = {c for c in labels if split_chord(c) is None}
    report["invalid_labels"] = sorted(unparseable | (INVALID_CHORDS & labels))[:200]

    df, report["songs_removed_invalid_chord"] = remove_invalid_chord_progressions(
        df, SEQ, invalid_chords=INVALID_CHORDS | unparseable)
    df[SEQ] = df[SEQ].map(collapse_consecutive_repeats)
    df, report["songs_removed_too_short"] = remove_empty_or_short_progressions(df, SEQ, min_length=C.SEQ_LEN)
    df = df.reset_index(drop=True)
    report["songs_kept"] = int(len(df))

    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(len(df))
    n_tr = int(C.SPLIT[0] * len(df)); n_va = int(C.SPLIT[1] * len(df))
    split = np.empty(len(df), dtype=object)
    split[perm[:n_tr]], split[perm[n_tr:n_tr + n_va]], split[perm[n_tr + n_va:]] = "train", "val", "test"
    df["split"] = split

    train_df = df[df.split == "train"]
    vocab, freqs = build_chord_vocabulary(train_df, SEQ, min_frequency=C.MIN_CHORD_COUNT)
    save_vocabulary(C.PROC / "chord_vocabulary.json", vocab, freqs, min_frequency=C.MIN_CHORD_COUNT,
                    source_column=SEQ, version=C.VOCAB_VERSION)
    cid = {c: i for i, c in enumerate(vocab)}
    report["vocabulary_size"] = len(vocab)
    report["suspicious_vocabulary_labels"] = find_suspicious_labels(vocab)
    if report["suspicious_vocabulary_labels"]:
        print("WARNING: labels outside the cleaned-label grammar:", report["suspicious_vocabulary_labels"])
    report["unknown_chord_tokens"] = {sp: int(sum(find_unknown_chords(df[df.split == sp], vocab, SEQ).values()))
                                      for sp in ("train", "val", "test")}

    rows = []
    for song_id, sp, cl in zip(df["id"], df["split"], df[SEQ]):
        for w in windows(cl):
            if all(c in cid for c in w):
                rows.append((song_id, sp, " ".join(w)))
    out = pd.DataFrame(rows, columns=["song_id", "split", "progression"])
    report["windows_before_cap"] = {k: int(v) for k, v in out.split.value_counts().items()}
    parts = []
    for sp, g in out.groupby("split"):
        cap = C.MAX_WINDOWS.get(sp)
        parts.append(g.sample(n=min(cap, len(g)), random_state=C.SEED) if cap else g)
    out = pd.concat(parts).sort_index().reset_index(drop=True)
    report["windows_final"] = {k: int(v) for k, v in out.split.value_counts().items()}

    out.to_csv(C.PROC / "clean_progressions.csv", index=False)
    for sp in ("train", "val", "test"):
        out[out.split == sp][["song_id", "progression"]].to_csv(C.TOK / f"{sp}.csv", index=False)

    V = len(vocab)
    T = np.zeros((V, V)); start = np.zeros(V)
    for p in out.loc[out.split == "train", "progression"]:
        ids = [cid[c] for c in p.split()]
        start[ids[0]] += 1
        for a, b in zip(ids[:-1], ids[1:]):
            T[a, b] += 1
    np.savez(C.PROC / "transition_matrix.npz", counts=T, start=start, chords=np.array(vocab))
    json.dump(report, open(C.PROC / "cleaning_report.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("invalid_labels",)}, indent=1))


if __name__ == "__main__":
    main()
