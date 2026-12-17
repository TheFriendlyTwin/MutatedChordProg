import json
import numpy as np
import pandas as pd
import config as C

def is_special(token):
    return token.startswith("<") and token.endswith(">")


def load_vocab():
    """Returns (chords, chord_to_index). Indices are chord-only (0..V-1), i.e. file id minus the number of special
    tokens. The models use the index V as their <START> token."""
    v = json.load(open(C.PROC / "chord_vocabulary.json", encoding="utf-8"))
    if "chord_to_id" in v:
        chords = [c for c, _ in sorted(v["chord_to_id"].items(), key=lambda kv: kv[1]) if not is_special(c)]
    else:  # old format
        chords = v["chords"]
    return chords, {c: i for i, c in enumerate(chords)}


def load_split(name):
    """Returns list of progressions (each a list of chord strings)."""
    df = pd.read_csv(C.TOK / f"{name}.csv")
    return [p.split() for p in df["progression"]]


def load_progressions(path):
    df = pd.read_csv(path)
    col = "progression" if "progression" in df else df.columns[0]
    return [p.split() for p in df[col]]


def save_progressions(progs, path, extra=None):
    df = pd.DataFrame({"progression": [" ".join(p) for p in progs]})
    if extra:
        for k, v in extra.items():
            df[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_transitions():
    z = np.load(C.PROC / "transition_matrix.npz", allow_pickle=True)
    return z["counts"], z["start"]
