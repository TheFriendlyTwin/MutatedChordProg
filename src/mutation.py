"""Constrained, GA-inspired mutation (Stage 4.2). Mutation only (no crossover).
Constraints: first chord is never changed; every mutated chord must be in the vocabulary;
no consecutive identical chords (the dataset collapses repeats); 1-2 edits per progression.
Operators: add_extension, change_quality, relative_swap, neighbour_substitution."""
import random
from collections import Counter

from chord_utils import chord_pcs, split_chord, tonal_distance

EXTENSIONS = {"": ["maj7", "7", "6", "add9"], "m": ["m7", "m9", "m6"], "7": ["9", "maj7"],
              "maj7": ["7", "maj9"], "m7": ["m9"], "sus4": ["7sus4"]}
QUALITY_SWAPS = {"": ["m", "sus4"], "m": ["", "dim"], "7": ["m7", "sus4"], "maj7": ["m7"],
                 "m7": ["7", "maj7"], "sus4": ["", "m"], "dim": ["m"]}
MAJOR_LIKE = {"", "maj7", "6", "add9", "7", "9", "maj9"}
MINOR_LIKE = {"m", "m7", "m9", "m6"}


class Vocab:
    """Maps (root_pc, quality) to the most frequent spelling in the vocabulary."""

    def __init__(self, chords, train_counts=None):
        self.chords = list(chords)
        self.set = set(chords)
        cnt = train_counts or Counter()
        self.spell = {}
        for c in chords:
            p = split_chord(c)
            if p is None:
                continue
            if "/" in c:
                continue
            if p not in self.spell or cnt.get(c, 0) > cnt.get(self.spell[p], 0):
                self.spell[p] = c

    def find(self, root, quality):
        return self.spell.get((root % 12, quality))


def _ops(chord, vocab, rng):
    root, q = split_chord(chord)
    cands = []
    for e in EXTENSIONS.get(q, []):
        cands.append(("add_extension", vocab.find(root, e)))
    for s in QUALITY_SWAPS.get(q, []):
        cands.append(("change_quality", vocab.find(root, s)))
    if q in MAJOR_LIKE:
        cands.append(("relative_swap", vocab.find(root + 9, "m")))
    if q in MINOR_LIKE:
        cands.append(("relative_swap", vocab.find(root + 3, "")))
    near = [c for c in vocab.set if "/" not in c and c != chord and tonal_distance(chord, c) <= 3
            and len(chord_pcs(chord) & chord_pcs(c)) >= 2]
    if near:
        cands.append(("neighbour_substitution", rng.choice(sorted(near))))
    return [(op, c) for op, c in cands if c and c != chord and c in vocab.set]


def mutate(prog, vocab, rng, n_edits=None):
    """Return (mutated_progression, [ops applied])."""
    rng = rng if isinstance(rng, random.Random) else random.Random(rng)
    n_edits = n_edits or rng.choice([1, 2])
    new, applied = list(prog), []
    positions = list(range(1, len(prog)))
    rng.shuffle(positions)
    for pos in positions:
        if len(applied) >= n_edits:
            break
        options = _ops(new[pos], vocab, rng)
        rng.shuffle(options)
        for op, c in options:
            left_ok = new[pos - 1] != c
            right_ok = pos == len(new) - 1 or new[pos + 1] != c
            if left_ok and right_ok:
                new[pos] = c
                applied.append(f"{op}@{pos}")
                break
    return new, applied


def mutate_unconstrained(prog, vocab, rng):
    """Optional control (4.6): replace 1-2 random non-first chords with random vocabulary chords."""
    rng = rng if isinstance(rng, random.Random) else random.Random(rng)
    new = list(prog)
    for pos in rng.sample(range(1, len(prog)), rng.choice([1, 2])):
        new[pos] = rng.choice(vocab.chords)
    return new, ["random"]
