"""Chord parsing, tonal distance and dissonance scoring (key-agnostic)."""
import re
from functools import lru_cache
from itertools import combinations

NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Chordonomicon writes sharps as "s" (e.g. "Fs7" = F#7) and minor as "min"; "sus" must not be read as a sharp.
ROOT_RE = re.compile(r"^([A-G])(#|b|s(?!us)|)(.*)$")

# Interval-class weights for the dissonance score (state these in the thesis).
IC_WEIGHTS = {1: 1.0, 6: 0.5, 2: 0.25}
ADD_INTERVAL = {"9": 2, "2": 2, "11": 5, "4": 5, "13": 9, "6": 9}


def normalise_quality(q):
    q = q.replace("min", "m").replace("M7", "maj7").replace("Maj", "maj")
    q = q.replace("\u00b0", "dim").replace("+", "aug").replace("(", "").replace(")", "")
    return q


def split_chord(token):
    """Return (root_pc, quality) or None. Slash bass notes are ignored."""
    m = ROOT_RE.match(token.strip())
    if not m:
        return None
    letter, acc, rest = m.groups()
    pc = NOTE_PC[letter] + (1 if acc in ("#", "s") else -1 if acc == "b" else 0)
    return pc % 12, normalise_quality(rest.split("/")[0])


ALT_INTERVAL = {("b", "9"): 1, ("#", "9"): 3, ("#", "11"): 6, ("b", "13"): 8, ("b", "11"): 4, ("#", "13"): 10}


@lru_cache(maxsize=None)
def quality_intervals(q):
    """Pitch-class intervals above the root for a (cleaned) chord-quality string.
    Handles alterations such as 7b9, maj9#11, m11(b13) and 'no3'."""
    adds = re.findall(r"add(\d+)", q)
    base = re.sub(r"add\d+", "", q)
    no3 = "no3" in base
    base = base.replace("no3", "")
    alts = re.findall(r"([#b])(5|9|11|13)", base)
    base = re.sub(r"[#b](?:5|9|11|13)", "", base)
    s = {0}
    minor = base.startswith("m") and not base.startswith("maj")
    dim = "dim" in base
    if "sus2" in base:
        s.add(2)
    elif "sus" in base:
        s.add(5)
    elif base == "5":
        pass
    else:
        s.add(3 if (minor or dim) else 4)
    if base == "5":
        s.add(7)
    elif dim or ("b", "5") in alts:
        s.add(6)
    elif "aug" in base or ("#", "5") in alts:
        s.add(8)
    else:
        s.add(7)
    ext = re.search(r"(13|11|9|7)", base)
    if "maj" in base and ext:
        s.add(11)
    elif "dim7" in base:
        s.add(9)
    elif ext:
        s.add(10)
    if ext and ext.group(1) in ("9", "11", "13"):
        s.add(2)
        if ext.group(1) in ("11", "13"):
            s.add(5)
        if ext.group(1) == "13":
            s.add(9)
    if re.search(r"(?<!\d)6(?!\d)", base):
        s.add(9)
    for a in adds:
        if a in ADD_INTERVAL:
            s.add(ADD_INTERVAL[a])
    for acc, num in alts:
        if (acc, num) in ALT_INTERVAL:
            s.add(ALT_INTERVAL[(acc, num)])
    if no3:
        s.discard(3); s.discard(4)
    return frozenset(s)


@lru_cache(maxsize=None)
def chord_pcs(token):
    parsed = split_chord(token)
    if parsed is None:
        return None
    root, q = parsed
    return frozenset((root + i) % 12 for i in quality_intervals(q))


def root_pc(token):
    p = split_chord(token)
    return None if p is None else p[0]


def _fifths_pos(pc):
    return (pc * 7) % 12


def tonal_distance(a, b):
    """delta = j + k (simplified Lerdahl): circle-of-fifths steps between roots
    plus the number of pitch classes of b that are not in a."""
    ra, rb = root_pc(a), root_pc(b)
    pa, pb = chord_pcs(a), chord_pcs(b)
    if ra is None or rb is None:
        return 0.0
    d = abs(_fifths_pos(ra) - _fifths_pos(rb))
    j = min(d, 12 - d)
    return float(j + len(pb - pa))


def chord_dissonance(token):
    pcs = chord_pcs(token)
    if not pcs:
        return 0.0
    total = 0.0
    for x, y in combinations(sorted(pcs), 2):
        d = (y - x) % 12
        total += IC_WEIGHTS.get(min(d, 12 - d), 0.0)
    return total
