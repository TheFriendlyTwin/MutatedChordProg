"""Stage 5.1: render chord progressions to MIDI with identical tempo, instrument and chord duration.
Pure Python (no dependencies). Convert to WAV with FluidSynth if installed:
    fluidsynth -ni soundfont.sf2 file.mid -F file.wav -r 44100"""
import argparse
from pathlib import Path

from chord_utils import chord_pcs, root_pc

TICKS = 480
BPM = 90
BEATS_PER_CHORD = 4
PROGRAM = 0  # acoustic grand piano


def _vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80); n >>= 7
    return bytes(reversed(out))


def voicing(chord):
    pcs = sorted(chord_pcs(chord))
    root = root_pc(chord)
    notes = [48 + root]  # bass
    for pc in pcs:  # upper voices placed in 60..71
        notes.append(60 + (pc % 12))
    return sorted(set(notes))


def progression_to_midi(chords, path):
    ev = bytearray()
    ev += _vlq(0) + bytes([0xFF, 0x51, 0x03]) + int(60_000_000 / BPM).to_bytes(3, "big")
    ev += _vlq(0) + bytes([0xC0, PROGRAM])
    dur = TICKS * BEATS_PER_CHORD
    for ch in chords:
        notes = voicing(ch)
        for i, n in enumerate(notes):
            ev += _vlq(0) + bytes([0x90, n, 80])
        for i, n in enumerate(notes):
            ev += _vlq(dur - 10 if i == 0 else 0) + bytes([0x80, n, 0])
        ev += _vlq(10) + bytes([0xB0, 123, 0])
    ev += _vlq(0) + bytes([0xFF, 0x2F, 0x00])
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + TICKS.to_bytes(2, "big")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(header + b"MTrk" + len(ev).to_bytes(4, "big") + bytes(ev))


def main():
    import config as C
    from data_io import load_progressions
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=str(C.AUDIO / "rendered"))
    ap.add_argument("--prefix", default="item")
    a = ap.parse_args()
    for i, p in enumerate(load_progressions(a.csv)):
        progression_to_midi(p, Path(a.out) / f"{a.prefix}_{i:03d}.mid")


if __name__ == "__main__":
    main()
