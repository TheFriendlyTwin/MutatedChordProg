"""Stage 1.0: obtain and validate the Chordonomicon dataset.

Downloads the dataset from Hugging Face (ailsntua/Chordonomicon) and saves it as
data/raw/chordonomicon.csv, which data_preparation.py reads. It then checks the columns and the chord
format and writes data/raw/dataset_summary.json.

Usage (from src/):
    pip install huggingface_hub pandas          # `datasets` is used as a fallback
    python load_chordonomicon.py                # download + validate
    python load_chordonomicon.py --path my.csv  # use a CSV you already downloaded
    python load_chordonomicon.py --force        # re-download even if the file exists
    python load_chordonomicon.py --hf-file NAME.csv   # pick a specific CSV in the repo
"""
import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ID = "ailsntua/Chordonomicon"
REQUIRED = {"id", "chords"}
KNOWN_COLUMNS = ["id", "chords", "release_date", "genres", "decade", "rock_genre", "artist_id",
                 "main_genre", "spotify_song_id", "spotify_artist_id"]
TAG_RE = re.compile(r"<[^>]+>")


def project_root():
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "src" else here


def download_from_hf(dest, hf_file=None):
    """Download the dataset CSV to dest. Tries huggingface_hub first, then the `datasets` library."""
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        files = [f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.lower().endswith(".csv")]
        if hf_file:
            files = [hf_file]
        if not files:
            raise RuntimeError("no CSV file found in the repository")
        files.sort(key=lambda f: ("chordonomicon" not in f.lower(), f))
        if len(files) > 1:
            print("CSV files in repo:", files, "-> using", files[0], "(override with --hf-file)")
        local = hf_hub_download(REPO_ID, files[0], repo_type="dataset")
        shutil.copy(local, dest)
        return f"huggingface_hub:{files[0]}"
    except ImportError:
        print("huggingface_hub not installed, trying `datasets`...")
    except Exception as e:
        print("huggingface_hub download failed:", repr(e), "- trying `datasets`...")
    try:
        from datasets import load_dataset
        ds = load_dataset(REPO_ID)
        split = "train" if "train" in ds else list(ds.keys())[0]
        ds[split].to_pandas().to_csv(dest, index=False)
        return f"datasets:{split}"
    except Exception as e:
        sys.exit(
            "Could not download the dataset automatically (" + repr(e) + ").\n"
            "Download the CSV manually from https://huggingface.co/datasets/" + REPO_ID +
            " and run: python load_chordonomicon.py --path <file.csv>")


def validate(path):
    """Load the CSV, check structure and chord format, return a summary dict."""
    df = pd.read_csv(path, low_memory=False)
    missing = REQUIRED - set(df.columns)
    if missing:
        sys.exit(f"Missing required column(s) {sorted(missing)}. Found columns: {list(df.columns)}")

    n_raw = len(df)
    df = df.dropna(subset=["chords"])
    df = df[df["chords"].astype(str).str.strip() != ""]
    toks = df["chords"].astype(str).map(lambda s: [t for t in TAG_RE.sub(" ", s).split()])
    n_chords = toks.map(len)
    has_parts = df["chords"].astype(str).str.contains("<", regex=False)

    sample = [t for ts in toks.head(2000) for t in ts]
    parseable = None
    try:  # uses the project's own parser if available
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from chord_utils import split_chord
        parseable = sum(split_chord(t) is not None for t in sample) / max(len(sample), 1)
    except Exception:
        pass

    summary = {
        "file": str(path),
        "rows_in_file": int(n_raw),
        "rows_with_chords": int(len(df)),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "columns": list(df.columns),
        "unexpected_columns": [c for c in df.columns if c not in KNOWN_COLUMNS],
        "chords_per_song": {"mean": float(n_chords.mean()), "median": float(n_chords.median()),
                            "min": int(n_chords.min()), "max": int(n_chords.max())},
        "songs_with_section_tags": int(has_parts.sum()),
        "unique_chord_tokens": len({t for ts in toks for t in ts}),
        "parseable_chord_share_first_2000_songs": parseable,
        "top_chords": Counter(t for ts in toks.head(20000) for t in ts).most_common(10),
    }
    if "main_genre" in df:
        summary["main_genre_counts"] = df["main_genre"].value_counts().head(12).to_dict()
    if "decade" in df:
        summary["decade_counts"] = {str(k): int(v) for k, v in df["decade"].value_counts().sort_index().items()}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", help="use an existing local CSV instead of downloading")
    ap.add_argument("--out", help="output CSV (default: <project>/data/raw/chordonomicon.csv)")
    ap.add_argument("--force", action="store_true", help="re-download even if the output file exists")
    ap.add_argument("--hf-file", help="name of a specific CSV file in the Hugging Face repository")
    a = ap.parse_args()

    out = Path(a.out) if a.out else project_root() / "data" / "raw" / "chordonomicon.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.path:
        src = Path(a.path)
        if not src.exists():
            sys.exit(f"File not found: {src}")
        if src.resolve() != out.resolve():
            shutil.copy(src, out)
        source = f"local:{src}"
    elif out.exists() and not a.force:
        source = "existing file (use --force to re-download)"
    else:
        print("Downloading", REPO_ID, "...")
        source = download_from_hf(out, a.hf_file)

    summary = validate(out)
    summary["source"] = source
    (out.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=1))

    print(f"Saved: {out}")
    print(f"Rows with chords: {summary['rows_with_chords']:,} | mean chords/song: {summary['chords_per_song']['mean']:.1f}")
    print(f"Songs with section tags: {summary['songs_with_section_tags']:,} | unique chord tokens: {summary['unique_chord_tokens']:,}")
    if summary["duplicate_ids"]:
        print("WARNING: duplicate ids found:", summary["duplicate_ids"])
    p = summary["parseable_chord_share_first_2000_songs"]
    if p is not None:
        print(f"Chord tokens understood by chord_utils parser (first 2000 songs): {p:.1%}")
        if p < 0.95:
            print("WARNING: many chord tokens are not parsed; inspect them before running data_preparation.py")
    print("Next step: python data_preparation.py")


if __name__ == "__main__":
    main()
