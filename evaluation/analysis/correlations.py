"""Stage 5.5: Spearman correlation between objective item metrics and mean listener ratings."""
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from coherence_metrics import load_scorer  # noqa: E402
from filter_copies import train_sets  # noqa: E402
from novelty_metrics import novel_ngram_rate_single  # noqa: E402

STUDY = ROOT / "evaluation" / "listening_study"
PAIRS = {"overall": ["ctd_mean", "large_jump_rate", "dissonant_chord_rate", "transition_plausibility"],
         "coherence": ["ctd_mean", "large_jump_rate", "dissonant_chord_rate", "mean_excess_distance"],
         "interesting": ["novel_4gram_rate", "ctd_mean", "repetition_rate"]}


def main():
    items = pd.read_csv(STUDY / "items.csv")
    r = pd.read_csv(STUDY / "ratings.csv").groupby("item_id")[[d for d in PAIRS]].mean()
    _, grams = train_sets()
    sc = load_scorer()
    feats = []
    for it in items.itertuples():
        p = it.progression.split()
        feats.append({"item_id": it.item_id, **sc.score(p), "novel_4gram_rate": novel_ngram_rate_single(p, grams)})
    df = pd.DataFrame(feats).merge(r, on="item_id")
    rows = []
    for dim, metrics in PAIRS.items():
        for m in metrics:
            rho, p = stats.spearmanr(df[m], df[dim])
            rows.append(dict(rating=dim, metric=m, spearman_rho=rho, p=p, n=len(df)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "correlations.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
