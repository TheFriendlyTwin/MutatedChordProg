"""Stage 5.4: Friedman + Wilcoxon (Holm) across models; plain vs mutated; forced choice; rater agreement.
Inputs: evaluation/listening_study/{items,ratings,choices}.csv   Output: results/statistics.csv"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "evaluation" / "listening_study"
DIMS = ["overall", "coherence", "interesting", "naturalness"]


def kendalls_w(mat):
    """mat: raters x items."""
    m, n = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    R = ranks.sum(0)
    return 12 * ((R - R.mean()) ** 2).sum() / (m ** 2 * (n ** 3 - n))


def main():
    items = pd.read_csv(STUDY / "items.csv")
    r = pd.read_csv(STUDY / "ratings.csv").merge(items[["item_id", "model", "condition"]], on="item_id")
    dims = [d for d in DIMS if d in r and r[d].notna().any()]
    rows = []
    plain = r[r.condition == "plain"]
    for d in dims:
        piv = plain.groupby(["rater_id", "model"])[d].mean().unstack().dropna()
        if piv.shape[0] >= 3 and piv.shape[1] >= 3:
            chi, p = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
            rows.append(dict(analysis=f"friedman_{d}", n=len(piv), statistic=chi, p=p))
            pairs = list(itertools.combinations(piv.columns, 2))
            raw = [stats.wilcoxon(piv[a], piv[b]).pvalue if (piv[a] != piv[b]).any() else 1.0 for a, b in pairs]
            adj = multipletests(raw, method="holm")[1]
            for (a, b), pr, pa in zip(pairs, raw, adj):
                rows.append(dict(analysis=f"wilcoxon_{d}_{a}_vs_{b}", n=len(piv), statistic=np.nan, p=pr, p_holm=pa))
        med = plain.groupby("model")[d].agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
        for m, (md, q1, q3) in med.iterrows():
            rows.append(dict(analysis=f"median_iqr_{d}_{m}", n=int((plain.model == m).sum()), statistic=md, p=np.nan, q1=q1, q3=q3))
        pp = r[r.condition.isin(["pair_plain", "pair_mutated"])].groupby(["rater_id", "condition"])[d].mean().unstack().dropna()
        if len(pp) >= 5 and (pp.pair_plain != pp.pair_mutated).any():
            res = stats.wilcoxon(pp.pair_plain, pp.pair_mutated)
            rows.append(dict(analysis=f"plain_vs_mutated_{d}", n=len(pp), statistic=res.statistic, p=res.pvalue,
                             median_diff=float((pp.pair_mutated - pp.pair_plain).median())))
    ch = STUDY / "choices.csv"
    if ch.exists():
        c = pd.read_csv(ch)
        k, n = int((c.choice == "pair_mutated").sum()), len(c)
        rows.append(dict(analysis="forced_choice_mutated_share", n=n, statistic=k / n, p=stats.binomtest(k, n, 0.5).pvalue))
    for d in dims:
        mat = r[r.condition == "plain"].pivot_table(index="rater_id", columns="item_id", values=d).dropna(axis=1)
        if mat.shape[0] >= 2 and mat.shape[1] >= 3:
            rows.append(dict(analysis=f"kendalls_W_{d}", n=mat.shape[0], statistic=kendalls_w(mat.values), p=np.nan))
    chk = items[items.condition == "repeat_check"]
    if len(chk):
        base_id, rep_id = items.item_id.iloc[0], chk.item_id.iloc[0]
        wide = r[r.item_id.isin([base_id, rep_id])].pivot_table(index="rater_id", columns="item_id", values="overall")
        if {base_id, rep_id} <= set(wide.columns):
            rows.append(dict(analysis="repeat_check_mean_abs_diff_overall", n=len(wide), p=np.nan,
                             statistic=float((wide[base_id] - wide[rep_id]).abs().mean())))
    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "statistics.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
