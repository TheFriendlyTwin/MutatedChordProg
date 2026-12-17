"""Stage 3.5: merge perplexity, novelty and coherence tables; pick the best model with a rule fixed in advance.
Rule: mean rank over (novel_4gram_rate high, large_jump_rate low, dissonant_chord_rate low); ties -> lower perplexity."""
import pandas as pd
import config as C


def main():
    nov = pd.read_csv(C.RESULTS / "novelty_metrics.csv").set_index("source")
    coh = pd.read_csv(C.RESULTS / "coherence_metrics.csv").set_index("source")
    ppl = pd.read_csv(C.RESULTS / "perplexity.csv").set_index("model") if (C.RESULTS / "perplexity.csv").exists() else None
    tab = nov.join(coh, how="outer")
    if ppl is not None:
        tab = tab.join(ppl[["perplexity", "next_chord_accuracy"]], how="left")
    tab.to_csv(C.RESULTS / "model_comparison.csv")
    models = tab.drop(index="real_test", errors="ignore")
    rank = (models["novel_4gram_rate"].rank(ascending=False) + models["large_jump_rate"].rank()
            + models["dissonant_chord_rate"].rank()) / 3
    models = models.assign(balance_rank=rank).sort_values(["balance_rank", "perplexity"] if ppl is not None else ["balance_rank"])
    best = models.index[0]
    cols = [c for c in ["perplexity", "novel_4gram_rate", "nn_edit_distance_mean", "CHE_pooled", "ctd_mean",
                        "large_jump_rate", "dissonant_chord_rate", "balance_rank"] if c in models]
    with open(C.RESULTS / "comparison_report.md", "w") as f:
        f.write("# Model comparison\n\n" + "```\n" + pd.concat([models[cols], tab.loc[["real_test"], [c for c in cols if c in tab]]]).round(3).to_string() + "\n```" + "\n\n")
        f.write(f"Best model by pre-defined balance rule: **{best}**\n")
    (C.RESULTS / "best_model.txt").write_text(best)
    print("best model:", best)


if __name__ == "__main__":
    main()
