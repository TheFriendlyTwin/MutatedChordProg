"""Stage 5.1-5.2: choose listening-study items and render them with identical settings.
Items: 3 per model (plain), 3 matched plain/mutated pairs from the best model, 3 real test references,
plus one repeated item (attention check). Writes evaluation/listening_study/items.csv."""
import random
import pandas as pd

import config as C
from data_io import load_progressions, load_split
from render_audio import progression_to_midi

OUT = C.ROOT / "evaluation" / "listening_study"


def main(seed=C.SEED, per_model=3, n_pairs=3, n_real=3):
    rng = random.Random(seed)
    items = []
    for m in ["markov", "gru", "lstm", "transformer"]:
        p = C.RESULTS / "generations" / m / "filtered.csv"
        if p.exists():
            for prog in rng.sample(load_progressions(p), per_model):
                items.append(dict(model=m, condition="plain", pair_id="", progression=" ".join(prog)))
    mc = pd.read_csv(C.RESULTS / "mutations" / "mutation_comparison.csv").sample(n_pairs, random_state=seed)
    best = (C.RESULTS / "best_model.txt").read_text().strip()
    for k, r in enumerate(mc.itertuples()):
        items.append(dict(model=best, condition="pair_plain", pair_id=k, progression=r.original))
        items.append(dict(model=best, condition="pair_mutated", pair_id=k, progression=r.mutated))
    for prog in rng.sample(load_split("test"), n_real):
        items.append(dict(model="real", condition="reference", pair_id="", progression=" ".join(prog)))
    items.append(dict(items[0], condition="repeat_check"))
    df = pd.DataFrame(items)
    df.insert(0, "item_id", [f"item_{i:03d}" for i in range(len(df))])
    df["audio"] = df["item_id"] + ".mid"
    for r in df.itertuples():
        progression_to_midi(r.progression.split(), OUT / "static" / "audio" / r.audio)
    df.to_csv(OUT / "items.csv", index=False)
    print(len(df), "items written")


if __name__ == "__main__":
    main()
