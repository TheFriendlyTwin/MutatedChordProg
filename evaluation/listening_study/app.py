"""Blinded, randomised listening study (Flask). Run: python app.py  then open http://localhost:5000
Rater sees items in a random order with no model names. Ratings -> ratings.csv, forced choices -> choices.csv.
Audio: MIDI files are played with a browser MIDI player (add html-midi-player) or convert to WAV/MP3 first."""
import csv
import random
import uuid
from pathlib import Path

import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for

HERE = Path(__file__).parent
app = Flask(__name__)
app.secret_key = "change-me"
DIMS = ["overall", "coherence", "interesting", "naturalness"]


def items():
    return pd.read_csv(HERE / "items.csv")


def append(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


@app.route("/")
def start():
    session["rater"] = uuid.uuid4().hex[:8]
    order = list(items()["item_id"]); random.shuffle(order)
    session["order"], session["i"] = order, 0
    return render_template("rate.html", item=None, total=len(order), dims=DIMS)


@app.route("/item", methods=["GET", "POST"])
def item():
    order, i = session["order"], session["i"]
    if request.method == "POST":
        row = {"rater_id": session["rater"], "item_id": order[i]}
        row.update({d: request.form.get(d) for d in DIMS})
        append(HERE / "ratings.csv", row)
        session["i"] = i = i + 1
    if i >= len(order):
        return redirect(url_for("choices"))
    r = items().set_index("item_id").loc[order[i]]
    return render_template("rate.html", item=r.name, audio=r["audio"], idx=i + 1, total=len(order), dims=DIMS)


@app.route("/choices", methods=["GET", "POST"])
def choices():
    df = items()
    pairs = sorted(df[df.pair_id.notna() & (df.condition == "pair_plain")].pair_id.unique())
    if request.method == "POST":
        for p in pairs:
            append(HERE / "choices.csv", {"rater_id": session["rater"], "pair_id": int(p), "choice": request.form.get(f"pair{int(p)}")})
        return "Thank you!"
    pairs_info = []
    for p in pairs:
        a, b = df[(df.pair_id == p) & (df.condition == "pair_plain")].iloc[0], df[(df.pair_id == p) & (df.condition == "pair_mutated")].iloc[0]
        flip = random.random() < 0.5
        x, y = (b, a) if flip else (a, b)
        pairs_info.append(dict(pair=int(p), A=x["audio"], B=y["audio"], A_is=x["condition"], B_is=y["condition"]))
    return render_template("rate.html", item=None, pairs=pairs_info, choices=True, dims=DIMS)


if __name__ == "__main__":
    app.run(debug=False)
