# Chord progression generation: novelty, harmonic coherence and human preference

Four supervised models (Markov chain, GRU, LSTM, small Transformer) trained on Chordonomicon, compared on
perplexity, novelty and key-agnostic harmonic coherence. A constrained, GA-inspired **mutation** step
(no crossover, no RLHF) is then applied to the best model's output and evaluated with objective metrics and a blind listening study.

## Setup
```
pip install -r requirements.txt
```
Put the dataset at `data/raw/chordonomicon.csv` (columns `id`, `chords`). All commands run from `src/`.

## Pipeline
| Stage | Command | Output |
|---|---|---|
| 1.1-1.4 Data | `python data_preparation.py` | `data/processed/*` |
| 1.6 Thresholds (run before any model evaluation) | `python thresholds.py` | `data/processed/thresholds.json` |
| 2.1 Markov | `python train_markov.py` | `models/markov_model.pkl` |
| 2.2-2.3 Neural | `python train_neural.py --model gru` (also `lstm`, `transformer`) | `models/*.pt` |
| 2.4 Perplexity | `python perplexity.py` | `results/perplexity.csv` |
| 3.1 Generate | `python generate.py --model gru --n 200` (repeat per model) | `results/generations/{model}/raw.csv` |
| 3.2 Filter copies | `python filter_copies.py` | `filtered.csv`, `copy_rate_table.csv` |
| 3.3 Novelty | `python novelty_metrics.py` | `results/novelty_metrics.csv` |
| 3.4 Coherence | `python coherence_metrics.py` | `results/coherence_metrics.csv` |
| 3.5 Compare, choose best | `python evaluate_models.py` | `comparison_report.md`, `best_model.txt` |
| 4 Mutation experiment | `python mutation_experiment.py --control` | `results/mutations/*` |
| 4.5 Deltas + bootstrap CI | `python ../evaluation/analysis/mutation_analysis.py` | `mutation_deltas.csv` |
| 5.1-5.2 Study items | `python build_study_items.py`, then `python ../evaluation/listening_study/app.py` | `items.csv`, `ratings.csv`, `choices.csv` |
| 5.4-5.5 Analysis | `python ../evaluation/analysis/rating_statistics.py`, `correlations.py` | `statistics.csv`, `correlations.csv` |

## Fixed in advance (Week 1)
Sequence length (`SEQ_LEN`), threshold percentile (`THRESHOLD_PERCENTILE`), and the best-model rule (`evaluate_models.py`).
Mutation tolerances go in `results/mutations/tolerances.json` after a pilot run; do not change them after seeing the main results.

## Metric definitions
- Tonal distance: `delta = j + k` (circle-of-fifths steps between roots + new pitch classes in the target chord); simplified Lerdahl.
- Dissonance: sum over chord pitch-class pairs of interval-class weights (minor second 1.0, tritone 0.5, major second 0.25, others 0). Edit `IC_WEIGHTS` in `chord_utils.py`.
- Large-jump rate: share of transitions with `delta > tau`. `tau` and the dissonance threshold are percentiles of the real test data.
- Key consistency and cadence validity are deliberately **not** used.
