"""Constrained fitness for selecting mutants: F = novelty - l1 * large_jump_rate - l2 * dissonant_chord_rate."""
import config as C
from novelty_metrics import novel_ngram_rate_single


def fitness(prog, scorer, train_ngrams, l1=C.LAMBDA_JUMP, l2=C.LAMBDA_DISS):
    s = scorer.score(prog)
    nov = novel_ngram_rate_single(prog, train_ngrams)
    return nov - l1 * s["large_jump_rate"] - l2 * s["dissonant_chord_rate"], nov, s
