import numpy as np


class MarkovChain:
    kind = "markov"

    def __init__(self, counts, start, alpha=1.0):
        self.alpha = alpha
        self.T = (counts + alpha) / (counts + alpha).sum(1, keepdims=True)
        self.S = (start + alpha) / (start + alpha).sum()
        self.V = len(start)

    def next_probs(self, prefix):
        return self.S if len(prefix) == 0 else self.T[prefix[-1]]
