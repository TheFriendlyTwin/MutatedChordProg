"""GRU / LSTM / small Transformer language models over chord tokens.
Token ids 0..V-1 are chords; id V is BOS. Sequences have fixed length (no padding)."""
import torch
import torch.nn as nn

import config as C


class RNNLM(nn.Module):
    def __init__(self, V, kind="gru", emb=64, hidden=192, layers=2, dropout=0.2):
        super().__init__()
        self.V, self.kind = V, kind
        self.emb = nn.Embedding(V + 1, emb)
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(emb, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, V + 1)

    def forward(self, x):
        h, _ = self.rnn(self.drop(self.emb(x)))
        return self.out(self.drop(h))


class TransformerLM(nn.Module):
    def __init__(self, V, d_model=128, heads=4, layers=2, ff=256, dropout=0.1, max_len=64):
        super().__init__()
        self.V, self.kind = V, "transformer"
        self.emb = nn.Embedding(V + 1, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, V + 1)

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        return self.out(self.enc(h, mask=mask))


def build(kind, V, **kw):
    return TransformerLM(V, **kw) if kind == "transformer" else RNNLM(V, kind, **kw)


class NeuralWrapper:
    """Gives neural models the same next_probs(prefix) interface as MarkovChain.
    Probabilities are renormalised over chord tokens (BOS masked out)."""

    def __init__(self, net, V):
        self.net, self.V, self.kind = net.eval(), V, net.kind

    @torch.no_grad()
    def next_probs(self, prefix):
        x = torch.tensor([[self.V] + list(prefix)])
        logits = self.net(x)[0, -1, : self.V]
        return torch.softmax(logits, -1).numpy().astype("float64")
