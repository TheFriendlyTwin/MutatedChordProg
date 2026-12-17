"""Stage 2.2-2.3: train GRU, LSTM or Transformer under a shared budget.
Usage: python train_neural.py --model gru|lstm|transformer"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

import config as C
from data_io import load_split, load_vocab
from models import build


def encode(progs, cid, V):
    arr = np.array([[V] + [cid[c] for c in p] for p in progs])
    return torch.tensor(arr)


def run_epoch(net, data, opt, bs, loss_fn, train):
    net.train(train)
    idx = torch.randperm(len(data)) if train else torch.arange(len(data))
    total, n = 0.0, 0
    for i in range(0, len(data), bs):
        b = data[idx[i:i + bs]]
        x, y = b[:, :-1], b[:, 1:]
        with torch.set_grad_enabled(train):
            loss = loss_fn(net(x).reshape(-1, net.V + 1), y.reshape(-1))
        if train:
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        total += loss.item() * y.numel(); n += y.numel()
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gru", "lstm", "transformer"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()

    torch.manual_seed(C.SEED)
    chords, cid = load_vocab(); V = len(chords)
    tr = encode(load_split("train"), cid, V); va = encode(load_split("val"), cid, V)
    kwargs = {} if a.model == "transformer" else {"hidden": 192, "layers": 2}
    net = build(a.model, V, **kwargs)
    print(a.model, "parameters:", sum(p.numel() for p in net.parameters()))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    loss_fn = nn.CrossEntropyLoss()
    best, log = 1e9, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        l_tr = run_epoch(net, tr, opt, a.bs, loss_fn, True)
        l_va = run_epoch(net, va, opt, a.bs, loss_fn, False)
        log.append((ep, l_tr, l_va))
        print(f"epoch {ep} train {l_tr:.3f} val {l_va:.3f} ({time.time()-t0:.0f}s)")
        if l_va < best:
            best = l_va
            torch.save({"state": net.state_dict(), "V": V, "kwargs": kwargs}, C.MODELS / f"{a.model}.pt")
    import pandas as pd
    pd.DataFrame(log, columns=["epoch", "train_loss", "val_loss"]).to_csv(C.RESULTS / f"train_log_{a.model}.csv", index=False)


if __name__ == "__main__":
    main()
