"""Stage 2.2-2.3: train GRU, LSTM or Transformer under a shared budget.
Usage: python train_neural.py --model gru|lstm|transformer

Training recipe (identical for all three models so the comparison stays fair):
 - Adam, gradient clipping at 1.0
 - ReduceLROnPlateau: learning rate is halved whenever validation loss does not improve
 - early stopping after --patience epochs without improvement
 - the checkpoint with the best validation loss is saved (not the last epoch)
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C
from data_io import load_split, load_vocab
from models import build


def encode(progs, cid, V):
    arr = np.array([[V] + [cid[c] for c in p] for p in progs])
    return torch.tensor(arr)


def run_epoch(net, data, opt, bs, loss_fn, train, device):
    net.train(train)
    idx = torch.randperm(len(data)) if train else torch.arange(len(data))
    total, n = 0.0, 0
    for i in range(0, len(data), bs):
        b = data[idx[i:i + bs]].to(device)
        x, y = b[:, :-1], b[:, 1:]
        with torch.set_grad_enabled(train):
            loss = loss_fn(net(x).reshape(-1, net.V + 1), y.reshape(-1))
        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        total += loss.item() * y.numel()
        n += y.numel()
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gru", "lstm", "transformer"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=2, help="epochs without val improvement before stopping")
    ap.add_argument("--max_train", type=int, default=None,
                    help="optional cap on training windows (random subset, fixed seed)")
    ap.add_argument("--tag", default="",
                    help="suffix for output files, e.g. --tag _v2 saves gru_v2.pt and keeps the existing gru.pt")
    a = ap.parse_args()

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    chords, cid = load_vocab()
    V = len(chords)
    tr_progs = load_split("train")
    if a.max_train and len(tr_progs) > a.max_train:
        rng = np.random.default_rng(C.SEED)
        keep = rng.choice(len(tr_progs), a.max_train, replace=False)
        tr_progs = [tr_progs[i] for i in sorted(keep)]
    tr = encode(tr_progs, cid, V)
    va = encode(load_split("val"), cid, V)
    print(f"vocab {V} | train windows {len(tr)} | val windows {len(va)}")

    kwargs = {} if a.model == "transformer" else {"hidden": 192, "layers": 2}
    net = build(a.model, V, **kwargs).to(device)
    print(a.model, "parameters:", sum(p.numel() for p in net.parameters()))

    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=0)
    loss_fn = nn.CrossEntropyLoss()

    ckpt_path = C.MODELS / f"{a.model}{a.tag}.pt"
    log_path = C.RESULTS / f"train_log_{a.model}{a.tag}.csv"
    if ckpt_path.exists():
        print(f"WARNING: {ckpt_path.name} exists and will be overwritten by this run's first epoch. "
              f"Back it up or use --tag.")
    C.MODELS.mkdir(parents=True, exist_ok=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)

    best, bad, log = float("inf"), 0, []
    try:
        for ep in range(1, a.epochs + 1):
            t0 = time.time()
            l_tr = run_epoch(net, tr, opt, a.bs, loss_fn, True, device)
            l_va = run_epoch(net, va, opt, a.bs, loss_fn, False, device)
            lr_now = opt.param_groups[0]["lr"]
            log.append((ep, l_tr, l_va, lr_now))
            print(f"epoch {ep} train {l_tr:.3f} val {l_va:.3f} lr {lr_now:.1e} ({time.time()-t0:.0f}s)", flush=True)
            sched.step(l_va)
            if l_va < best:
                best, bad = l_va, 0
                state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                torch.save({"state": state, "V": V, "kwargs": kwargs}, ckpt_path)
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"early stop: no validation improvement for {a.patience} epochs")
                    break
    except KeyboardInterrupt:
        print("interrupted: keeping the best checkpoint saved so far")
    finally:
        if log:
            pd.DataFrame(log, columns=["epoch", "train_loss", "val_loss", "lr"]).to_csv(log_path, index=False)
    print(f"best val loss {best:.4f} (perplexity {np.exp(best):.2f}) -> {ckpt_path.name}")


if __name__ == "__main__":
    main()
