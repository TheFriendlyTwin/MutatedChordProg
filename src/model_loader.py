"""Loads any of the four models; torch is only imported for neural models."""
import pickle
import config as C


def load_model(kind, path=None):
    if kind == "markov":
        return pickle.load(open(path or C.MODELS / "markov_model.pkl", "rb"))
    import torch
    from models import build, NeuralWrapper
    ck = torch.load(path or C.MODELS / f"{kind}.pt", map_location="cpu")
    net = build(kind, ck["V"], **ck["kwargs"])
    net.load_state_dict(ck["state"])
    return NeuralWrapper(net, ck["V"])
