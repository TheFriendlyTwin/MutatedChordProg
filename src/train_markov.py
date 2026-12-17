"""Stage 2.1: first-order Markov chain with Laplace smoothing."""
import pickle
import config as C
from data_io import load_transitions
from markov import MarkovChain


def main():
    counts, start = load_transitions()
    m = MarkovChain(counts, start)
    pickle.dump(m, open(C.MODELS / "markov_model.pkl", "wb"))
    print("saved Markov model, vocab", m.V)


if __name__ == "__main__":
    main()
