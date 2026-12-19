from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "chordonomicon.csv"
PROC = ROOT / "data" / "processed"
TOK = PROC / "tokenised"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
AUDIO = ROOT / "data" / "audio"

SEQ_LEN = 8
STRIDE = 4
MIN_CHORD_COUNT = 50          # minimum frequency in the TRAINING split to enter the vocabulary
MAX_WINDOWS = {"train": 300_000, "val": 30_000, "test": 30_000}  # e.g. {"train": 300_000, "val": 20_000, "test": 20_000}
VOCAB_VERSION = "1.0.0"
SPLIT = (0.8, 0.1, 0.1)
SEED = 42
NGRAM = 4

TEMPERATURE = 1.0
TOP_P = 0.95
N_GENERATE = 200
N_MUTATION_BATCH = 100
N_MUTANTS = 5

THRESHOLD_PERCENTILE = 90
LAMBDA_JUMP = 1.0
LAMBDA_DISS = 1.0

for p in (TOK, MODELS, RESULTS, AUDIO):
    p.mkdir(parents=True, exist_ok=True)
