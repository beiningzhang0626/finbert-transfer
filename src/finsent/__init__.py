"""FinBERT vs. BERT transfer experiments: Financial PhraseBank -> FiQA 2018 Task 1."""

import os

# Windows without developer mode cannot create symlinks in the Hugging Face cache; the fallback works, the warning is noise.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.1.0"

LABELS = ("negative", "neutral", "positive")
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
NUM_LABELS = len(LABELS)
