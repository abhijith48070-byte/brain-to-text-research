"""Small text and scoring helpers shared by the active prototype."""
from pathlib import Path
import re

import numpy as np


def normalize_text(text):
    text = str(text).lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub("[^a-z ']", " ", text).split())


def session_id(path):
    return Path(path).name.split("_")[0]


def matlab_string(value):
    while isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size else ""
    return str(value)


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, row[j] + 1,
                               row[j - 1] + (x != y)))
        row = current
    return row[-1]


def metrics(references, predictions):
    word_total = sum(len(text.split()) for text in references)
    char_total = sum(len(text) for text in references)
    return {
        "word_error_rate": sum(edit(a.split(), b.split())
                                for a, b in zip(references, predictions)) / max(1, word_total),
        "character_error_rate": sum(edit(a, b)
                                     for a, b in zip(references, predictions)) / max(1, char_total),
    }
