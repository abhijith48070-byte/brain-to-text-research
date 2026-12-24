"""Decode one recorded trial and preview an email draft from its text."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from email_pipeline import LocalDrafter, process
from phoneme_roundtrip import (decode_features, decoder_config, load_system)
from project_utils import session_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("weights/bit-init.safetensors"))
    parser.add_argument("--adapter", type=Path, default=Path("results/bit/adapter.pt"))
    parser.add_argument("--refined", type=Path, default=Path("results/refined_resume/variant0.pt"))
    parser.add_argument("--search", type=Path, default=Path("results/refined_resume/decoder_search.json"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model, checkpoint = load_system(args.base, args.adapter, args.refined)
    config, counts = decoder_config(args.search)
    sid = session_id(args.data)
    if sid not in checkpoint["session_stats"]:
        raise ValueError("No training-only normalization for " + sid)
    recording = loadmat(args.data, variable_names=["sentenceFeatures", "binSize"])
    if int(recording["binSize"].item()) != 10:
        raise ValueError("Expected neural features sampled at 10 ms")
    trials = recording["sentenceFeatures"].ravel()
    if not 0 <= args.trial < len(trials):
        raise ValueError("Trial index outside the recording")
    raw = np.asarray(trials[args.trial], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 512 or not np.isfinite(raw).all():
        raise ValueError("Invalid neural feature matrix")
    length = len(raw) // 2
    x = raw[:2 * length].reshape(length, 2, 512).mean(axis=1)
    stats = checkpoint["session_stats"][sid]
    x = (x - stats["mean"].numpy()) / stats["std"].numpy()
    decoded = decode_features(model, x, "", checkpoint, config, counts)
    result = process(decoded, LocalDrafter(args.draft_model) if args.draft_model else None)
    result["source"] = "Recorded neural trial decoded offline"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
