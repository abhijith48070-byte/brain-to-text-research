"""Decode one public recording trial without reading its transcript."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat
import torch

from bit_transfer import apply_adapter, load_adapter, pack
from general_decoder import session_id
from phoneme_decoder import build_trie, pronunciations
from refine_decode import blend, decode_rows, lm_score, predictions
from refine_neural import apply, cache, finish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "adapter", "refined", "search", "selection", "model", "data"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--second-model", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model, ck = load_adapter(args.base, args.adapter)
    apply_adapter(model, ck)
    apply(model, args.refined)
    sid = session_id(args.data)
    stats = ck["session_stats"][sid]
    d = loadmat(args.data, variable_names=["sentenceFeatures", "binSize"])
    if int(d["binSize"].item()) != 10:
        raise ValueError("Expected 10 ms bins")
    raw = np.asarray(d["sentenceFeatures"].ravel()[args.trial], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 512 or not np.isfinite(raw).all():
        raise ValueError("Invalid neural features")
    n = len(raw) // 2
    raw = raw[:2*n].reshape(n, 2, 512).mean(1)
    x = (raw - stats["mean"].numpy()) / stats["std"].numpy()
    with torch.no_grad():
        encoded = cache(model, [(x, "", 0, [])], 1)
        x, mask, times, lengths, _, _ = pack(encoded)
        logp = finish(model, x, mask, times)[:int(lengths[0]), 0]
    search = json.loads(args.search.read_text())
    selection = json.loads(args.selection.read_text())
    data = {"rows": [{"logp": logp, "session": sid, "reference": ""}],
            "words": ck["words"], "pairs": ck["pairs"]}
    rows = decode_rows(data, build_trie(pronunciations()), selection["decode"],
                       search["vocab"], search["counts"])
    with TemporaryDirectory() as tmp:
        source, dest = Path(tmp)/"candidates.json", Path(tmp)/"scored.json"
        source.write_text(json.dumps({"rows": rows, "config": selection["decode"]}))
        lm_score(argparse.Namespace(candidates=source, model=args.model, out=dest, batch_size=8))
        if selection.get("second_model_weight", 0):
            if args.second_model is None:
                raise ValueError("This selection requires --second-model")
            second, mixed = Path(tmp)/"second.json", Path(tmp)/"mixed.json"
            lm_score(argparse.Namespace(candidates=source, model=args.second_model, out=second, batch_size=4))
            blend(argparse.Namespace(first=dest, second=second, out=mixed,
                                     weight=selection["second_model_weight"]))
            dest = mixed
        scored = json.loads(dest.read_text())["rows"]
    chosen = selection["selected"]
    print(predictions(scored, chosen["alpha"], chosen["bonus"], chosen.get("method", "map"),
                      chosen.get("temperature", 1.))[0])


if __name__ == "__main__":
    main()
