"""Prototype text -> phonemes -> synthetic neural features -> BIT decoder loop.

Synthetic features are bootstrap samples of real, training-only, normalized neural
feature patches assigned pseudo-labels by the same adapted BIT/CTC model.
They are not recorded neural activity or a learned neural signal generator.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from bit_transfer import apply_adapter, load_adapter, pack
from project_utils import metrics
from phoneme_lexicon import BOUND, BLANK, PHONES, build_trie, encode, pronunciations
from refine_neural import apply, cache, finish, load_rows
from tuned_lexicon import tuned_decode

TRAIN = [
    Path("data/t15.2024.03.03_imagined_50words.mat"),
    Path("data/t15.2024.12.15_imagined_125kwords.mat"),
    Path("data/t15.2025.01.05_imagined_125kwords.mat"),
]
BASE = Path("weights/bit-init.safetensors")
ADAPTER = Path("results/bit/adapter.pt")
REFINED = Path("results/refined_resume/variant0.pt")
SEARCH = Path("results/refined_resume/decoder_search.json")


def viterbi_targets(logp, target, blank=BLANK):
    """Best CTC alignment to a known target. Returns a target index per time step."""
    extended = [blank]
    for token in target:
        extended.extend((int(token), blank))
    tmax, nstates = logp.shape[0], len(extended)
    if tmax == 0 or len(target) == 0:
        return None
    neg = -1e30
    prev = np.full(nstates, neg, dtype=np.float64)
    back = np.full((tmax, nstates), -1, dtype=np.int32)
    prev[0] = float(logp[0, blank])
    prev[1] = float(logp[0, extended[1]])
    for t in range(1, tmax):
        current = np.full(nstates, neg, dtype=np.float64)
        for s in range(nstates):
            candidates = [(prev[s], s)]
            if s >= 1:
                candidates.append((prev[s-1], s-1))
            if s >= 2 and extended[s] != blank and extended[s] != extended[s-2]:
                candidates.append((prev[s-2], s-2))
            value, origin = max(candidates)
            current[s] = value + float(logp[t, extended[s]])
            back[t, s] = origin
        prev = current
    state = nstates-1 if prev[-1] >= prev[-2] else nstates-2
    states = [state]
    for t in range(tmax-1, 0, -1):
        state = int(back[t, state])
        states.append(state)
    states.reverse()
    return [None if s % 2 == 0 else (s-1)//2 for s in states]


def load_system(base=BASE, adapter=ADAPTER, refined=REFINED):
    model, ck = load_adapter(base, adapter)
    apply_adapter(model, ck)
    apply(model, refined)
    model.eval()
    return model, ck


@torch.no_grad()
def build_catalog(model, ck, data_paths=TRAIN, batch_size=8):
    fit, _ = load_rows(data_paths, ck, "train")
    cached = cache(model, fit, 4)
    patches = defaultdict(list)
    durations = defaultdict(list)
    contexts = defaultdict(list)
    skipped = 0
    for start in range(0, len(cached), batch_size):
        rows = cached[start:start+batch_size]
        x, mask, times, lengths, _, _ = pack(rows)
        logp = finish(model, x, mask, times).transpose(0, 1).cpu().numpy()
        for j, (cacherow, rawrow) in enumerate(zip(rows, fit[start:start+batch_size])):
            aligned = viterbi_targets(logp[j, :int(lengths[j])], rawrow[3])
            if aligned is None:
                skipped += 1
                continue
            raw, _, _, target = rawrow
            trial_patches = []
            for k in range(len(aligned)):
                a, b = k*5, min((k+1)*5, len(raw))
                if a >= b:
                    trial_patches.append(None)
                else:
                    trial_patches.append(raw[a:b].mean(axis=0))
            token_frames = defaultdict(list)
            for frame, token_index in enumerate(aligned):
                if token_index is not None and token_index < len(target):
                    token_frames[token_index].append(frame)
            for token_index, token in enumerate(target):
                frames = token_frames[token_index]
                vectors = [trial_patches[k] for k in frames
                           if k < len(trial_patches) and trial_patches[k] is not None]
                if not vectors:
                    continue
                patches[int(token)].extend(vectors)
                previous = str(int(target[token_index-1])) if token_index else "^"
                following = str(int(target[token_index+1])) if token_index+1 < len(target) else "$"
                contexts[previous+"|"+str(int(token))+"|"+following].extend(vectors)
                # CTC duration in 100 ms output patches.
                durations[int(token)].append(len(vectors))
    if not patches:
        raise RuntimeError("No phoneme alignments were collected")
    summary = {}
    for token in sorted(patches):
        arr = np.asarray(patches[token], dtype=np.float32)
        summary[str(token)] = {"symbol": "BOUNDARY" if token == BOUND else PHONES[token],
                               "patches": len(arr), "trials": len(durations[token]),
                               "median_duration_patches": float(np.median(durations[token]))}
    return {"patches": {k: np.asarray(v, dtype=np.float32) for k, v in patches.items()},
            "durations": {k: np.asarray(v, dtype=np.int32) for k, v in durations.items()},
            "contexts": {k: np.asarray(v, dtype=np.float32) for k, v in contexts.items()},
            "summary": summary, "training_trials": len(fit), "skipped": skipped,
            "alignment": "Viterbi pseudo-alignment from this adapted BIT/CTC model"}


def save_catalog(catalog, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"patches": {k: torch.from_numpy(v) for k, v in catalog["patches"].items()},
                "durations": {k: torch.from_numpy(v) for k, v in catalog["durations"].items()},
                "contexts": {k: torch.from_numpy(v) for k, v in catalog["contexts"].items()}},
               out/"catalog.pt")
    metadata = {k: v for k, v in catalog.items()
                if k not in ("patches", "durations", "contexts")}
    (out/"catalog.json").write_text(json.dumps(metadata, indent=2)+"\n")


def read_catalog(path):
    weights = torch.load(path/"catalog.pt", map_location="cpu", weights_only=True)
    weights = {group: {(int(k) if group != "contexts" else k): v.numpy()
                       for k, v in entries.items()} for group, entries in weights.items()}
    meta = json.loads((path/"catalog.json").read_text())
    return {**weights, **meta}


def phone_sequence(text, pron):
    normalized = " ".join(text.lower().split())
    y = encode(normalized, pron)
    if y is None:
        unknown = [w for w in normalized.split() if w not in pron]
        raise ValueError("No CMU pronunciation for: "+", ".join(unknown))
    return normalized, y


def synthesize(text, catalog, pron, seed=42, noise=0.10, shuffle=False):
    text, phones = phone_sequence(text, pron)
    available = set(int(k) for k in catalog["patches"])
    missing = sorted(set(phones)-available)
    if missing:
        names = ["BOUNDARY" if p == BOUND else PHONES[p] for p in missing]
        raise ValueError("No training prototypes for: "+", ".join(names))
    rng = np.random.default_rng(seed)
    sequence = phones[:]
    if shuffle:
        spans, current = [], []
        for phone in sequence:
            if phone == BOUND:
                spans.append(current)
                current = []
            else:
                current.append(phone)
        spans.append(current)
        sequence = []
        for i, word in enumerate(spans):
            rng.shuffle(word)
            sequence.extend(word)
            if i < len(spans)-1:
                sequence.append(BOUND)
    features = []
    for index, token in enumerate(sequence):
        previous = str(int(sequence[index-1])) if index else "^"
        following = str(int(sequence[index+1])) if index+1 < len(sequence) else "$"
        contextual = catalog.get("contexts", {}).get(
            previous+"|"+str(int(token))+"|"+following)
        pool = contextual if contextual is not None and len(contextual) >= 2 else catalog["patches"][int(token)]
        durs = catalog["durations"][int(token)]
        duration = max(1, int(rng.choice(durs)))
        selected = pool[rng.integers(0, len(pool), size=duration)].copy()
        if noise:
            scale = np.maximum(pool.std(axis=0), 0.02) * noise
            selected += rng.normal(0, scale, size=selected.shape).astype(np.float32)
        # One learned/model-aligned patch covers five 20 ms bins.
        features.extend(np.repeat(selected, 5, axis=0))
    return text, np.asarray(features, dtype=np.float32), sequence


def decoder_config(search_path=SEARCH):
    d = json.loads(search_path.read_text())
    config = dict(d["selected"])
    return config, d["counts"]


@torch.no_grad()
def decode_features(model, x, text, ck, config, counts):
    # Training rows and catalogue prototypes already use training-only normalization.
    normalized = x
    rows = [(normalized, text, 0, [])]
    encoded = cache(model, rows, 1)
    h, mask, times, lengths, _, _ = pack(encoded)
    logp = finish(model, h, mask, times)[:int(lengths[0]), 0].cpu().numpy()
    pron = pronunciations()
    trie = build_trie(pron)
    candidates = tuned_decode(logp, trie, ck["words"], ck["pairs"],
                              beam_size=config["beam"], top_k=config["top_k"], nbest=1,
                              prior_weight=config["prior"], word_bonus=config["bonus"],
                              counts=counts, trigram_weight=config.get("trigram", 0.))
    return candidates


def evaluate_roundtrip(model, ck, catalog, paths, config, counts, session, limit=0):
    _, rows = load_rows([p for p in paths if p.name.startswith(session+"_")], ck, "train")
    if limit:
        rows = rows[:limit]
    refs, real, synthetic, shuffled = [], [], [], []
    pron = pronunciations()
    for i, row in enumerate(rows):
        x, text, _, _ = row
        real.append(decode_features(model, x, text, ck, config, counts))
        normalized, generated, _ = synthesize(text, catalog, pron, seed=1000+i)
        synthetic.append(decode_features(model, generated, normalized, ck, config, counts))
        _, wrong, _ = synthesize(text, catalog, pron, seed=2000+i, shuffle=True)
        shuffled.append(decode_features(model, wrong, normalized, ck, config, counts))
        refs.append(text)
        if i % 10 == 0:
            print("Round-tripped", i+1, "/", len(rows), flush=True)
    return refs, real, synthetic, shuffled


def exact_rate(refs, preds):
    return sum(a == b for a, b in zip(refs, preds)) / max(1, len(refs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", default="I am ready")
    p.add_argument("--out", type=Path, default=Path("results/roundtrip"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=.10)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--adapter", type=Path, default=ADAPTER)
    p.add_argument("--refined", type=Path, default=REFINED)
    p.add_argument("--search", type=Path, default=SEARCH)
    p.add_argument("--data", type=Path, nargs="+", default=TRAIN)
    p.add_argument("--session", default="t15.2024.03.03")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model, ck = load_system(args.base, args.adapter, args.refined)
    catalog_path = args.out
    if not (catalog_path/"catalog.pt").exists():
        catalog = build_catalog(model, ck)
        save_catalog(catalog, catalog_path)
    catalog = read_catalog(catalog_path)
    cfg, counts = decoder_config(args.search)
    pron = pronunciations()
    if args.evaluate:
        refs, real, synth, shuffled = evaluate_roundtrip(model, ck, catalog, args.data, cfg,
                                                          counts, args.session, args.limit)
        report = {"scope": "Synthetic validation round trip, one T15 session",
                  "roundtrip": "Text -> CMU phonemes -> bootstrapped neural-feature patches -> same BIT decoder",
                  "catalog_training_trials": catalog["training_trials"],
                  "phoneme_types_with_prototypes": len(catalog["patches"]),
                  "decoder": "Refined BIT plus phoneme lexicon beam",
                  "validation_trials": len(refs),
                  "real_recording": {"word_error_rate": metrics(refs, real)["word_error_rate"],
                                     "exact_sentence_rate": exact_rate(refs, real)},
                  "synthetic_roundtrip": {"word_error_rate": metrics(refs, synth)["word_error_rate"],
                                          "exact_sentence_rate": exact_rate(refs, synth)},
                  "shuffled_phone_order": {"word_error_rate": metrics(refs, shuffled)["word_error_rate"],
                                           "exact_sentence_rate": exact_rate(refs, shuffled)},
                  "caveat": "CTC alignment and prototype generation use the same adapted decoder. This is a model-cycle test, not evidence of natural brain activity generation or thought decoding.",
                  "examples": [{"input_text": a, "real_signal_decode": b,
                                "synthetic_feature_decode": c, "shuffled_phone_decode": d}
                               for a,b,c,d in list(zip(refs,real,synth,shuffled))[:12]]}
        (args.out/"roundtrip.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2))
    else:
        text, features, phones = synthesize(args.text, catalog, pron, args.seed, args.noise)
        prediction = decode_features(model, features, text, ck, cfg, counts)
        result = {"input_text": text, "input_phonemes": phones,
                  "synthetic_feature_shape": list(features.shape),
                  "decoded_text": prediction, "noise_scale": args.noise,
                  "source": "Bootstrapped training-only neural feature patches; synthetic"}
        (args.out/"demo.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
