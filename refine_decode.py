"""Export neural logits, tune lexicon search on validation, and evaluate once."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch

from bit_transfer import apply_adapter, load_adapter, pack
from decoder import edit, metrics
from general_decoder import session_id
from phoneme_decoder import BLANK, build_trie, pronunciations
from wordfreq import zipf_frequency
from refine_neural import apply, cache, finish, load_rows
from tuned_lexicon import tuned_decode


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def export(args):
    model, ck = load_adapter(args.base, args.adapter)
    apply_adapter(model, ck)
    if args.refined:
        apply(model, args.refined)
    model.eval()
    rows_out = []
    vocab = {}
    train_text = []
    with torch.no_grad():
        for path in args.data:
            fit, val = load_rows([path], ck, args.split)
            sid = session_id(path)
            if args.split == "validation" and "50words" in path.name:
                vocab[sid] = sorted({word for row in fit for word in row[1].split()})
            if args.split == "validation":
                train_text.extend(row[1] for row in fit)
            rows = val if args.split == "validation" else fit
            encoded = cache(model, rows, args.cache_batch)
            for i in range(0, len(encoded), args.batch_size):
                batch = encoded[i:i+args.batch_size]
                x, m, t, lengths, _, _ = pack(batch)
                logp = finish(model, x, m, t)
                for j, n in enumerate(lengths):
                    rows_out.append({"logp": logp[:int(n), j].clone(), "reference": batch[j][2],
                                     "session": session_id(path)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"uni": Counter(), "bi": Counter(), "tri": Counter(), "ctx": Counter()}
    for text in train_text:
        a, b = "<s>", "<s>"
        counts["uni"]["<s>"] += 1
        counts["ctx"]["<s> <s>"] += 1
        for word in text.split():
            counts["uni"][word] += 1
            counts["bi"][b+" "+word] += 1
            counts["tri"][a+" "+b+" "+word] += 1
            if b != "<s>":
                counts["ctx"][b] += 0
            a, b = b, word
            counts["ctx"][a+" "+b] += 1
    counts = {k: dict(v) for k, v in counts.items()}
    torch.save({"rows": rows_out, "words": ck["words"], "pairs": ck["pairs"], "vocab": vocab, "counts": counts,
                "split": args.split}, args.out)


def restricted_trie(words, pron):
    root = {}
    for word in words:
        for seq in pron.get(word, [])[:2]:
            node = root
            for phone in seq:
                node = node.setdefault(phone, {})
            node.setdefault("end", []).append((word, zipf_frequency(word, "en")))
    return root


def rates(rows):
    return metrics([r["reference"] for r in rows], [r["candidates"][0]["text"] for r in rows])


def oracle(rows):
    refs = [r["reference"] for r in rows]
    preds = [min(r["candidates"], key=lambda c: edit(r["reference"].split(), c["text"].split()))["text"] for r in rows]
    return metrics(refs, preds)


def decode_rows(data, trie, cfg, vocab=None, counts=None):
    rows = []
    limited = {sid: restricted_trie(words, pronunciations()) for sid, words in (vocab or {}).items()}
    for r in data["rows"]:
        logp = r["logp"].numpy().copy()
        logp[:, BLANK] += cfg["blank_bias"]
        current_trie = limited.get(r["session"], trie) if cfg.get("closed", False) else trie
        cs = tuned_decode(logp, current_trie, data["words"], data["pairs"],
                          beam_size=cfg["beam"], top_k=cfg["top_k"], nbest=cfg.get("nbest", 8),
                          prior_weight=cfg["prior"], word_bonus=cfg["bonus"], counts=counts,
                          trigram_weight=cfg.get("trigram", 0.))
        rows.append({"reference": r["reference"], "session": r["session"],
                     "candidates": cs or [{"text": "", "score": 0.}]})
    return rows


def tune(args):
    data = torch.load(args.logits, map_location="cpu", weights_only=True)
    if data["split"] != "validation":
        raise ValueError("Tuning requires validation logits")
    trie = build_trie(pronunciations())
    configs = [
        dict(beam=48, top_k=8, prior=.25, bonus=0., blank_bias=0.),
        dict(beam=64, top_k=12, prior=.10, bonus=0., blank_bias=0.),
        dict(beam=64, top_k=12, prior=.25, bonus=0., blank_bias=0.),
        dict(beam=64, top_k=12, prior=.50, bonus=0., blank_bias=0.),
        dict(beam=64, top_k=12, prior=.25, bonus=1., blank_bias=0.),
        dict(beam=64, top_k=12, prior=.25, bonus=0., blank_bias=.5),
        dict(beam=64, top_k=12, prior=.25, bonus=0., blank_bias=-.5),
        dict(beam=64, top_k=12, prior=.10, bonus=1., blank_bias=-.5),
    ]
    configs += [{**cfg, "closed": True} for cfg in configs[:4]]
    configs += [dict(beam=64, top_k=12, prior=.15, bonus=0., blank_bias=0., closed=True, trigram=w)
                for w in (.15, .35, .6)]
    results, best = [], float("inf")
    for cfg in configs:
        rows = decode_rows(data, trie, cfg, data.get("vocab"), data.get("counts"))
        m = rates(rows)
        results.append({"config": cfg, "metrics": m, "oracle": oracle(rows)})
        print(cfg, m["word_error_rate"], flush=True)
        if m["word_error_rate"] < best:
            best = m["word_error_rate"]
            selected = cfg
            write(args.candidates, {"split": "validation", "config": cfg, "rows": rows})
    write(args.out, {"selected": selected, "variants": results, "vocab": data.get("vocab", {}),
                     "counts": data.get("counts", {})})


def lm_score(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = json.loads(args.candidates.read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32).eval()
    cs = [c for r in data["rows"] for c in r["candidates"]]
    bos = tokenizer.eos_token_id
    with torch.inference_mode():
        for i in range(0, len(cs), args.batch_size):
            group = cs[i:i+args.batch_size]
            seqs = [[bos] + tokenizer.encode(c["text"], add_special_tokens=False) for c in group]
            n = max(map(len, seqs))
            tokens = torch.full((len(group), n), bos, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            labels = torch.full((len(group), max(0, n-1)), -100, dtype=torch.long)
            for j, seq in enumerate(seqs):
                tokens[j, :len(seq)] = torch.tensor(seq)
                mask[j, :len(seq)] = 1
                if len(seq) > 1:
                    labels[j, :len(seq)-1] = torch.tensor(seq[1:])
            if n > 1:
                logits = model(input_ids=tokens, attention_mask=mask).logits[:, :-1].contiguous()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                     labels.reshape(-1), ignore_index=-100, reduction="none").reshape(len(group), -1)
                sums = -loss.sum(1)
            else:
                sums = torch.zeros(len(group))
            for c, seq, lp in zip(group, seqs, sums):
                c.update(lm_logprob=float(lp), lm_tokens=len(seq)-1)
    write(args.out, data)


def distances(rows):
    result = []
    for row in rows:
        words = [c["text"].split() for c in row["candidates"]]
        result.append(np.array([[edit(a, b) for b in words] for a in words], dtype=float))
    return result


def predictions(rows, alpha, bonus, method="map", temperature=1., distance_matrices=None):
    if method == "mbr" and distance_matrices is None:
        distance_matrices = distances(rows)
    result = []
    for i, row in enumerate(rows):
        cs = row["candidates"]
        scores = np.array([c["score"] + alpha * (c["lm_logprob"] + bonus*c["lm_tokens"]) for c in cs])
        if method == "mbr":
            prob = np.exp((scores - scores.max()) / temperature)
            prob /= prob.sum()
            index = int(np.argmin(prob @ distance_matrices[i] - 1e-8 * prob))
        else:
            index = int(scores.argmax())
        result.append(cs[index]["text"])
    return result


def summarize(rows, alpha, bonus, method="map", temperature=1.):
    refs = [r["reference"] for r in rows]
    pred = predictions(rows, alpha, bonus, method, temperature)
    shuffled = pred.copy()
    random.Random(42).shuffle(shuffled)
    return {"metrics": metrics(refs, pred), "oracle": oracle(rows),
            "shuffled": metrics(refs, shuffled), "trials": len(rows)}


def select(args):
    data = json.loads(args.candidates.read_text())
    if data["split"] != "validation":
        raise ValueError("Selection requires validation")
    rows = data["rows"]
    refs = [r["reference"] for r in rows]
    variants = []
    for alpha in (0., .05, .15, .3, .6, 1., 1.5, 2., 3., 5.):
        for bonus in (-1., 0., 1., 2.5, 4., 6.):
            m = metrics(refs, predictions(rows, alpha, bonus))
            variants.append({"alpha": alpha, "bonus": bonus, "method": "map", **m})
    matrices = distances(rows)
    for v in sorted(variants, key=lambda v: v["word_error_rate"])[:3]:
        for temperature in (.5, 1., 2., 4., 8.):
            m = metrics(refs, predictions(rows, v["alpha"], v["bonus"], "mbr", temperature, matrices))
            variants.append({"alpha": v["alpha"], "bonus": v["bonus"], "method": "mbr",
                             "temperature": temperature, **m})
    best = min(variants, key=lambda v: v["word_error_rate"])
    write(args.out, {"decode": data["config"], "selected": best, "variants": variants})
    print("Selected", best, flush=True)


def blend(args):
    a, b = json.loads(args.first.read_text()), json.loads(args.second.read_text())
    if a["config"] != b["config"] or len(a["rows"]) != len(b["rows"]):
        raise ValueError("Candidate sets differ")
    for x, y in zip(a["rows"], b["rows"]):
        if len(x["candidates"]) != len(y["candidates"]):
            raise ValueError("Candidate counts differ")
        for c, d in zip(x["candidates"], y["candidates"]):
            if c["text"] != d["text"] or c["lm_tokens"] != d["lm_tokens"]:
                raise ValueError("Candidate texts or tokenization differ")
            c["lm_logprob"] = (1-args.weight)*c["lm_logprob"] + args.weight*d["lm_logprob"]
    write(args.out, a)


def test_decode(args):
    data = torch.load(args.logits, map_location="cpu", weights_only=True)
    if data["split"] != "test":
        raise ValueError("Expected test logits")
    cfg = json.loads(args.config.read_text())["decode"]
    language = json.loads(args.vocab.read_text()) if args.vocab else {}
    rows = decode_rows(data, build_trie(pronunciations()), cfg, language.get("vocab", {}), language.get("counts"))
    write(args.out, {"split": "test", "config": cfg, "rows": rows})


def validation_decode(args):
    data = torch.load(args.logits, map_location="cpu", weights_only=True)
    if data["split"] != "validation":
        raise ValueError("Expected validation logits")
    search = json.loads(args.search.read_text())
    cfg = search["variants"][args.index]["config"]
    if args.wide:
        cfg = {**cfg, "beam": 96, "top_k": 16, "nbest": 24}
    rows = decode_rows(data, build_trie(pronunciations()), cfg, search["vocab"], search["counts"])
    write(args.out, {"split": "validation", "config": cfg, "rows": rows})


def report(args):
    data = json.loads(args.candidates.read_text())
    chosen = json.loads(args.config.read_text())["selected"]
    if data["split"] != "test":
        raise ValueError("Expected test candidates")
    rows = data["rows"]
    a, b = chosen["alpha"], chosen["bonus"]
    result = {"decode": data["config"], "alpha": a, "bonus": b,
              "method": chosen.get("method", "map"), "temperature": chosen.get("temperature", 1.),
              "without_qwen": summarize(rows, 0., 0.),
              "selected": summarize(rows, a, b, chosen.get("method", "map"), chosen.get("temperature", 1.))}
    predicted = predictions(rows, a, b, chosen.get("method", "map"), chosen.get("temperature", 1.))
    result["examples"] = [{"session": r["session"], "reference": r["reference"], "prediction": p}
                          for r, p in zip(rows, predicted)]
    result["sessions"] = {}
    for sid in sorted({r["session"] for r in rows}):
        subset = [r for r in rows if r["session"] == sid]
        result["sessions"][sid] = summarize(subset, a, b, chosen.get("method", "map"), chosen.get("temperature", 1.))
    write(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    for k in ("base", "adapter", "out"):
        e.add_argument("--"+k, type=Path, required=True)
    e.add_argument("--refined", type=Path)
    e.add_argument("--data", type=Path, nargs="+", required=True)
    e.add_argument("--split", choices=("validation", "test"), required=True)
    e.add_argument("--cache-batch", type=int, default=4)
    e.add_argument("--batch-size", type=int, default=8)
    for name, keys in [("tune", ("logits", "candidates", "out")),
                       ("lm-score", ("candidates", "model", "out")),
                       ("select", ("candidates", "out")),
                       ("test-decode", ("logits", "config", "out")),
                       ("report", ("candidates", "config", "out"))]:
        q = sub.add_parser(name)
        for k in keys:
            q.add_argument("--"+k, type=Path, required=True)
        if name == "lm-score":
            q.add_argument("--batch-size", type=int, default=8)
        if name == "test-decode":
            q.add_argument("--vocab", type=Path)
    v = sub.add_parser("validation-decode")
    for k in ("logits", "search", "out"):
        v.add_argument("--"+k, type=Path, required=True)
    v.add_argument("--index", type=int, required=True)
    v.add_argument("--wide", action="store_true")
    b = sub.add_parser("blend")
    for k in ("first", "second", "out"):
        b.add_argument("--"+k, type=Path, required=True)
    b.add_argument("--weight", type=float, required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    {"export": export, "tune": tune, "lm-score": lm_score, "select": select,
     "test-decode": test_decode, "report": report, "validation-decode": validation_decode,
     "blend": blend}[args.cmd](args)


if __name__ == "__main__":
    main()
