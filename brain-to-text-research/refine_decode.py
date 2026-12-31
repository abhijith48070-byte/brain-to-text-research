"""Export model logits, tune phoneme-lexicon search, and report predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from wordfreq import zipf_frequency

from bit_transfer import apply_adapter, load_adapter, pack
from phoneme_lexicon import BLANK, build_trie, pronunciations
from project_utils import edit, metrics, session_id
from refine_neural import apply, cache, finish, load_rows
from tuned_lexicon import tuned_decode


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def export(args):
    model, checkpoint = load_adapter(args.base, args.adapter)
    apply_adapter(model, checkpoint)
    if args.refined:
        apply(model, args.refined)
    model.eval()
    rows_out, vocabulary, training_text = [], {}, []
    with torch.no_grad():
        for path in args.data:
            fit, validation = load_rows([path], checkpoint, args.split)
            sid = session_id(path)
            if args.split == "validation" and "50words" in path.name:
                vocabulary[sid] = sorted({word for row in fit for word in row[1].split()})
            if args.split == "validation":
                training_text.extend(row[1] for row in fit)
            rows = validation if args.split == "validation" else fit
            encoded = cache(model, rows, args.cache_batch)
            for start in range(0, len(encoded), args.batch_size):
                batch = encoded[start:start + args.batch_size]
                x, mask, times, lengths, _, _ = pack(batch)
                logp = finish(model, x, mask, times)
                for index, length in enumerate(lengths):
                    rows_out.append({"logp": logp[:int(length), index].clone(),
                                     "reference": batch[index][2], "session": sid})

    counts = {"uni": Counter(), "bi": Counter(), "tri": Counter(), "ctx": Counter()}
    for text in training_text:
        previous2 = previous = "<s>"
        counts["uni"]["<s>"] += 1
        counts["ctx"]["<s> <s>"] += 1
        for word in text.split():
            counts["uni"][word] += 1
            counts["bi"][previous + " " + word] += 1
            counts["tri"][previous2 + " " + previous + " " + word] += 1
            previous2, previous = previous, word
            counts["ctx"][previous2 + " " + previous] += 1
    torch.save({"rows": rows_out, "words": checkpoint["words"],
                "pairs": checkpoint["pairs"], "vocab": vocabulary,
                "counts": {key: dict(value) for key, value in counts.items()},
                "split": args.split}, args.out)


def restricted_trie(words, lexicon):
    root = {}
    for word in words:
        for sequence in lexicon.get(word, [])[:2]:
            node = root
            for phone in sequence:
                node = node.setdefault(phone, {})
            node.setdefault("end", []).append((word, zipf_frequency(word, "en")))
    return root


def decode_rows(data, trie, config, vocabulary=None, counts=None):
    lexicon = pronunciations()
    limited = {sid: restricted_trie(words, lexicon)
               for sid, words in (vocabulary or {}).items()}
    decoded = []
    for row in data["rows"]:
        logp = row["logp"].numpy().copy()
        logp[:, BLANK] += config["blank_bias"]
        current_trie = limited.get(row["session"], trie) if config.get("closed") else trie
        candidates = tuned_decode(
            logp, current_trie, data["words"], data["pairs"],
            beam_size=config["beam"], top_k=config["top_k"], nbest=config.get("nbest", 8),
            prior_weight=config["prior"], word_bonus=config["bonus"], counts=counts,
            trigram_weight=config.get("trigram", 0.),
        )
        decoded.append({"reference": row["reference"], "session": row["session"],
                        "candidates": candidates or [{"text": "", "score": 0.}]})
    return decoded


def rates(rows):
    return metrics([row["reference"] for row in rows],
                   [row["candidates"][0]["text"] for row in rows])


def oracle(rows):
    references = [row["reference"] for row in rows]
    predictions = [min(row["candidates"],
                       key=lambda item: edit(row["reference"].split(), item["text"].split()))["text"]
                   for row in rows]
    return metrics(references, predictions)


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
    configs += [{**config, "closed": True} for config in configs[:4]]
    configs += [dict(beam=64, top_k=12, prior=.15, bonus=0., blank_bias=0.,
                     closed=True, trigram=weight) for weight in (.15, .35, .6)]
    results, best = [], float("inf")
    for config in configs:
        rows = decode_rows(data, trie, config, data.get("vocab"), data.get("counts"))
        score = rates(rows)["word_error_rate"]
        results.append({"config": config, "metrics": rates(rows), "oracle": oracle(rows)})
        print(config, score, flush=True)
        if score < best:
            best, selected = score, config
            write(args.candidates, {"split": "validation", "config": config, "rows": rows})
    write(args.out, {"selected": selected, "variants": results,
                     "vocab": data.get("vocab", {}), "counts": data.get("counts", {})})


def decode(args, split):
    data = torch.load(args.logits, map_location="cpu", weights_only=True)
    if data["split"] != split:
        raise ValueError("Expected " + split + " logits")
    if split == "validation":
        search = json.loads(args.search.read_text())
        config = search["variants"][args.index]["config"]
        if args.wide:
            config = {**config, "beam": 96, "top_k": 16, "nbest": 24}
        vocabulary, counts = search["vocab"], search["counts"]
    else:
        config = json.loads(args.config.read_text())["selected"]
        vocabulary, counts = data.get("vocab", {}), data.get("counts", {})
    rows = decode_rows(data, build_trie(pronunciations()), config, vocabulary, counts)
    write(args.out, {"split": split, "config": config, "rows": rows})


def report(args):
    data = json.loads(args.candidates.read_text())
    rows = data["rows"]
    references = [row["reference"] for row in rows]
    predictions = [row["candidates"][0]["text"] for row in rows]
    result = {"split": data["split"], "config": data["config"],
              "metrics": metrics(references, predictions), "trials": len(rows),
              "examples": [{"session": row["session"], "reference": row["reference"],
                            "prediction": prediction}
                           for row, prediction in zip(rows, predictions)]}
    result["sessions"] = {
        sid: metrics([row["reference"] for row in rows if row["session"] == sid],
                     [prediction for row, prediction in zip(rows, predictions)
                      if row["session"] == sid])
        for sid in sorted({row["session"] for row in rows})
    }
    write(args.out, result)
    print(json.dumps({key: value for key, value in result.items() if key != "examples"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    for name in ("base", "adapter", "out"):
        export_parser.add_argument("--" + name, type=Path, required=True)
    export_parser.add_argument("--refined", type=Path)
    export_parser.add_argument("--data", type=Path, nargs="+", required=True)
    export_parser.add_argument("--split", choices=("validation", "test"), required=True)
    export_parser.add_argument("--cache-batch", type=int, default=4)
    export_parser.add_argument("--batch-size", type=int, default=8)

    tune_parser = commands.add_parser("tune")
    for name in ("logits", "candidates", "out"):
        tune_parser.add_argument("--" + name, type=Path, required=True)

    validation = commands.add_parser("validation-decode")
    for name in ("logits", "search", "out"):
        validation.add_argument("--" + name, type=Path, required=True)
    validation.add_argument("--index", type=int, required=True)
    validation.add_argument("--wide", action="store_true")

    test = commands.add_parser("test-decode")
    for name in ("logits", "config", "out"):
        test.add_argument("--" + name, type=Path, required=True)

    report_parser = commands.add_parser("report")
    for name in ("candidates", "out"):
        report_parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"export": export, "tune": tune, "validation-decode": lambda a: decode(a, "validation"),
     "test-decode": lambda a: decode(a, "test"), "report": report}[args.command](args)


if __name__ == "__main__":
    main()
