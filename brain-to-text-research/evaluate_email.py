"""Evaluate intent extraction under synthetic word corruption and replay decoder outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from email_pipeline import LocalDrafter, draft_issues, process

NOISE_WORDS = "the a it please about today there is really this can you now".split()


def edit(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]


def corrupt(text, rate, rng):
    result = []
    for word in text.split():
        if rng.random() >= rate:
            result.append(word)
            continue
        kind = rng.random()
        if kind < .5:
            continue
        if kind < .9:
            choices = [w for w in NOISE_WORDS if w != word.lower()]
            result.append(rng.choice(choices))
        else:
            result.extend([word, rng.choice(NOISE_WORDS)])
    return " ".join(result)


def evaluate(cases, rate, repeats=10):
    counts = Counter()
    for seed in range(1 if rate == 0 else repeats):
        rng = random.Random(seed)
        for case in cases:
            original = case["instruction"]
            text = corrupt(original, rate, rng)
            # Empty corrupted inputs are handled as clarification requests.
            result = process(text) if text.strip() else {"status": "clarify", "fields": {}}
            counts["trials"] += 1
            counts["edits"] += edit(original.split(), text.split())
            counts["words"] += len(original.split())
            positive = case["status"] == "ready"
            ready = result["status"] == "ready"
            counts["positive" if positive else "negative"] += 1
            counts["ready"] += ready
            if positive:
                counts["ready_positive"] += ready
                exact = result["fields"] == case["expected"]
                counts["exact_positive"] += ready and exact
                if ready:
                    counts["correct_ready"] += exact
                for key, value in case["expected"].items():
                    if value is not None:
                        counts["field_total"] += 1
                        counts["field_correct"] += result["fields"].get(key) == value
            else:
                counts["false_drafts"] += ready
    ratio = lambda a, b: counts[a] / counts[b] if counts[b] else None
    return {"corruption_probability": rate, "counts": dict(counts),
            "input_word_error": ratio("edits", "words"),
            "positive_draft_coverage": ratio("ready_positive", "positive"),
            "exact_positive_draft_rate": ratio("exact_positive", "positive"),
            "exact_among_positive_drafts": ratio("correct_ready", "ready_positive"),
            "present_field_accuracy": ratio("field_correct", "field_total"),
            "false_draft_rate": ratio("false_drafts", "negative")}


def replay(path):
    data = json.loads(path.read_text())
    rows = [process(r["prediction"]) if r["prediction"].strip() else
            {"status": "clarify", "input": "", "draft": None} for r in data["examples"]]
    return {"source": str(path), "trials": len(rows),
            "status_counts": dict(Counter(r["status"] for r in rows)),
            "examples": rows[:5],
            "note": "Recorded speech prompts have no email-intent labels. Drafts here are unvalidated."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, default=Path("fixtures/email_intents.json"))
    p.add_argument("--recorded-report", type=Path, default=Path("results/refined_resume/evaluation.json"))
    p.add_argument("--out", type=Path, default=Path("results/email_sim/evaluation.json"))
    p.add_argument("--model", type=Path, help="Optional local model for six illustrative drafts")
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())
    previous = json.loads(args.out.read_text()) if args.out.exists() else {}
    report = {"scope": "Synthetic email instructions with artificial word noise; deterministic template backend",
              "cases": len(cases), "rates": [evaluate(cases, r) for r in (0., .15, .30, .50, .65)],
              "recorded_replay": replay(args.recorded_report)}
    if "local_model_examples" in previous:
        report["local_model_examples"] = previous["local_model_examples"]
        report["local_model_guard_passes"] = previous["local_model_guard_passes"]
    if args.model:
        drafter = LocalDrafter(args.model)
        examples = []
        for i in (0, 5, 10, 15, 20, 25):
            case = cases[i]
            raw = drafter(case["expected"])
            issues = draft_issues(raw, case["expected"])
            result = process(case["instruction"], lambda fields: raw)
            examples.append({"instruction": case["instruction"], "fields": case["expected"],
                             "raw_model_draft": raw, "guard_issues": issues,
                             "selected_draft": result["draft"], "backend": result["backend"]})
        report["local_model_examples"] = examples
        report["local_model_guard_passes"] = sum(not e["guard_issues"] for e in examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["rates"], indent=2))


if __name__ == "__main__":
    main()
