"""Measure draft quality over every concept combination: validity, grounding, fallbacks, length.

Run it against the offline template for a baseline, and against the language model (``--llm``) once you have a key.
It also writes a small random sample for a human to read, because automatic checks cannot judge tone or usefulness.
"""
from __future__ import annotations

import itertools
import random
from collections import Counter
from typing import Iterable, Mapping

from .errors import IntentCoreError
from .grounding import check_grounding
from .planner import Planner
from .profile import UserProfile
from .vocab import Vocabulary, default_vocabulary


def combinations(vocab: Vocabulary, task: str) -> Iterable[dict]:
    spec = vocab.tasks[task]
    slots = spec.required + spec.optional
    domains = [(None,) + vocab.slot(s).values if s in spec.optional else vocab.slot(s).values for s in slots]
    for combo in itertools.product(*domains):
        yield {s: c for s, c in zip(slots, combo) if c is not None}


def evaluate_planner(planner: Planner, profile: UserProfile, vocab: Vocabulary | None = None,
                     tasks: Iterable[str] | None = None, limit: int | None = None, seed: int = 0,
                     sample_size: int = 10) -> dict:
    vocab = vocab or default_vocabulary()
    rng = random.Random(seed)
    cases = [(t, c) for t in (tasks or vocab.tasks) for c in combinations(vocab, t)]
    if limit and limit < len(cases):
        cases = rng.sample(cases, limit)
    generators, violations, rejections, errors, lengths, results = Counter(), Counter(), Counter(), [], [], []
    for task, concepts in cases:
        try:
            out = planner.plan(task, concepts, profile)
        except IntentCoreError as exc:
            errors.append(f"{task} {concepts}: {exc}")
            continue
        generators[out.generator] += 1
        if out.generator == "template_fallback":
            for reason in (out.problems or (out.note[:100],)):
                rejections[reason] += 1
        found = check_grounding(task, out.data, concepts, profile.context_for(task, concepts))
        for v in found:
            violations[v] += 1
        if task == "email":
            lengths.append(len(out.data["body"]))
        results.append({"task": task, "concepts": concepts, "generator": out.generator, "data": out.data,
                        "violations": found, "rejected": out.rejected})
    n = len(results)
    return {
        "cases": len(cases), "completed": n, "errors": errors,
        "generators": dict(generators),
        "fallback_rate": generators["template_fallback"] / n if n else 0.0,
        "drafts_with_violations": sum(1 for r in results if r["violations"]),
        "violations": dict(violations),
        "rejection_reasons": dict(rejections),
        "mean_email_body_chars": sum(lengths) / len(lengths) if lengths else 0.0,
        "review_sample": rng.sample(results, min(sample_size, n)),
    }


def format_report(report: Mapping) -> str:
    lines = [f"cases {report['cases']}, completed {report['completed']}, errors {len(report['errors'])}",
             f"generators: {report['generators']}",
             f"fallback rate: {report['fallback_rate']:.1%}",
             f"drafts with grounding violations: {report['drafts_with_violations']}",
             f"mean email body length: {report['mean_email_body_chars']:.0f} characters"]
    for v, c in sorted(report["violations"].items(), key=lambda kv: -kv[1])[:8]:
        lines.append(f"  {c:4d}  {v}")
    if report["rejection_reasons"]:
        lines.append("why the model's drafts were rejected (most common first):")
        for v, c in sorted(report["rejection_reasons"].items(), key=lambda kv: -kv[1])[:10]:
            lines.append(f"  {c:4d}  {v}")
    return "\n".join(lines)
