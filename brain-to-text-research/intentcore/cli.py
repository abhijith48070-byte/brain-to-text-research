"""Command line: run the demo with stand-in concepts, or simulate decoder quality."""
from __future__ import annotations

import argparse
import sys

from .audit import AuditLog
from .llm import AnthropicClient, OllamaClient
from .pipeline import IntentCore
from .planner import LLMPlanner, TemplatePlanner
from .policy import Policy
from .profile import EXAMPLE_PROFILE, UserProfile
from .evaluate import evaluate_planner, format_report as format_eval
from .simulate import calibrate_action_gate, format_report, run_simulation
from .sources import ManualSource, SimulatedDecoder
from .tools import default_tools
from .vocab import default_vocabulary
import random


def _parse_concepts(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"concepts look like slot=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def make_planner(args):
    provider = args.provider or ("anthropic" if args.llm else "template")
    if provider == "template":
        return TemplatePlanner()
    client = OllamaClient(model=args.model) if provider == "ollama" else AnthropicClient(model=args.model)
    return LLMPlanner(client)


def demo(args) -> int:
    vocab = default_vocabulary()
    profile = UserProfile.load(args.profile) if args.profile else EXAMPLE_PROFILE
    concepts = _parse_concepts(args.concept)
    if args.margin is None:
        obs, gate = ManualSource(vocab, concepts).read(), None
    else:
        decoder = SimulatedDecoder(vocab, args.margin, seed=args.seed)
        try:
            gate = calibrate_action_gate(vocab, decoder, random.Random(args.seed + 1),
                                         target_risk=args.target_risk)
        except Exception as exc:
            raise SystemExit(f"could not calibrate: {exc}")
        obs = decoder.observe(concepts)
    planner = make_planner(args)
    core = IntentCore(vocab, gate, planner, Policy(), default_tools(args.out), profile,
                      AuditLog(args.audit) if args.audit else None)
    outcome = core.run(obs)
    print(f"status: {outcome.status.value}\n{outcome.message}")
    for q in outcome.questions:
        print(f"  ? {q.text}")
    if outcome.artifact:
        print(f"\nsaved: {outcome.artifact.path}\n\n{outcome.artifact.preview}")
        if outcome.plan and outcome.plan.generator != "template" and outcome.plan.generator != "llm":
            print(f"\nnote: {outcome.plan.note}")
            if outcome.plan.rejected:
                print("\nwhat the model wrote (rejected):")
                print(f"  Subject: {outcome.plan.rejected.get('subject', '')}")
                print("  " + str(outcome.plan.rejected.get('body', outcome.plan.rejected)).replace("\n", "\n  "))
        if outcome.plan and outcome.plan.data.get("missing"):
            print("\nstill missing:", ", ".join(outcome.plan.data["missing"]))
    return 0 if outcome.status.value in ("done_draft", "needs_clarification") else 1


def simulate(args) -> int:
    rows = [run_simulation(margin=m, target_risk=args.target_risk, n_trials=args.trials, seed=args.seed) for m in args.margin]
    print(format_report(rows))
    return 0


def evaluate(args) -> int:
    import json
    profile = UserProfile.load(args.profile) if args.profile else EXAMPLE_PROFILE
    planner = make_planner(args)
    report = evaluate_planner(planner, profile, limit=args.limit, seed=args.seed)
    print(format_eval(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nfull report and a random sample to read yourself: {args.out}")
    return 0 if not report["errors"] and not report["drafts_with_violations"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="intentcore")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run one request end to end")
    d.add_argument("--concept", action="append", default=[], help="slot=value, repeatable")
    d.add_argument("--margin", type=float, help="simulate a decoder of this quality instead of typed concepts")
    d.add_argument("--llm", action="store_true", help="shorthand for --provider anthropic")
    d.add_argument("--provider", choices=["template", "anthropic", "ollama"],
                   help="who writes the plan: offline template (default), Anthropic API, or a local Ollama model")
    d.add_argument("--model", help="model name for the chosen provider")
    d.add_argument("--profile")
    d.add_argument("--out", default="drafts")
    d.add_argument("--audit")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--target-risk", type=float, default=0.05)
    d.set_defaults(fn=demo)
    s = sub.add_parser("simulate", help="wrong actions versus questions for decoders of different quality")
    s.add_argument("--margin", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    s.add_argument("--target-risk", type=float, default=0.05)
    s.add_argument("--trials", type=int, default=5000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=simulate)
    e = sub.add_parser("evaluate", help="measure draft quality over every concept combination")
    e.add_argument("--llm", action="store_true", help="shorthand for --provider anthropic")
    e.add_argument("--provider", choices=["template", "anthropic", "ollama"])
    e.add_argument("--model", help="model name for the chosen provider")
    e.add_argument("--limit", type=int)
    e.add_argument("--profile")
    e.add_argument("--out")
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(fn=evaluate)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
