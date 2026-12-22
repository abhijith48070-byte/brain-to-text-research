"""Experimental liquid-inspired temporal adapter for frozen BIT phoneme decoding.

An input-dependent time constant controls an exponentially decaying state.
This is a simplified liquid-inspired layer, not Liquid AI's proprietary model
or a full liquid time-constant network. A state-reset control has equal parameters.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from bit_transfer import (BASE_SHA, BitModel, apply_adapter, cache_prefix, load_adapter,
                          normalize, pack, read)
from decoder import edit, metrics
from general_decoder import session_id
from phoneme_decoder import BLANK, build_trie, collapse, lexicon_decode, pronunciations


class LiquidAdapter(nn.Module):
    """Exact exponential update for a piecewise-constant input over each step."""
    def __init__(self, width=384, hidden=48, temporal=True):
        super().__init__()
        self.temporal = temporal
        self.norm = nn.LayerNorm(width)
        self.drive = nn.Linear(width, hidden)
        self.tau = nn.Linear(width, hidden)
        self.out = nn.Linear(hidden, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        z = self.norm(x)
        drive = torch.tanh(self.drive(z))
        # Time constants are positive, in units of one BIT patch (50 ms).
        tau = 0.25 + 7.75 * torch.sigmoid(self.tau(z))
        decay = torch.exp(-1.0 / tau)
        update = (1 - decay) * drive
        if not self.temporal:
            return x + self.out(update)
        # Four-step chunks keep cumulative products and their gradients stable.
        state = torch.zeros_like(update[:, 0])
        pieces = []
        for a, u in zip(decay.split(4, dim=1), update.split(4, dim=1)):
            product = a.cumprod(dim=1)
            h = product * (state[:, None] + (u / product).cumsum(dim=1))
            pieces.append(h)
            state = h[:, -1]
        return x + self.out(torch.cat(pieces, dim=1))


@torch.no_grad()
def final_features(model, cache, batch_size):
    out = []
    for i in range(0, len(cache), batch_size):
        batch = cache[i:i+batch_size]
        x, mask, t, lengths, _, _ = pack(batch)
        n = x.shape[1]
        attn = torch.eye(n, dtype=torch.long)[None].expand(len(batch), -1, -1) | mask[:, None, :].expand(-1, n, -1)
        x = model.encoder.layers[-1](x, attn, t)
        x = model.encoder.out_norm(x)
        out.extend((x[j, :int(l)].clone(), r[2], r[3]) for j, (l, r) in enumerate(zip(lengths, batch)))
    return out


def batches(rows, size, shuffle=False, rng=None):
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
        pool = size * 12
        order = [j for k in range(0, len(order), pool)
                 for j in sorted(order[k:k+pool], key=lambda j: len(rows[j][0]))]
    groups = [order[i:i+size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(groups)
    for ids in groups:
        batch = [rows[i] for i in ids]
        x = nn.utils.rnn.pad_sequence([r[0] for r in batch], batch_first=True)
        lengths = torch.tensor([len(r[0]) for r in batch])
        targets = [torch.tensor(r[2], dtype=torch.long) for r in batch]
        yield x, lengths, torch.cat(targets), torch.tensor([len(y) for y in targets]), batch


@torch.no_grad()
def score(adapter, head, rows, size, decode=None):
    errors = total = 0
    refs, predictions = [], []
    for x, lengths, _, _, batch in batches(rows, size):
        logits = head(adapter(x) if adapter is not None else x).log_softmax(-1).transpose(0, 1)
        for j, (p, length, row) in enumerate(zip(collapse(logits, lengths), lengths, batch)):
            errors += edit(row[2], p)
            total += len(row[2])
            if decode is not None:
                predictions.append(lexicon_decode(logits[:int(length), j].numpy(), *decode))
                refs.append(row[1])
    return errors / total, refs, predictions


def load_features(args, training):
    model, ck = load_adapter(args.base, args.bit_adapter)
    apply_adapter(model, ck)
    pron = pronunciations()
    train, val, test = [], [], []
    paths = args.data if training else args.data
    for path in paths:
        sid = session_id(path)
        if sid not in ck["session_stats"]:
            raise ValueError(f"No calibration for {sid}")
        rows = read(path, pron)
        s = ck["session_stats"][sid]
        rows = normalize(rows, s["mean"].numpy(), s["std"].numpy())
        split = ck["splits"][sid]
        fit, valid = set(split["train_blocks"]), set(split["val_blocks"])
        if training:
            if not {r[2] for r in rows} <= fit | valid:
                raise ValueError("Unexpected training blocks")
            train.extend(r for r in rows if r[2] in fit)
            val.extend(r for r in rows if r[2] in valid)
        else:
            if {r[2] for r in rows} & (fit | valid):
                raise ValueError("Test blocks overlap training or validation")
            test.extend(rows)
    def extract(rows):
        return final_features(model, cache_prefix(model, rows, args.cache_batch), args.cache_batch) if rows else []
    return model.head, ck, extract(train), extract(val), extract(test), pron


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    head, ck, train_rows, val_rows, _, _ = load_features(args, True)
    if not train_rows or not val_rows:
        raise ValueError("Both training and validation rows are required")
    for p in head.parameters():
        p.requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=True)
    baseline, _, _ = score(None, head, val_rows, args.batch_size)
    report = {"base_sha": BASE_SHA, "seed": args.seed, "train_trials": len(train_rows),
              "validation_trials": len(val_rows), "baseline_validation_per": baseline,
              "scope": "Frozen adapted BIT; input-dependent exponential time constant",
              "models": {}}
    for name, temporal in [("liquid", True), ("reset", False)]:
        torch.manual_seed(args.seed)
        rng.seed(args.seed)
        adapter = LiquidAdapter(hidden=args.hidden, temporal=temporal)
        opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01)
        lossfn = nn.CTCLoss(blank=BLANK, zero_infinity=True)
        best, best_epoch = baseline, 0
        def save(epoch, suffix=""):
            torch.save({"state": adapter.state_dict(), "hidden": args.hidden, "temporal": temporal,
                        "epoch": epoch, "base_sha": BASE_SHA}, args.out / f"{name}{suffix}.pt")
        save(0)
        best_trained, trained_epoch = float("inf"), 0
        history = [{"epoch": 0, "validation_per": baseline}]
        for epoch in range(1, args.epochs + 1):
            losses = []
            for x, lengths, y, yl, _ in batches(train_rows, args.batch_size, True, rng):
                opt.zero_grad()
                logp = head(adapter(x)).log_softmax(-1).transpose(0, 1)
                loss = lossfn(logp, y, lengths, yl)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 2, error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            value, _, _ = score(adapter, head, val_rows, args.batch_size)
            row = {"epoch": epoch, "loss": float(np.mean(losses)), "validation_per": value}
            history.append(row)
            print(name, json.dumps(row), flush=True)
            if value < best_trained:
                best_trained, trained_epoch = value, epoch
                save(epoch, "_trained")
            if value < best:
                best, best_epoch = value, epoch
                save(epoch)
        report["models"][name] = {"best_validation_per": best, "best_epoch": best_epoch,
                                  "best_trained_validation_per": best_trained,
                                  "best_trained_epoch": trained_epoch,
                                  "parameters": sum(p.numel() for p in adapter.parameters()),
                                  "history": history}
    (args.out / "training.json").write_text(json.dumps(report, indent=2))


def evaluate(args):
    head, ck, _, _, rows, pron = load_features(args, False)
    if not rows:
        raise ValueError("No test rows")
    decode = (build_trie(pron), ck["words"], ck["pairs"])
    report = {"scope": "Held-out blocks, frozen adapted BIT with optional temporal adapter",
              "trials": len(rows), "sessions": [session_id(p) for p in args.data], "models": {}}
    for name in ("baseline", "liquid", "reset", "liquid_trained", "reset_trained"):
        adapter = None
        if name != "baseline":
            saved = torch.load(args.adapters / f"{name}.pt", map_location="cpu", weights_only=True)
            if saved["base_sha"] != BASE_SHA:
                raise ValueError("Base mismatch")
            if saved["epoch"] == 0:
                report["models"][name] = report["models"]["baseline"].copy()
                continue
            adapter = LiquidAdapter(hidden=saved["hidden"], temporal=saved["temporal"])
            adapter.load_state_dict(saved["state"])
            adapter.eval()
        per, refs, predictions = score(adapter, head, rows, args.batch_size, decode)
        shuffled = predictions.copy()
        random.Random(42).shuffle(shuffled)
        report["models"][name] = {"phoneme_error_rate": per, "metrics": metrics(refs, predictions),
                                  "shuffled_metrics": metrics(refs, shuffled)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--epochs", type=int, default=8)
    tr.add_argument("--hidden", type=int, default=48)
    tr.add_argument("--lr", type=float, default=0.0003)
    tr.add_argument("--seed", type=int, default=42)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--adapters", type=Path, required=True)
    for q in (tr, ev):
        q.add_argument("--base", type=Path, required=True)
        q.add_argument("--bit-adapter", type=Path, required=True)
        q.add_argument("--data", type=Path, nargs="+", required=True)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--threads", type=int, default=4)
        q.add_argument("--cache-batch", type=int, default=4)
        q.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
