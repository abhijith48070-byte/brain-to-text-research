"""Validation-selected fine-tuning of the last BIT layers on the existing splits."""
import argparse
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bit_transfer import (BASE_SHA, apply_adapter, load_adapter, normalize, pack, read)
from decoder import edit
from general_decoder import session_id
from phoneme_decoder import BLANK, collapse, pronunciations

CUTOFF = 4


def attention(mask):
    b, n = mask.shape
    return torch.eye(n, dtype=torch.long, device=mask.device)[None].expand(b, -1, -1) | mask[:, None, :].expand(-1, n, -1)


@torch.no_grad()
def prefix(model, spikes, valid, times):
    e = model.encoder
    e.eval()
    x, mask, t = e.patch(e.smoothing(spikes), valid, times)
    x = e.input_projections["t15"](x)
    attn = attention(mask)
    for layer in e.layers[:CUTOFF]:
        x = layer(x, attn, t)
    return x, mask, t


@torch.no_grad()
def cache(model, rows, size):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    out = [None] * len(rows)
    for k in range(0, len(order), size):
        ids = order[k:k+size]
        xs = [torch.from_numpy(rows[i][0]) for i in ids]
        lengths = torch.tensor([len(x) for x in xs])
        n = ((int(lengths.max()) + 4) // 5) * 5
        x = torch.zeros(len(xs), n, 512)
        for j, v in enumerate(xs):
            x[j, :len(v)] = v
        valid = (torch.arange(n)[None] < lengths[:, None]).long()
        t = torch.arange(n)[None].expand(len(xs), -1)
        h, m, ts = prefix(model, x, valid, t)
        for j, i in enumerate(ids):
            q = int(m[j].sum())
            out[i] = (h[j, :q].clone(), ts[j, :q].clone(), rows[i][1], rows[i][3])
    return out


def finish(model, x, mask, t):
    attn = attention(mask)
    for layer in model.encoder.layers[CUTOFF:]:
        x = layer(x, attn, t)
    return model.head(model.encoder.out_norm(x)).log_softmax(-1).transpose(0, 1)


def load_rows(paths, ck, mode):
    pron = pronunciations()
    fit, val = [], []
    for path in paths:
        sid = session_id(path)
        s = ck["session_stats"][sid]
        rows = normalize(read(path, pron), s["mean"].numpy(), s["std"].numpy())
        split = ck["splits"][sid]
        a, b = set(split["train_blocks"]), set(split["val_blocks"])
        blocks = {r[2] for r in rows}
        if mode == "test":
            if blocks & (a | b):
                raise ValueError("Test overlaps training or validation")
            fit.extend(rows)
        else:
            if not blocks <= a | b:
                raise ValueError("Unexpected blocks")
            fit.extend(r for r in rows if r[2] in a)
            val.extend(r for r in rows if r[2] in b)
    return fit, val


@torch.no_grad()
def evaluate(model, rows, size):
    errors = total = 0
    model.eval()
    for k in range(0, len(rows), size):
        x, m, t, lengths, _, _ = pack(rows[k:k+size])
        logp = finish(model, x, m, t)
        for p, row in zip(collapse(logp, lengths), rows[k:k+size]):
            errors += edit(row[3], p)
            total += len(row[3])
    return errors / total


def save(model, path, epoch, layers):
    torch.save({"layers": {str(i): model.encoder.layers[i].state_dict() for i in layers},
                "norm": model.encoder.out_norm.state_dict(), "head": model.head.state_dict(),
                "epoch": epoch, "base_sha": BASE_SHA}, path)


def apply(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["base_sha"] != BASE_SHA:
        raise ValueError("Base mismatch")
    for i, state in ck["layers"].items():
        model.encoder.layers[int(i)].load_state_dict(state)
    model.encoder.out_norm.load_state_dict(ck["norm"])
    model.head.load_state_dict(ck["head"])
    model.eval()


def main():
    p = argparse.ArgumentParser()
    for key in ("base", "adapter", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cache-batch", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--source", type=Path)
    p.add_argument("--focus", action="store_true")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model, ck = load_adapter(args.base, args.adapter)
    apply_adapter(model, ck)
    if args.resume:
        apply(model, args.resume)
    fit, val = load_rows(args.data, ck, "train")
    train = cache(model, fit, args.cache_batch)
    valid = cache(model, val, args.cache_batch)
    source = []
    if args.source:
        sid = session_id(args.source)
        raw = read(args.source, pronunciations())
        split = ck["splits"][sid]
        if {r[2] for r in raw} & set(split["train_blocks"] + split["val_blocks"]):
            raise ValueError("Source overlaps target blocks")
        s = ck["session_stats"][sid]
        source = cache(model, normalize(raw, s["mean"].numpy(), s["std"].numpy()), args.cache_batch)
    baseline = evaluate(model, valid, args.batch_size)
    initial = copy.deepcopy(model.state_dict())
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"baseline_validation_per": baseline, "train_trials": len(train),
              "validation_trials": len(valid), "variants": {}}
    # Predefined small search. All choices use validation only.
    configs = [
        {"layers": [5, 6], "lr": 1e-5, "drop": .05, "seed": 42},
        {"layers": [4, 5, 6], "lr": 1e-5, "drop": .10, "seed": 42},
        {"layers": [4, 5, 6], "lr": 3e-5, "drop": .15, "seed": 43},
        {"layers": [6], "lr": 5e-6, "drop": .10, "seed": 43},
    ]
    if source:
        configs = [
            {"layers": [4, 5, 6], "lr": 3e-5, "drop": .15, "seed": 43},
            {"layers": [4, 5, 6], "lr": 1e-5, "drop": .10, "seed": 42},
        ]
        report["source_trials"] = len(source)
        report["source"] = args.source.name
    elif args.focus:
        configs = [{"layers": [4, 5, 6], "lr": 1e-5 if args.resume else 3e-5,
                    "drop": .15, "seed": 43}]
    best_global, selected = baseline, "baseline"
    for idx, cfg in enumerate(configs):
        torch.manual_seed(cfg["seed"])
        rng = random.Random(cfg["seed"])
        model.load_state_dict(initial)
        for v in model.parameters():
            v.requires_grad_(False)
        modules = [model.encoder.layers[i] for i in cfg["layers"]] + [model.encoder.out_norm, model.head]
        params = []
        for module in modules:
            for v in module.parameters():
                v.requires_grad_(True)
                params.append(v)
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=.03)
        lossfn = nn.CTCLoss(blank=BLANK, zero_infinity=True)
        best, epoch_best = baseline, 0
        history = [{"epoch": 0, "validation_per": baseline}]
        name = f"variant{idx}"
        for epoch in range(1, args.epochs + 1):
            model.eval()
            epoch_rows = train + rng.sample(source, min(len(source), len(train)//2)) if source else train
            order = list(range(len(epoch_rows)))
            rng.shuffle(order)
            pool = args.batch_size * 12
            order = [j for k in range(0, len(order), pool)
                     for j in sorted(order[k:k+pool], key=lambda j: len(epoch_rows[j][0]))]
            groups = [order[k:k+args.batch_size] for k in range(0, len(order), args.batch_size)]
            rng.shuffle(groups)
            losses = []
            for ids in groups:
                x, m, t, lengths, y, yl = pack([epoch_rows[i] for i in ids])
                # Mask embedding dimensions consistently across time within each trial.
                drop = F.dropout(torch.ones(x.shape[0], 1, x.shape[2]), p=cfg["drop"], training=True)
                x = x * drop
                opt.zero_grad()
                loss = lossfn(finish(model, x, m, t), y, lengths, yl)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            score = evaluate(model, valid, args.batch_size)
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation_per": score})
            print(name, epoch, score, flush=True)
            if score < best:
                best, epoch_best = score, epoch
                save(model, args.out / f"{name}.pt", epoch, cfg["layers"])
        report["variants"][name] = {"config": cfg, "best_validation_per": best,
                                     "best_epoch": epoch_best, "history": history}
        if best < best_global:
            best_global, selected = best, name
    report.update(selected=selected, selected_validation_per=best_global)
    (args.out / "training.json").write_text(json.dumps(report, indent=2))
    print("Selected", selected, best_global, flush=True)


if __name__ == "__main__":
    main()
