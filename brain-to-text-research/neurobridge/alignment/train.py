from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import load_pairs, group_split
from .model import fit_contrastive, fit_ridge, predict_ridge
from .metrics import retrieval_metrics


def main(argv=None):
    p = argparse.ArgumentParser(description="Train and evaluate neural-to-semantic alignment with group holdouts.")
    p.add_argument("--data", required=True, type=Path, help="NPZ with neural, semantic, groups, pair_ids")
    p.add_argument("--validation-group", required=True)
    p.add_argument("--test-group", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("results/alignment_report.json"))
    a = p.parse_args(argv)

    data = load_pairs(a.data)
    train_i, val_i, test_i = group_split(data, a.validation_group, a.test_group)
    # Fit feature normalisation on training data only.
    x_mean, x_std = data.neural[train_i].mean(0), data.neural[train_i].std(0)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    y_mean, y_std = data.semantic[train_i].mean(0), data.semantic[train_i].std(0)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)
    x = (data.neural - x_mean) / x_std
    y = (data.semantic - y_mean) / y_std

    ridge_w = fit_ridge(x[train_i], y[train_i], a.ridge_alpha)
    ridge_val = retrieval_metrics(predict_ridge(x[val_i], ridge_w), y[val_i])
    ridge_test = retrieval_metrics(predict_ridge(x[test_i], ridge_w), y[test_i])

    model = fit_contrastive(x[train_i], y[train_i], validation_x=x[val_i], validation_y=y[val_i],
                            epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                            hidden_dim=a.hidden_dim, temperature=a.temperature,
                            seed=a.seed, device=a.device)
    with torch.no_grad():
        val_pred = model(torch.as_tensor(x[val_i], dtype=torch.float32, device=a.device)).cpu().numpy()
        test_pred = model(torch.as_tensor(x[test_i], dtype=torch.float32, device=a.device)).cpu().numpy()
    report = {
        "experiment": "neural_to_semantic_alignment",
        "data_file": str(a.data),
        "split": {"train_groups": sorted(set(data.groups[train_i].tolist())),
                  "validation_group": a.validation_group, "test_group": a.test_group,
                  "n_train": int(len(train_i)), "n_validation": int(len(val_i)), "n_test": int(len(test_i))},
        "protocol": "group-held-out; preprocessing fit on training groups only; contrastive epoch selected by validation MRR; final test group evaluated after model selection",
        "validation_model_selection": {"selected_epoch": int(model.selected_epoch_),
                                       "validation_mrr": model.validation_mrr_},
        "baseline_ridge": {"validation": ridge_val, "test": ridge_test},
        "contrastive_projector": {"validation": retrieval_metrics(val_pred, y[val_i]),
                                  "test": retrieval_metrics(test_pred, y[test_i])},
        "config": vars(a) | {"data": str(a.data), "out": str(a.out)},
        "limitations": ["Results depend on the provenance and quality of paired neural/semantic embeddings.",
                        "Paired retrieval is not evidence of arbitrary thought decoding.",
                        "Use multiple participants/sessions and pre-registered splits where available."],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
