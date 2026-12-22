"""Research baseline for Stanford T12 imagined-sentence recordings."""
import argparse
import json
import random
import re
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

ALPHABET = " abcdefghijklmnopqrstuvwxyz"
BLANK = len(ALPHABET)

def normalize(s):
    return " ".join(re.sub("[^a-z ]", " ", str(s).lower()).split())

def matlab_string(x):
    while isinstance(x, np.ndarray):
        x = x.reshape(-1)[0] if x.size else ""
    return str(x)

def read_trials(path, stride=4):
    d = loadmat(path, variable_names=["sentenceFeatures", "sentenceText", "goTrialEpochs", "blockNum", "binSize"])
    texts = [normalize(matlab_string(v)) for v in d["sentenceText"].ravel()]
    features = d["sentenceFeatures"].ravel()
    starts = d["goTrialEpochs"][:, 0].astype(int) - 1
    blocks = d["blockNum"].ravel()[starts]
    result = []
    for x, text, block in zip(features, texts, blocks):
        x = np.asarray(x, dtype=np.float32)
        if not text or x.ndim != 2:
            continue
        # Average consecutive 20 ms bins. Drop incomplete final group.
        n = len(x) // stride
        x = x[:n*stride].reshape(n, stride, -1).mean(axis=1)
        # Signed log reduces extreme spike-power values.
        x = np.sign(x) * np.log1p(np.abs(x))
        y = [ALPHABET.index(c) for c in text]
        required = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        if len(x) >= required:
            result.append((x, text, int(block)))
    return result

class Decoder(nn.Module):
    def __init__(self, features=512, hidden=96, classes=BLANK+1):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(features, 128), nn.LayerNorm(128), nn.GELU())
        self.rnn = nn.GRU(128, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.15)
        self.out = nn.Linear(hidden*2, classes)

    def forward(self, x, lengths):
        x = self.project(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = pad_packed_sequence(h, batch_first=True)
        return self.out(h).log_softmax(-1).transpose(0, 1)

def batch(items, mean, std):
    xs = [torch.from_numpy((x-mean)/std) for x, _, _ in items]
    ys = [torch.tensor([ALPHABET.index(c) for c in s], dtype=torch.long) for _, s, _ in items]
    return (pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
            torch.cat(ys), torch.tensor([len(y) for y in ys]))

def greedy(logp, lengths):
    paths = logp.argmax(-1).T.cpu().numpy()
    out = []
    for path, n in zip(paths, lengths):
        chars, prev = [], -1
        for token in path[:int(n)]:
            if token != prev and token != BLANK:
                chars.append(ALPHABET[token])
            prev = token
        out.append(normalize("".join(chars)))
    return out

def edit(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]

def metrics(ref, pred):
    return {"word_error_rate": sum(edit(a.split(), b.split()) for a,b in zip(ref,pred)) /
            sum(len(a.split()) for a in ref),
            "character_error_rate": sum(edit(a,b) for a,b in zip(ref,pred)) /
            sum(len(a) for a in ref)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--pretrain-epochs", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    train = read_trials(args.data / "t12.2023.11.28_imagined_50words.mat")
    test = read_trials(args.data / "t12.2023.11.28_imagined_50words_eval.mat")
    assert set(b for _,_,b in train).isdisjoint(set(b for _,_,b in test)), "Blocks overlap"
    all_x = np.concatenate([x for x,_,_ in train])
    mean, std = all_x.mean(0), all_x.std(0).clip(1e-4)
    del all_x
    model = Decoder(train[0][0].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.CTCLoss(blank=BLANK, zero_infinity=False)
    history = []
    source_history = []
    source = []
    if args.pretrain_epochs:
        source = read_trials(args.data / "t12.2023.11.28_attempted_50words.mat")
    phases = [(source, args.pretrain_epochs, source_history), (train, args.epochs, history)]
    for phase_data, phase_epochs, phase_history in phases:
      for epoch in range(phase_epochs):
        model.train()
        order = list(range(len(phase_data))); random.shuffle(order)
        losses = []
        for start in range(0, len(order), args.batch_size):
            items = [phase_data[i] for i in order[start:start+args.batch_size]]
            x, lengths, y, yl = batch(items, mean, std)
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y, lengths, yl)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite CTC loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))
        phase_history.append(float(np.mean(losses)))
        if (epoch+1) % 10 == 0:
            print(f"{'source' if phase_data is source else 'target'} epoch {epoch+1}: loss {phase_history[-1]:.4f}", flush=True)
    model.eval()
    pred = []
    with torch.no_grad():
        for start in range(0, len(test), args.batch_size):
            x, lengths, _, _ = batch(test[start:start+args.batch_size], mean, std)
            pred.extend(greedy(model(x,lengths), lengths))
    ref = [s for _,s,_ in test]
    # Permute predictions to test whether outputs are tied to the correct trial.
    shuffled = pred.copy()
    random.Random(args.seed).shuffle(shuffled)
    report = {"scope": "T12, same session, 50-word prompted imagined sentences; greedy character CTC",
              "seed": args.seed, "epochs": args.epochs, "train_trials": len(train),
              "pretrain_epochs": args.pretrain_epochs, "source_trials": len(source),
              "source_training_loss": source_history,
              "test_trials": len(test), "train_blocks": sorted(set(b for _,_,b in train)),
              "test_blocks": sorted(set(b for _,_,b in test)), "metrics": metrics(ref,pred),
              "shuffled_prediction_baseline": metrics(ref,shuffled), "training_loss": history,
              "examples": [{"reference": a, "prediction": b} for a,b in list(zip(ref,pred))[:20]]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"report.json").write_text(json.dumps(report, indent=2))
    torch.save({"model": model.state_dict(), "mean": torch.from_numpy(mean),
                "std": torch.from_numpy(std), "features": train[0][0].shape[1]},
               args.out/"decoder.pt")
    print(json.dumps({k:report[k] for k in ["train_trials","test_trials","metrics","shuffled_prediction_baseline"]},indent=2))

if __name__ == "__main__":
    main()
