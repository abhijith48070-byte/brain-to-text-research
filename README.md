# Inner speech to email research prototype

This project explores the first part of the goal: decode intentionally imagined speech from public implanted neural recordings, then pass decoded text to an optional email-drafting model.

**It is an offline research prototype. It cannot read arbitrary thoughts or write arbitrary emails from brain signals.** The sentence experiment uses one participant, one session and a prompted 50-word vocabulary. The email step requires an optional API call and has not been validated on neural email instructions. No emails are sent.

## What is included

- `decoder.py` trains a character-level neural CTC decoder and optionally pretrains on attempted speech.
- `word_decoder.py` trains a restricted-vocabulary word-level CTC decoder.
- `transfer.py` compares attempted speech, silent reading and combined training on a separate seven-word experiment.
- `isolated_demo.py` trains and runs a held-out seven-word classifier.
- `rescore.py` compares greedy word decoding with a bigram language model.
- `demo.py` decodes a held-out recording. An optional flag requests a draft from an external language model.
- `fetch_data.py` downloads the exact public files and verifies their SHA-256 checksums.
- `results/` contains measured reports and trained sentence-decoder checkpoints.

## Run locally

Use a Python environment supported by PyTorch. The tested package versions are listed in `requirements-tested.txt`. From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py data
OPENBLAS_NUM_THREADS=1 python transfer.py --data data --out results/transfer.json
python decoder.py --data data --out results --epochs 60
python decoder.py --data data --out results/transfer_sentence --pretrain-epochs 20 --epochs 60
python word_decoder.py --data data --out results/word --epochs 40
python demo.py --checkpoint results/word/decoder.pt --trial 0
```

The download is roughly 250 MB. Training runs on CPU. On some restricted macOS execution environments PyTorch's CPU runtime may fail to initialize. Run from a normal local terminal if that happens.

## Drafting

The public recordings contain short prompted sentences and do not contain email instructions. The decoder cannot invent missing names, dates or purposes. To try the drafting component independently, supply an example instruction:

```sh
export OPENAI_API_KEY="your-key"
python demo.py --instruction "Write an email to my professor asking for an extension until Friday" --draft
```

The key is read from the environment. The `--draft` flag sends the supplied or decoded text and optional `--context` to the OpenAI API and may incur charges. Omit it to keep the experiment local. You can specify `--model` to choose an available Responses API model. This API path was not tested with a live key. It generates text only and never sends email.

## Experimental design

The sentence files contain 200 training and 100 evaluation trials from T12 on 2023-11-28, with disjoint blocks. Features are averaged in groups of four 20 ms bins, signed-log transformed and normalized using imagined training data only. The decoder uses a two-layer bidirectional GRU and CTC loss. Decoding is greedy without a language model. This differs from Stanford's phoneme decoder and language-model beam search.

The character comparison uses 60 imagined-speech epochs with or without 20 extra attempted-speech epochs. The extra training compute is a confound. The evaluation blocks are held out from training. One train sentence also appears in evaluation, so this is not a perfectly disjoint text split. The word model uses only vocabulary seen in its training set.

The separate isolated-word study uses T12 recordings from 2023-08-15. It compares weighted ridge classifiers on seven words, holding out one imagined-speech block at a time. Source conditions are silent reading and attempted speech. Training-domain centering and scaling use training data only. Each condition uses a fixed total sample weight. Results average overlapping folds and are exploratory, with one participant and one session. Reading may reflect visual processing or eye movement. No causal claim about inner speech follows from these scores.

## Limitations and next research steps

- Check word error rate and character error rate alongside shuffled-prediction baselines. Word error rate can exceed 100% because insertions count.
- A single participant and session cannot establish generalization. Repeat across sessions and participants where data allow.
- The sentence and isolated-word experiments use different sessions. Their results do not demonstrate that reading pretraining improves the sentence decoder.
- The optional drafting model is separate from the neural decoder. Evaluate intent, recipient, dates and invented details on a future consented instruction dataset.
- Never use a predicted instruction to send an email automatically. This prototype only returns drafts.
- Assess novelty against prior literature before making a publication claim.

## Sources

Kunz et al., *Inner speech in motor cortex and implications for speech neuroprostheses*, Cell (2025).

- Paper https://doi.org/10.1016/j.cell.2025.06.015
- Original dataset https://doi.org/10.5061/dryad.gf1vhhn1j
- Official analysis https://github.com/nptl-stanford/inner_speech
- Download mirror https://huggingface.co/datasets/raei/Kunz-2025-InnerSpeechMotorCortexImplicationsSpeechNeuroprostheses

The original dataset is released under CC0. Please cite the authors and handle neural recordings responsibly.

## Measured results

These are exploratory results from the included runs, not a replication of Stanford's published accuracy.

| Experiment | Held-out result |
|---|---:|
| Seven-word classifier, held-out block 25, attempted + reading source | 55.1% accuracy (49 trials) |
| Seven-word cross-validation, one target training block, target only | 43.4% mean accuracy |
| Same folds, attempted + reading source | 59.4% mean accuracy |
| Character CTC, imagined only | 102.5% word error rate |
| Character CTC, attempted pretraining | 101.7% word error rate |
| Word CTC, greedy | 92.1% word error rate |
| Word CTC, bigram beam | 92.9% word error rate |

The sentence results are too poor for reliable email instructions. The reading comparison is a separate seven-word classification experiment. The sentence evaluation set was inspected while developing the prototype, so a fresh holdout is needed for a confirmatory result.

Additional commands

```sh
OPENBLAS_NUM_THREADS=1 python isolated_demo.py train --data data --out results
OPENBLAS_NUM_THREADS=1 python isolated_demo.py predict --data data --out results --trial 0
python rescore.py --data data --checkpoint results/word/decoder.pt --out results/word/rescore.json
python -m unittest test_prototype.py
```

The isolated demo predicts one of seven words from a held-out trial and prints the reference for evaluation. The sentence demo may return empty or incorrect text. These are research outputs and must not be used as reliable commands.

## Interactive workbench

The included dashboard opens without installing packages. From this directory, run

```sh
python3 dashboard_server.py
```

Open http://127.0.0.1:8765 in your browser. Use `--port 8766` to choose another port. You can also open `dashboard/index.html` directly for the offline experience.

The left panel displays real held-out trials from one participant. The heatmap shows the binned threshold-count channels over 500 ms. The classifier also uses spike-power features, which are omitted from the heatmap. Decision scores rank seven words and are not probabilities. Reveal the reference to check each prediction.

The right panel accepts manually supplied concepts and produces a local template draft for the three example intentions. It does not infer email concepts from these recordings. Custom combinations outside the templates require the optional drafting model.

For optional AI drafting, set `OPENAI_API_KEY` in your environment before starting the server. You may set `OPENAI_MODEL` to a model available to your API account. The default is `gpt-4.1-mini`. Select the AI checkbox and click Generate to send the entered concepts to the OpenAI API. API usage may incur charges. No email is sent.

The dashboard includes a precomputed export. To regenerate it after training, use the Python environment with NumPy, SciPy, scikit-learn and joblib installed, then run

```sh
python export_dashboard.py --data data --model results/word_classifier.joblib --out dashboard/neural-data.js
```

The reported transfer averages use overlapping folds and one participant. A future test of the proposed email workflow needs consented neural recordings paired with intended concepts and independent evaluation sessions.

## Seven-word codebook bridge

The dashboard now lets you add each displayed trial's predicted word to a sequence. Select **Use sequence** to map those words through the editable codebook into the drafting stage. Select **Generate draft** to create a template draft, or opt into AI drafting.

The seven default assignments are ban → email, choice → professor, day → her class, feel → ask, kite → available slots, though → request meeting, and were → assignment extension. These are arbitrary demonstration codes. The participant was never trained to use these meanings. **Load example sequence** selects predictions from separate trials to illustrate the connection. It does not represent a continuous recording or a genuine decoded intention.

Run the offline interaction checks with `node test_workbench.js` and the Python checks with `python3 -m unittest test_dashboard.py`.

## General imagined-speech experiment

Open `dashboard/general.html` for the measured held-out comparison. The earlier word demo remains available from that page.

Two neural decoders are included. The character CTC model predicts letters, spaces and apostrophes, with greedy and training-text trigram beam decoding. The phoneme CTC model predicts speech sounds and word boundaries, then searches a CMU pronunciation lexicon using English word frequencies and training-transcript bigrams. Its session-specific normalization is fitted only on training blocks. A new session requires its own calibration; the included phoneme checkpoint rejects unknown sessions.

The experiment uses participant T15's March 2024 50-word session and December 2024 and January 2025 open-vocabulary sessions. The last block or blocks of each training file are held out for validation. January evaluation blocks are excluded from training and validation. This is a within-participant, partly within-session evaluation. The character model uses pooled training normalization; the phoneme model uses session-specific normalization. Neither model has demonstrated generalization to a new person, a new recording setup, or free-form concepts.

To reproduce, install the dependencies and download the public recordings. The downloads total about 2.5 GB.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-general.txt
python fetch_general_data.py --out data
python general_decoder.py train --data \
  data/t15.2024.03.03_imagined_50words.mat \
  data/t15.2024.12.15_imagined_125kwords.mat \
  data/t15.2025.01.05_imagined_125kwords.mat \
  --out results/general --epochs 60
python phoneme_decoder.py train --data \
  data/t15.2024.03.03_imagined_50words.mat \
  data/t15.2024.12.15_imagined_125kwords.mat \
  data/t15.2025.01.05_imagined_125kwords.mat \
  --out results/phoneme --epochs 60
python general_decoder.py evaluate \
  --data data/t15.2025.01.05_imagined_125kwords_eval.mat \
  --checkpoint results/general/model.pt --out results/general
python phoneme_decoder.py evaluate \
  --data data/t15.2025.01.05_imagined_125kwords_eval.mat \
  --checkpoint results/phoneme/model.pt --out results/phoneme
python export_general_dashboard.py
python -m unittest test_general.py test_dashboard.py
```

To decode a single recording without supplying a transcript:

```sh
python phoneme_decoder.py predict --checkpoint results/phoneme/model.pt \
  --recording data/t15.2025.01.05_imagined_125kwords_eval.mat --trial 0
```

Inputs must be matching intracortical features at the original 10 ms bin resolution. These models cannot receive signals from your browser or a consumer EEG headset. The phoneme decoder uses a frequency-ranked 75,000-word list intersected with CMU pronunciations, so it can miss names and uncommon words. The character model can spell new words but can also produce nonsense. Word error rate counts substitutions, insertions and deletions and can exceed 100%. A language model may produce plausible text unsupported by the signal.

### Measured general-text results

On 40 held-out January trials from blocks 8 and 9, the character model had 102.8% word error rate with greedy decoding and 102.0% with the trigram beam. Its shuffled-prediction baseline was 101.6%. The phoneme and lexicon model had 114.3% word error rate versus 118.7% when predictions were shuffled.

These results do not establish reliable sentence decoding. The models overfit a small training set and can produce nonsense or plausible but incorrect text. The official Stanford study used a more extensive training setup. A useful next experiment needs substantially more paired recordings and transcripts, followed by independent-session evaluation.
