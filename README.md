# Inner speech to email research prototype

[Changelog and model comparisons](CHANGELOG.md) · [BIT + Qwen dashboard](dashboard/bit.html) · [Transfer dashboard](dashboard/transfer.html)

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

To reproduce, install the dependencies and download the public recordings. The downloads total about 3.2 GB, including the transfer experiment files.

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

## Attempted-to-imagined transfer experiment

Open `dashboard/transfer.html` to compare the frozen phoneme baseline with the transfer model on two fresh evaluation blocks. December contains 15 open-vocabulary trials. March contains 50 trials from the restricted 50-word task. Both are from T15. The comparison is exploratory and cannot establish generalization to another participant.

The transfer model first trains on 200 attempted-speech trials from March. It then fine-tunes on 290 imagined-speech training trials, with 125 imagined trials reserved for validation. It uses a learned temporal convolution on 40 ms averaged features, time warping, channel masking and source replay. Session normalization uses training blocks only. Validation phoneme error selects the checkpoint. The fresh evaluation blocks are excluded from fitting and checkpoint selection.

The comparison changes several components together, so it does not isolate the effect of pretraining. Trial bootstrap intervals are descriptive and do not account for within-block correlation.

To reproduce after installing `requirements-general.txt` and running `fetch_general_data.py`, use

```sh
python transfer_phoneme.py train \
  --source data/t15.2024.03.03_attempted_50words.mat \
  --data data/t15.2024.03.03_imagined_50words.mat \
    data/t15.2024.12.15_imagined_125kwords.mat \
    data/t15.2025.01.05_imagined_125kwords.mat \
  --out results/transfer_phoneme
python transfer_phoneme.py evaluate \
  --data data/t15.2024.12.15_imagined_125kwords_eval.mat \
  --checkpoint results/transfer_phoneme/model.pt --out results/transfer_phoneme/dec
python transfer_phoneme.py evaluate \
  --data data/t15.2024.03.03_imagined_50words_eval.mat \
  --checkpoint results/transfer_phoneme/model.pt --out results/transfer_phoneme/mar
```

The baseline uses `phoneme_decoder.py evaluate` with `results/phoneme/model.pt` and the same files. Save its results under `results/fresh_baseline/dec` and `results/fresh_baseline/mar`. Then run `python export_transfer_dashboard.py`.

### Fresh evaluation results

| Held-out task | Previous phoneme model | Transfer model | Change |
|---|---:|---:|---:|
| December, open vocabulary · 15 trials | 117.3% | 113.3% | −4.1 points |
| March, 50-word task · 50 trials | 112.2% | 116.9% | +4.8 points |

The transfer model's shuffled word error was 107.1% in December and 122.8% in March. The descriptive trial-bootstrap intervals for the change were −14.3 to +6.4 points and −6.2 to +16.2 points, respectively. These intervals ignore dependence within blocks. The results do not establish an improvement or reliable decoding. The December transfer predictions scored worse than their shuffled baseline.

Inspect individual predictions in `dashboard/transfer.html`. Run a single prediction with

```sh
python transfer_phoneme.py predict --checkpoint results/transfer_phoneme/model.pt \
  --recording data/t15.2024.12.15_imagined_125kwords_eval.mat --trial 0
```

The checkpoint requires a session calibrated on training blocks. The transfer checkpoint was selected at fine-tuning epoch 5 using validation phoneme error. The fresh evaluation blocks have now been inspected, so future experiments need another untouched test set for confirmation.

## Pretrained BIT + Qwen experiment

Open [the BIT dashboard](dashboard/bit.html). This experiment loads the released T15 neural encoder and phoneme readout from [MAS-BIT's initialization](https://huggingface.co/XinjieZhang/MAS-BIT), derived from [BIT](https://github.com/yzhang511/bit). The T15 participant is the same individual in the Card and Kunz datasets, recorded in different tasks. The MIT-licensed encoder implementation is included with its [license](licenses/MAS-BIT-MIT.txt).

We average the Kunz 10 ms features into 20 ms bins, normalize each session using training blocks, and keep the first six BIT layers frozen. The last layer, output normalization and phoneme head are fine-tuned on 290 trials, with 125 validation trials. Validation phoneme error selects epoch 8. A separate local [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) scores the phoneme beam's candidate sentences. It chooses among candidates and does not write a new sentence. This is a partial BIT adaptation, not the complete MAS-BIT agent system.

### Results

| Evaluation | Earlier local phoneme | Pretrained BIT | Fine-tuned BIT | BIT beam | BIT + Qwen |
|---|---:|---:|---:|---:|---:|
| December, open-vocabulary task (15 trials) | 117.3% | 76.5% | 78.6% | 79.6% | 77.6% |
| March, 50-word task (50 trials) | 112.2% | 66.1% | 62.4% | 62.4% | 60.8% |
| January, open-vocabulary task (40 trials) | 114.3% | 114.3% | 108.4% | 110.4% | 108.4% |

Values are word error rates. Qwen and the preceding beam column use the same candidate set. The evaluation blocks were already inspected in earlier experiments, so these are exploratory comparisons. The model remains unreliable, especially on the January block. The source checkpoint's training data and possible task overlap must be considered when interpreting transfer results.

### Reproduce

Install `requirements-bit.txt` and download the public checkpoints. Qwen weights are about 1 GB and the BIT initialization is about 61 MB. Neither is bundled in the repository.

```sh
python -m pip install -r requirements-bit.txt
python fetch_general_data.py --out data
python fetch_pretrained.py --out weights --qwen
python bit_transfer.py train --base weights/bit-init.safetensors --data \
  data/t15.2024.03.03_imagined_50words.mat \
  data/t15.2024.12.15_imagined_125kwords.mat \
  data/t15.2025.01.05_imagined_125kwords.mat --out results/bit
python bit_transfer.py evaluate --base weights/bit-init.safetensors \
  --adapter results/bit/adapter.pt \
  --data data/t15.2024.12.15_imagined_125kwords_eval.mat --out results/bit/dec
python bit_rerank.py generate --base weights/bit-init.safetensors \
  --adapter results/bit/adapter.pt \
  --data data/t15.2024.12.15_imagined_125kwords_eval.mat --out results/bit/dec/candidates.json
python bit_rerank.py score --model weights/qwen-0.5b \
  --candidates results/bit/dec/candidates.json --out results/bit/dec/qwen.json
python -m unittest test_bit.py
```

Repeat evaluation and rescoring for the March and January evaluation files to regenerate all dashboard results. The language-model weight (0.3) and length bonus (2.5) were fixed for this exploratory run. Cite Zhang et al. for [BIT](https://arxiv.org/abs/2511.21740) and [MAS-BIT](https://arxiv.org/abs/2611.29457), and cite the original neural datasets.

## Liquid-inspired temporal adapter experiment

`liquid_transfer.py` adds a small residual layer after the frozen, fine-tuned BIT encoder. Its state decays with an input-dependent time constant. This is a simplified continuous-time-inspired recurrence, independent of Liquid AI's models. An equally sized control resets the state at every patch. Both use the same frozen phoneme head and training blocks.

The baseline reached 48.76% validation phoneme error. The best trained liquid and reset adapters reached 49.48% and 48.94%, respectively. Validation selected epoch zero for both, which leaves the baseline unchanged.

On 105 previously inspected evaluation trials across three sessions, the baseline word error was 86.80%. The best trained liquid adapter scored 96.10%, and the reset control scored 89.41%. Lower is better. These exploratory results do not support deploying the liquid adapter. The validation blocks were also used to select the earlier BIT checkpoint, and the evaluation blocks have been examined in prior experiments. Results come from one participant.

Reports are in [results/liquid/training.json](results/liquid/training.json) and [results/liquid/test/evaluation.json](results/liquid/test/evaluation.json). The `*_trained.pt` files contain the best nonzero epochs, while `liquid.pt` and `reset.pt` contain the validation-selected models.

### Reproduce the experiment

After preparing the BIT checkpoint, data and adapted BIT model as above, run

```sh
python liquid_transfer.py train --base weights/bit-init.safetensors \
  --bit-adapter results/bit/adapter.pt --data \
  data/t15.2024.03.03_imagined_50words.mat \
  data/t15.2024.12.15_imagined_125kwords.mat \
  data/t15.2025.01.05_imagined_125kwords.mat --out results/liquid
python liquid_transfer.py evaluate --base weights/bit-init.safetensors \
  --bit-adapter results/bit/adapter.pt --adapters results/liquid --data \
  data/t15.2024.03.03_imagined_50words_eval.mat \
  data/t15.2024.12.15_imagined_125kwords_eval.mat \
  data/t15.2025.01.05_imagined_125kwords_eval.mat --out results/liquid/test
python -m unittest test_liquid.py
```

## Refined decoder results

The [refinement dashboard](dashboard/refined.html) shows the selected offline decoder. The full [evaluation](results/refined_resume/evaluation.json) includes all predictions and controls.

| Evaluation | Trials | Word error |
|---|---:|---:|
| March, 50-word task | 50 | 23.8% |
| December, open vocabulary | 15 | 65.3% |
| January, open vocabulary | 40 | 82.5% |
| Pooled | 105 | 58.7% |

The earlier BIT beam baseline scored 86.8% on these same trials. The refined system without Qwen scored 63.6%. The pooled figure weights sessions by reference word count. The March decoder uses a vocabulary derived from the training portion of the known 50-word task. The other sessions use the general lexicon. The results do not establish open-vocabulary performance below 50%.

We compared fine-tuning depths, learning rates, training durations, attempted-speech replay, beam widths, word priors, blank biases, training-text trigrams, two Qwen sizes, model blends and minimum Bayes risk selection. The selected model fine-tunes the last three BIT layers. It combines Qwen2.5-0.5B and 1.5B scores equally and selects a sentence using expected word edit distance. Validation word error was 53.1%. The candidate oracle on the evaluation blocks was 55.0%, meaning even a perfect selector among these candidates would still make substantial errors.

These are exploratory results from one participant. The evaluation blocks had been inspected in earlier experiments. Settings in this refinement were chosen on validation blocks, which were also used during earlier BIT selection. The released initialization may have seen related data. A new participant or untouched recording day would provide stronger evidence.

### Run a prediction

Prepare the public data and weights using the earlier setup instructions. Download both language models with `python fetch_pretrained.py --qwen --qwen-15b`. The 1.5B model adds about 3 GB of downloads. The command below reads neural features from a recorded trial without reading its transcript.

```sh
python refined_predict.py \
  --base weights/bit-init.safetensors \
  --adapter results/bit/adapter.pt \
  --refined results/refined_resume/variant0.pt \
  --search results/refined_resume/decoder_search.json \
  --selection results/refined_resume/selection.json \
  --model weights/qwen-0.5b --second-model weights/qwen-1.5b \
  --data data/t15.2024.03.03_imagined_50words_eval.mat --trial 0
```

The recording must match a session with saved training calibration. This is offline decoding of a recorded speech task. It does not decode arbitrary intentions or connect to a headset.

### Reproduce the neural refinement

Starting from the earlier BIT adapter, run the focused training and lower-rate continuation. Other configurations and histories are in `results/refined*/training.json`.

```sh
python refine_neural.py --base weights/bit-init.safetensors \
  --adapter results/bit/adapter.pt --focus --epochs 24 \
  --data data/t15.2024.03.03_imagined_50words.mat \
    data/t15.2024.12.15_imagined_125kwords.mat \
    data/t15.2025.01.05_imagined_125kwords.mat --out results/refined_long
python refine_neural.py --base weights/bit-init.safetensors \
  --adapter results/bit/adapter.pt --resume results/refined_long/variant0.pt \
  --focus --epochs 24 --data data/t15.2024.03.03_imagined_50words.mat \
    data/t15.2024.12.15_imagined_125kwords.mat \
    data/t15.2025.01.05_imagined_125kwords.mat --out results/refined_resume
python -m unittest discover -p 'test_*.py'
python export_refined_dashboard.py
```

Search and scoring commands are exposed by `python refine_decode.py --help`. Export validation logits first, run `tune`, and use `validation-decode --index 12 --wide` for the selected wider search. Score those candidates with each Qwen model, blend with `blend --weight 0.5`, then run `select`. Use the saved selection for test decoding and reporting. The included JSON files retain the search results and selected settings.
