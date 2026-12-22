# Changelog

## Refined BIT and language decoding

- Compared deeper fine-tuning, longer training, attempted-speech replay, beam search, word priors, trigram scoring, Qwen blends and minimum-risk selection.
- The selected system reached 58.7% pooled word error on 105 previously evaluated trials. The 50-word task reached 23.8%.
- Added a recorded-trial prediction command and an offline results dashboard.

## Liquid-inspired temporal adapter

- Compared an input-dependent temporal adapter with an equal-size state-reset control and the frozen adapted BIT baseline.
- Both trained adapters worsened validation phoneme error. Epoch zero was selected for both. Results and reproduction commands are in the README.

## BIT encoder and Qwen reranking

- Added the released BIT T15 neural encoder and phoneme readout, adapted from the MIT-licensed MAS-BIT initialization.
- Fine-tuned the last encoder layer, output normalization and phoneme head on the imagined-speech training blocks. The first six layers stay frozen.
- Added local Qwen2.5-0.5B candidate rescoring. Qwen ranks candidates from the neural decoder.
- Added the [BIT dashboard](dashboard/bit.html), checkpoint download script, reproducible commands and evaluation reports.

## Attempted-to-imagined transfer

- Added 200 attempted-speech trials for pretraining, followed by fine-tuning on imagined speech.
- Added a learned temporal front end, time warping, channel masking and source replay.
- Added comparisons on the December and March blocks, paired trial-bootstrap summaries and the [transfer dashboard](dashboard/transfer.html).
- The results were inconclusive. The December change was −4.1 percentage points and the March change was +4.8 points.

## Earlier local models

The original release included seven-word classification, character and phoneme decoders trained locally, and the interactive word and general-text dashboards.

## Word error rates

Lower is better. Word error rate can exceed 100% because insertions count as errors.

| Evaluation | Earlier local phoneme | Attempted transfer | Pretrained BIT | Fine-tuned BIT | BIT + Qwen |
|---|---:|---:|---:|---:|---:|
| December, open vocabulary (15 trials) | 117.3% | 113.3% | 76.5% | 78.6% | 77.6% |
| March, 50-word task (50 trials) | 112.2% | 116.9% | 66.1% | 62.4% | 60.8% |
| January, open vocabulary (40 trials) | 114.3% | — | 114.3% | 108.4% | 108.4% |

The Qwen column uses a wider candidate beam. Compare its contribution against the same beam before reranking in `results/bit/*/qwen.json`. The evaluation blocks were inspected in earlier experiments. These results are exploratory, from one participant, and do not establish reliable live decoding. The full MAS-BIT system was not reproduced.

The pretrained BIT initialization and Qwen weights are downloaded separately using `fetch_pretrained.py`. See [README](README.md) for setup, citations and limitations.
