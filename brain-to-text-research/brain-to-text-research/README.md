# Imagined speech to email prototype

This repository has one research path: recorded neural features → phoneme decoder → text, plus a small offline email drafting demo. The round-trip experiment also starts with typed text, maps it to phonemes, bootstraps recording-derived feature patches, and runs those patches through the same decoder.

**The generated feature patches are synthetic samples from recorded training data. They are not brain activity and do not show that imagined words can be decoded.** The catalog labels come from pseudo-alignments made by the same model. On 50 held-out March examples, real recordings had 43.2% word error, synthetic round trips 90.7%, and shuffled-phone controls 96.5%; no synthetic sentence was exact. This is an exploratory one-participant result.

## Run the round trip

Use Python with the packages in `requirements.txt`. Download the public T15 recordings and BIT initialization:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py --out data
python fetch_pretrained.py --out weights
```

Then run the typed-text demo or validation comparison:

```sh
python phoneme_roundtrip.py --text "I am Groot" --out results/roundtrip
python phoneme_roundtrip.py --evaluate --out results/roundtrip
```

The first run builds `results/roundtrip/catalog.pt` from training blocks. The demo writes `demo.json`; validation writes `roundtrip.json`. `--limit 10` makes an exploratory run faster. Do not interpret the synthetic score as decoding imagined speech.

The stored models are the released BIT initialization adaptation and its refined checkpoint. The checkpoint files are included under `results/`; the initialization is downloaded separately. The data downloader verifies file hashes. The neural data are public implanted-cortex recordings, not consumer EEG.

## Email demo

The drafting stage is deterministic by default and works offline:

```sh
python email_demo_server.py
```

Open http://127.0.0.1:8766. Enter decoded text as an instruction, or replay an already decoded public trial. Missing or conflicting intent details return a clarification instead of a draft. No email is sent. An optional local Qwen drafting model can be downloaded with `python fetch_pretrained.py --email-model --out weights` and loaded with `python email_demo_server.py --model weights/qwen-email`.

To decode a raw recording trial and pass the resulting text directly into the draft preview, run:

```sh
python recorded_email.py --base weights/bit-init.safetensors \
  --data data/t15.2024.03.03_imagined_50words_eval.mat --trial 0
```

The email parser was checked on a small hand-written fixture with artificial text corruption. Those results are parser checks, not validation on neural email instructions. Current recordings contain prompted sentences, not email requests, and the decoder is not reliable enough to write emails from neural activity.

## Files

- `phoneme_roundtrip.py`: catalog, synthetic feature bootstrap, decoder and validation comparison.
- `phoneme_lexicon.py`, `bit_encoder.py`, `bit_transfer.py`, `refine_neural.py`, `refine_decode.py`, `tuned_lexicon.py`: the active neural and phoneme decoding path.
- `email_pipeline.py`, `email_demo_server.py`, `dashboard/email.html`: offline intent extraction and draft preview.
- `results/roundtrip/`: generated catalog and current demo/validation output.
- `licenses/MAS-BIT-MIT.txt`: license for the included BIT encoder implementation.

The focused checks are `python -m unittest test_phoneme_roundtrip test_email_pipeline`. Torch may need a normal local terminal on macOS if its CPU runtime fails in a restricted process.

## Sources

- Kunz et al., [Inner speech in motor cortex and implications for speech neuroprostheses](https://doi.org/10.1016/j.cell.2025.06.015).
- Public dataset: [Dryad record](https://doi.org/10.5061/dryad.gf1vhhn1j).
- BIT initialization: [MAS-BIT repository](https://github.com/nptl-stanford/MAS-BIT).
