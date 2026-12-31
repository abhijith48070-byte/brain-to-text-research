# Project notes

- Focused the repository on the recording-derived phoneme feature round trip and offline email draft preview.
- Extracted phoneme inventory, pronunciation mapping, and shared text/scoring helpers from older general-purpose decoders.
- Kept the prior validation outcome visible: real-feature decoding 43.2% WER, synthetic round trip 90.7%, shuffled phones 96.5%; no synthetic sentence was exact.
- Synthetic feature sequences are bootstrap samples from training recordings, not generated neural activity. Their labels come from the same adapted BIT/CTC model used to decode them.
