# Dataset and model provenance

This repository does not bundle the public EEG dataset itself. The Neural Lab retrieves BCI Competition IV 2a / BNCI2014-001 through MOABB when the experiment is run.

## Public EEG motor-imagery data

- Dataset: BCI Competition IV, dataset 2a (BNCI2014-001).
- Access: MOABB `BNCI2014_001` dataset wrapper.
- Task: prompted motor imagery (left hand, right hand, both feet, tongue).
- Participants and sessions: consult the dataset's official documentation and the metadata returned by the installed MOABB version; the app displays the sessions used for each run.
- Official dataset competition page: https://www.bbci.de/competition/iv/
- MOABB dataset documentation: https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html
- MOABB project: https://github.com/NeuroTechX/moabb

The dataset is not redistributed here. Users are responsible for reviewing the original dataset terms and citing the dataset publication/competition source.

## Brain-to-Text implanted-cortex recordings

The original Brain-to-Text experiment uses public implanted-cortex recordings described in its preserved project documentation. These recordings are not scalp EEG. Follow the original dataset source and its access terms; no neural recordings are included in this repository.

## Pretrained models and checkpoints

The original Brain-to-Text project documentation identifies the BIT initialization source and the included adaptation/refinement checkpoints. The upstream model's terms apply independently of this repository's license. Check upstream provenance before redistributing, modifying, or using pretrained weights commercially.

## Synthetic data

Synthetic signals and synthetic feature patches are software tests only. They must not be reported as neural recordings or as evidence of decoding human brain activity.
