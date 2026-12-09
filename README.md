# AWTrack

**AWTrack: A Unified Camera-Only Multi-Object Tracking Framework for Adverse Weather Conditions**

This repository contains the research implementation and experimental workflow for AWTrack, a camera-only multi-object tracking framework built around YOLOX-X and ByteTrack.

The project explores tracking under six visual conditions:

- Clean
- Rain
- Fog
- Snow
- Haze
- Night

The AWTrack components include:

- **WCM** — Weather Condition Module
- **Generalized ALD** — Adaptive Low-pass Downsampling
- **Multi-condition DSL** — Degradation Suppression Learning

> **Research status:** This repository is being organized for research-code release. Please check the implementation and documentation before treating the current files as a fully reproducible release. Experimental results and model checkpoints are intentionally not included in this initial repository.

## Repository structure

```text
AWTrack/
├── README.md
├── .gitignore
├── requirements.txt
├── notebook/
├── scripts/
```

## Method overview

AWTrack uses a YOLOX-X detection backbone and a ByteTrack-based tracking pipeline. Its proposed modules address adverse-weather feature representation and degradation suppression.

The training setup considers clean and synthetically degraded versions of the same underlying sequences. The six conditions are Clean, Rain, Fog, Snow, Haze, and Night.

### Dataset split

The current MOT17 sequence-level split is:

- Train/validation sequences: MOT17-02, MOT17-04, MOT17-05, MOT17-09, MOT17-10.
- Held-out test sequences: MOT17-11, MOT17-13.

For the five train/validation sequences, the first half of each sequence is used for training and the second half for validation. The two held-out sequences are reserved for final test evaluation and must not be used for training or model selection.

## Repository contents

- `notebook/` — Jupyter notebook documenting the experimental workflow.
- `scripts/` — data preparation, model, training, evaluation, and utility scripts.
- `data/README.md` — dataset setup guidance.
- `docs/` — methodology and usage documentation.
- `third_party/README.md` — external project references and attribution notes.

## Installation

Use a Python environment compatible with the versions of PyTorch, CUDA, YOLOX, and ByteTrack used in your experiments.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

YOLOX, ByteTrack, and TrackEval may require separate installation or setup. See [`third_party/README.md`](third_party/README.md).

> The dependency list is an initial baseline derived from the project's environment-check script. Verify it against the complete scripts and notebook before claiming a clean installation on a new machine.

## Dataset preparation

Read [`data/README.md`](data/README.md) and [`docs/dataset.md`](docs/dataset.md) before running data-preparation scripts.

The MOT17 dataset itself and generated weather images are not included in this repository. Users must obtain the dataset from its official source and follow its terms of use.

## Training

Training workflow notes are in [`docs/training.md`](docs/training.md). Review the paths and configuration values in the scripts before running them; local machine paths from the original experiments may need to be changed.

## Evaluation

Evaluation instructions and the separation between validation and held-out test evaluation are described in [`docs/evaluation.md`](docs/evaluation.md).

The held-out MOT17-11 and MOT17-13 sequences are reserved for final evaluation. Do not use their results to select training settings or tune the model.

## Results and checkpoints

This initial repository release does not include:

- Dataset files or generated augmented images
- Pretrained weights or trained checkpoints
- Large tracking output directories
- Experiment logs or result dumps

These artifacts can be stored separately and added later if appropriate.

## Figures

Place approved architecture and methodology diagrams in `docs/figures/`. Ensure each figure matches the final implementation and paper.

## Citation

Citation information will be added when the publication details are finalized. Until then, please refer to the project title above.

## Acknowledgements

AWTrack builds upon and uses components from YOLOX, ByteTrack, and TrackEval. See [`third_party/README.md`](third_party/README.md) and the respective upstream projects for their licenses and citation requirements.
