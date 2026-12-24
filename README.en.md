# plantpipe — Plant Health and Phenology from Images

*[Versão em português](README.md)*

A training pipeline for plant image classification in two tasks:

1. **Plant health diagnosis:** identifying leaf diseases and disorders.
2. **Phenology monitoring:** developmental stages and fruit condition.

The pipeline takes a dataset in "one folder per class" layout, standardizes the classes against a scientific label registry, validates and splits the data without leakage, trains a model (MobileNetV2 by default, via transfer learning), evaluates it on a held-out test set, and delivers a `.keras` file with a *model card* that has everything needed to integrate it into other systems.

The first use case is chili pepper (*Capsicum annuum*). Label registries and dataset specs already exist for bottle gourd, zucchini and papaya; the pipeline is generic for new species.

```text
download → prepare-dataset → train → evaluate → predict
            (label registry,  (stages,    (test set,    (model card,
             groups, split)    checkpoint, group CI,     integration)
                               MLflow)     reports)
```

## Repository layout

```text
├── src/plantpipe/          # Python package (CLI: plantpipe)
├── configs/
│   ├── sources/            # Where/how to download each dataset (URL, SHA-256, license)
│   ├── datasets/           # Preparation spec for each dataset
│   └── train/              # Training config for each model
├── labels/                 # Label registries per species (ids, pt-BR/en names, metadata)
├── tests/                  # Automated tests (pytest)
├── train_models.ipynb      # Full pipeline example in Python
├── data/                   # Raw and prepared data (ignored by Git)
├── runs/                   # Training runs: models and reports (ignored by Git)
├── pyproject.toml / uv.lock
└── setup_env.sh
```

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/), which installs the right Python version (3.12) and reproduces the exact versions pinned in `uv.lock`.

**Requirements:** [uv](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`), Git and, optionally, an NVIDIA GPU with a recent driver — uv installs the CUDA libraries itself (Linux only).

```bash
git clone https://github.com/your-user/plant-disease-identification.git
cd plant-disease-identification
./setup_env.sh --lang en              # environment + dev and notebook tools
./setup_env.sh --lang en --mlflow     # adds MLflow experiment tracking
./setup_env.sh --lang en --kernel     # registers the "Python (plantpipe)" Jupyter kernel
```

The script ends by checking whether TensorFlow sees the GPU. **Windows:** `uv sync --all-groups`; TensorFlow has no native GPU support on Windows — use WSL2 to train on GPU.

> TensorFlow is pinned to 2.20: in the 2.21 wheel the GPU is not detected unless `LD_LIBRARY_PATH` is set manually (the cuSOLVER path is missing from its RPATH).

## Quick start

```bash
./setup_env.sh --lang en                         # once: environment + GPU check
source .venv/bin/activate                        # optional: drops the "uv run" below

uv run plantpipe --lang en list                  # available models and latest results
uv run plantpipe --lang en run capsicum_annuum_health   # data → preparation → training → evaluation
uv run plantpipe --lang en predict capsicum_annuum_health photo1.jpg photo2.jpg
```

`plantpipe run` downloads the data if needed, prepares the dataset only when it is missing or has changed, trains and evaluates on the test set, with progress bars showing time remaining. **Between steps it asks whether to continue** (Enter = yes); answering `n` stops and prints the command to resume.

| Option | Effect |
|---|---|
| `--quick` | Quick pipeline test (1–2 epochs per stage, ~1 min), saved under `runs/_quick/` without replacing the main model |
| `-y`, `--yes` | Do not ask between steps (scripts); without an interactive terminal it never asks either |
| `--prepare` | Re-prepare the dataset even if up to date (e.g. images changed in the source folder) |
| `--track mlflow` | Also log to MLflow |
| `--set key=value` | Override the config (e.g. `--set training.batch_size=16`) |
| several names | `plantpipe run capsicum_annuum_health capsicum_annuum_phenology` trains them in sequence |

`evaluate` and `predict` accept the model name (using the latest run) or a run folder.

### Individual steps

```bash
uv run plantpipe --lang en download configs/sources/mendeley_chilli.yaml
uv run plantpipe --lang en prepare-dataset configs/datasets/capsicum_annuum_health.yaml
uv run plantpipe --lang en inspect data/prepared/capsicum_annuum_health
uv run plantpipe --lang en train configs/train/capsicum_annuum_health.yaml
uv run plantpipe --lang en evaluate capsicum_annuum_health [--dataset data/prepared/my_photos]
```

* **Language:** messages default to pt-BR; English with `--lang en`, `PLANTPIPE_LANG=en` or `LANG=en_*`.
* **Progress:** in a terminal, progress bars with estimated time remaining; in logs, one line per epoch (`PLANTPIPE_PROGRESS=0/1` forces it).
* **MLflow:** `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
* **Notebook:** `train_models.ipynb` runs the same pipeline through the Python API (in Portuguese).

## How it works

### Label registry (`labels/<species>.yaml`)

Each class has a short `snake_case` ASCII **id** (used in folders, the model and the model card), **pt-BR and English names**, **aliases** (the original folder names in the datasets) and optional scientific metadata. The structure follows references used by Embrapa (the Brazilian Agricultural Research Corporation) and international databases:

| Field | Reference |
|---|---|
| Species (`scientific_name`, `ids`) | Binomial name; [GBIF](https://www.gbif.org), [EPPO](https://gd.eppo.int), [AGROVOC](https://agrovoc.fao.org) IDs and, for Brazilian native species, [Flora e Funga do Brasil (REFLORA)](https://floradobrasil.jbrj.gov.br) |
| Stage (`stage: {scale, code}`) | **BBCH** scale by default; crop-specific scales are allowed (as Embrapa does for beans and maize) |
| Causal agent (`agent`) | Pathogen scientific name, when the dataset identifies it (as in Brazil's Agrofit registry) |
| Concept (`agrovoc`) | AGROVOC/Agrotermos URI, with official pt-BR terms |
| Category (`category`) | `healthy`, `biotic`, `abiotic`, `stage` or `condition` |

The IDs were verified against the GBIF, EPPO and AGROVOC APIs. Folder-to-alias matching ignores case, accents and separators (`White spot` = `White_Spot`); an unmatched folder stops the preparation with a suggestion of the closest id — suggestions are never applied automatically.

### Preparation (`plantpipe prepare-dataset`)

1. **Validation:** every image is fully decoded; corrupt files or formats TensorFlow cannot read are excluded.
2. **Duplicates and conflicts:** exact copies (SHA-256) within a class are removed; the same image — exact or near-identical (256-bit dHash, distance ≤ 10) — under different classes is **excluded as a label conflict**.
3. **Leakage-proof groups:** images that must stay in the same split are joined into groups:
   * **bursts** — photos from the same clock (EXIF or a `YYYYMMDD_HHMMSS` file name) at most 3 s apart;
   * **near-identical copies** (dHash);
   * **explicit groups** by regex on the path or by CSV (e.g. camera, plant, day — essential for time series).
4. **Train/val/test split** (70/15/15 by default), stratified by class without breaking groups, with a fixed seed.

The output (`data/prepared/<name>/`) holds `manifest.csv`, `excluded.csv` (with the reason for each exclusion) and `dataset.yaml`. Images are not copied.

> **Why group?** In the chili data, 64% of consecutive photos were taken less than 1 s apart — they show the same leaf. A random split puts near-copies in both train and test and inflates the metrics. The 1,842 disease images form only 477 independent groups.

### Training (`plantpipe train`)

* Configurable stages: head with a frozen backbone → fine-tuning from a given layer (BatchNorm always frozen).
* Balanced class weights, global seed, early stopping and a **checkpoint of the best `val_loss` across all stages**.
* Mixed precision on GPU; the final model is exported in float32.
* Backbones: `mobilenet_v2`, `mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_b0`.
* `preprocessing.crop_to_alpha`: for images with an alpha channel (object cut out on a transparent background), crops to the object's bounding box before resizing; recorded in the model card and applied by `evaluate` and `predict`.
* Output in `runs/<name>/<timestamp>/`: `config.yaml`, `environment.json` (versions, GPU, commit), `history.csv` (with time per epoch), `model.keras`, `model_card.json` and `eval/`.

### Evaluation (`plantpipe evaluate`)

Accuracy, balanced accuracy, macro/weighted F1, top-2 and a **95% confidence interval from a group bootstrap** — images from the same burst are not treated as independent. Produces a confusion matrix (CSV and PNG), per-class metrics, every prediction and a grid of the most confident errors (useful for reviewing labels).

### Integration (`model_card.json` and `Predictor`)

The model card defines the model's contract: RGB 224×224 float32 input with values 0–255 (normalization included in the model; bilinear resize without preserving aspect ratio; EXIF orientation not applied), softmax output, and the ordered class list with bilingual names and metadata. In Python:

```python
from plantpipe.predict import Predictor

clf = Predictor("runs/capsicum_annuum_health/20261214-135459")
for r in clf.predict(["photo.jpg"]):
    print(r["class_id"], r["name"]["en"], r["confidence"])
```

## Adding a new species

1. **Data:** put the images under `data/raw/<source>/` in one-folder-per-class layout (nested subfolders are fine). To download automatically, create `configs/sources/<source>.yaml` (see the chili one).
2. **Label registry:** copy `labels/capsicum_annuum.yaml` to `labels/<genus_species>.yaml`. Fill in the species and classes; list the exact folder names under `aliases`. Look up IDs in [GBIF](https://api.gbif.org/v1/species/match?name=), [EPPO](https://gd.eppo.int) and [AGROVOC](https://agrovoc.fao.org); for native Brazilian species, add the REFLORA ID.
3. **Spec:** copy `configs/datasets/capsicum_annuum_health.yaml` and set `name`, `source`, `labels` and `task`. For time series (e.g. a photo every 10 min), set `groups.regex` or `groups.csv` to group by camera/plant/day.
4. **Prepare and review:** `plantpipe prepare-dataset ...` and `plantpipe inspect ...`. Check `excluded.csv` and the warnings (small classes, groups with mixed labels).
5. **Train:** copy `configs/train/capsicum_annuum_health.yaml` to `configs/train/<name>.yaml`, set `name`, `dataset` and `dataset_spec`, and run `plantpipe run <name>`. Review `eval/*/errors.png`.

## Results — chili pepper (*Capsicum annuum*)

**Test** set (never seen during training or model selection), with bursts kept together. 95% CI from a group bootstrap.

| Model | Classes | Accuracy | 95% CI | Macro F1 | Balanced accuracy | Top-2 | Test groups |
|---|---|---|---|---|---|---|---|
| Health (`health`) | 6 | **93.9%** | 88.7%–97.9% | 0.929 | 93.9% | 98.9% | 69 |
| Phenology (`phenology`) | 5 | **98.1%** | 95.6%–99.6% | 0.976 | 97.2% | 100% | 117 |

* **Compared with the original notebook** (90% and 98%): those numbers came from a random split with near-copies of the same leaves in train and validation, so they are not directly comparable. The new ones are honest estimates — and the real uncertainty (CI) is wide, because the disease test set has only 69 independent groups.
* **Health model weak spot:** 15% of `cercospora_leaf_spot` images are classified as `bacterial_spot` — the same two classes that shared identical images in the original dataset.
* **Phenology:** fine-tuning made validation worse from its first epoch; the checkpoint kept the head-only model (epoch 9).
* **Overfitting:** ~99% training accuracy vs. 92–94% on validation; augmentation and dropout can be tuned in the config.
* **Reproducibility:** with the same seed, repeated runs reproduced the same test metrics.

### Other species (cucurbit and papaya dataset)

Same pipeline, with deeper fine-tuning (from layer 50, learning rate 1e-4) — the only change that improved validation in the bottle gourd experiments (57% → 65%). Cropping the leaf by its alpha channel (`preprocessing.crop_to_alpha`) did not help on this dataset, but the option remains available (off by default).

| Model | Classes | Accuracy (test) | 95% CI | Macro F1 | Top-2 | Training |
|---|---|---|---|---|---|---|
| Bottle gourd (*Lagenaria siceraria*) | 8 | 58.9% | 50.3%–66.7% | 0.467 | 85.6% | 1 min 03 s |
| Papaya (*Carica papaya*) | 6 | 68.3% | 55.6%–79.4% | 0.696 | 85.7% | 47 s |
| Zucchini (*Cucurbita pepo*) — **diagnostic only** | 8 | 78.8% | 67.2%–88.7% | 0.598 | 95.5% | 49 s |

**These models are not ready for use.** *Training* accuracy stays below ~70% (chili exceeds 95%): the model cannot separate the classes even on the data it sees, which points to unreliable labels — the same dataset has hundreds of duplicates and images filed under two diseases at once — and to visually very close classes (e.g. `alternaria_leaf_blight` vs `alternaria_leaf_blight_early` vs `fungal_damage`). Several classes have only 2–6 test images, so per-class metrics carry little information. The way forward is label curation (expert review, merging ambiguous classes) or more data, not hyperparameter tuning.

### Data quality

| Dataset | Images | Excluded | Notes |
|---|---|---|---|
| Chili — health | 1,856 | 14 | Identical images in `bacterial_spot` and `cercospora_leaf_spot`; 477 burst groups |
| Chili — phenology | 1,714 | 0 | 790 groups |
| Bottle gourd | 1,118 | 152 | 145 exact duplicates, 7 conflicts |
| Zucchini | 626 | 195 | **133 images filed under two classes at once**; `Dry_Leaf` is entirely copies of other classes; `healthy` has 6 images — not recommended for training without curation |
| Papaya | 438 | 30 | Duplicates; `bacterial_blight` drops from 33 to 11 images |

The cucurbit/papaya dataset recommends training on its augmented images; that would leak copies into the test set — the pipeline uses only the originals and augments during training. File names with epoch milliseconds in that dataset are export times, not capture times, so they are not used for grouping.

### Performance (benchmark)

NVIDIA GeForce RTX 4050 Laptop (6 GB), 16-thread CPU, TensorFlow 2.20, batch 32, 224×224 images.

| Step | Time |
|---|---|
| `prepare-dataset` (health, 1,856 images / phenology, 1,714 images) | 2 s / 2 s |
| `train` + evaluation — health (26 epochs, early stopping) | 1 min 39 s (training: 1 min 32 s) |
| `train` + evaluation — phenology (20 epochs, early stopping) | 1 min 20 s (training: 1 min 12 s) |

| Time per epoch (health, median after the 1st) | Head | Fine-tuning |
|---|---|---|
| GPU (mixed precision) | 2.7 s | 2.7 s |
| CPU (`CUDA_VISIBLE_DEVICES=-1`) | 11.5 s | 12.0 s |

The GPU is about **4.4× faster** per epoch. The first epoch of each stage takes 10–15 s (image decoding and caching, graph compilation). MobileNetV2 is small, so the GPU is underused at batch 32; larger backbones or batches widen the gap. The original notebook took 38–58 s per epoch on CPU because it decoded the images every epoch.

## Development

```bash
uv run pytest                 # tests (include tiny training runs on synthetic data)
uv run pytest -m "not slow"   # fast tests only
uv run ruff check src tests && uv run ruff format src tests
```

## Licenses

### Summary

| Component | License | Commercial use | Obligation |
| :--- | :--- | :--- | :--- |
| Code in this repository | [Apache-2.0](LICENSE) | Allowed | Keep copyright notice and NOTICE |
| Chili dataset (*Capsicum*) | CC BY 4.0 | Allowed | Attribution |
| Bottle gourd/zucchini/papaya dataset | CC BY 4.0 | Allowed | Attribution |
| MobileNetV2 weights (Keras file) | Apache-2.0 | Allowed | Attribution |
| MobileNetV2 weights (ImageNet origin) | ImageNet terms | **Restricted** | See caveat below |
| Python dependencies | Apache-2.0 / BSD / MIT / PSF / MPL-2.0 | Allowed | License notices when redistributing |

### 1. Code

Distributed under the [Apache License 2.0](LICENSE): use, modification and redistribution, including commercial, are allowed provided the copyright notice is kept; it includes an express patent grant.

### 2. Training data

The datasets are **not redistributed** in this repository — the pipeline fetches them on demand. Both are under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/), which allows use, redistribution and adaptation for any purpose, including commercial, **provided attribution is given**.

#### 2.1. Chili — leaf diseases and phenology

* **Source:** [Chili Plant Leaf Disease and Growth Stage Dataset from Bangladesh](https://data.mendeley.com/datasets/w9mr3vf56s/1)
* **DOI:** `10.17632/w9mr3vf56s.1` · Version 1, 2025-02-19
* **Authors:** Md Asraful Sharker Nirob, A K M Fazlul Kobir Siam, Prayma Bishshash, Md Assaduzzaman — Daffodil International University
* **License:** CC BY 4.0
* **Species:** *Capsicum annuum*
* **Contents:** 1,856 original disease images (6 classes) and 1,714 growth-stage images (5 classes)
* **Collection:** Charpolisha, Jamalpur (Bangladesh), Oct 2024–Feb 2025, supervised by an agricultural expert

#### 2.2. Bottle gourd, zucchini and papaya — leaf diseases

* **Source:** [A Combined Dataset of Bottle Gourd, Zucchini, and Papaya Leaf Diseases for Machine Learning and Deep Learning Applications](https://data.mendeley.com/datasets/c34t55y9gj/2)
* **DOI:** `10.17632/c34t55y9gj.2` · Version 2, 2025-12-17
* **Authors:** Md Masum Billah, Md Anisur Rahman, Mohammad Shorif Uddin — Daffodil International University and Jahangirnagar University (the package `README.txt` also lists Saifuddin Sagor, who is not on the Mendeley page)
* **License:** CC BY 4.0
* **Species:** bottle gourd (*Lagenaria siceraria*), zucchini (*Cucurbita pepo*) and papaya (*Carica papaya*)
* **Declared contents:** 2,144 original images in 23 classes (8 bottle gourd, 9 zucchini, 6 papaya), plus a separate augmented package (~1,000 per class)
* **Verified contents:** 2,182 original images (1,118 bottle gourd + 626 zucchini + 438 papaya), 38 more than declared. Captured with a SONY ALPHA 7 II, validated by 3 senior agronomists.

### 3. Pretrained weights (MobileNetV2 / ImageNet)

The models use `MobileNetV2` with `weights: imagenet`. The weights file distributed by Keras is **Apache-2.0**, but it was trained on ImageNet, whose original terms restrict use to **non-commercial research**. Academic use is fine; for commercial use, this is the dependency that needs legal review first. Each model's `model_card.json` records this caveat.

### 4. Python dependencies

Direct dependencies are permissively licensed: Apache-2.0 (TensorFlow, Keras, MLflow — optional), BSD (NumPy, pandas, scikit-learn), MIT (PyYAML, gdown), MIT-CMU (Pillow) and PSF (Matplotlib). A scan of the metadata of all 163 installed packages (including transitive dependencies, MLflow and development tools) **found no GPL, LGPL or AGPL license**, so there is no copyleft effect on this project's code.

Three components are MPL-2.0 — `tqdm` (MPL-2.0 and MIT), `certifi` and the `libzmq` bundled in `pyzmq` (`notebook` group only) — weak copyleft limited to the component's own files, with no obligation on code that merely imports them. When distributing Docker images or packaged binaries, include the dependencies' license notices.

## Credits and citation

The data is third-party work used here under CC BY 4.0. Any derived work must cite the original sources:

```bibtex
@misc{nirob2025chili,
  author       = {Nirob, Md Asraful Sharker and Siam, A K M Fazlul Kobir
                  and Bishshash, Prayma and Assaduzzaman, Md},
  title        = {Chili Plant Leaf Disease and Growth Stage Dataset from Bangladesh},
  year         = {2025},
  publisher    = {Mendeley Data},
  version      = {V1},
  doi          = {10.17632/w9mr3vf56s.1},
  howpublished = {\url{https://data.mendeley.com/datasets/w9mr3vf56s/1}}
}

@misc{billah2025combined,
  author       = {Billah, Md Masum and Rahman, Md Anisur and Uddin, Mohammad Shorif},
  title        = {A Combined Dataset of Bottle Gourd, Zucchini, and Papaya Leaf Diseases
                  for Machine Learning and Deep Learning Applications},
  year         = {2025},
  publisher    = {Mendeley Data},
  version      = {V2},
  doi          = {10.17632/c34t55y9gj.2},
  howpublished = {\url{https://data.mendeley.com/datasets/c34t55y9gj/2}}
}
```

> **About the download:** the chili data is fetched from a Google Drive mirror for bandwidth convenience (`configs/sources/mendeley_chilli.yaml`, SHA-256 checked). The content matches the *Original Dataset* packages of the DOI above, which remains the canonical source and must be cited in any derived work.
