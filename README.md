# Explainable AI for Multimodal Sentiment Analysis of Revitalization Narratives

Code and data accompanying the paper *"Explainable artificial intelligence
for multimodal sentiment analysis in revitalization project management"*
(**Radioelectronic and Computer Systems**, 2025, no. 4).

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytorch](https://img.shields.io/badge/pytorch-2.x-ee4c2c)
![transformers](https://img.shields.io/badge/transformers-4.30%2B-yellow)
![license](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="examples/xai_explanation.png" width="46%" alt="Algorithmic XAI explanation"/>
  <img src="examples/etalon_explanation.png" width="46%" alt="Etalon reference explanation"/>
</p>

---

## 🇺🇦 Короткий опис

Репозиторій містить код та мінімальні дані для відтворення експериментів зі
статті про застосування методів пояснюваного штучного інтелекту (XAI) до
мультимодального аналізу тональності україномовних новин про проєкти
ревіталізації (відновлення мостів, житла, інфраструктури після руйнувань).

Модель об'єднує **BERT** (текст) та **Vision Transformer** (зображення) через
конкатенацію CLS-токенів і класифікує тональність (позитивна / негативна /
нейтральна). Для інтерпретації рішень використовуються два додаткові методи
XAI: **Integrated Gradients** та агрегація **механізму уваги**. Обидва
порівнюються з вручну розміченим **еталонним поясненням**.

Детальна документація англійською — нижче.

---

## Table of contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Configuration](#configuration)
- [Trained weights](#trained-weights)
- [Reproducing figures](#reproducing-figures)
- [Citing this work](#citing-this-work)
- [License](#license)
- [Authors](#authors)

## Overview

The model predicts sentiment (positive / negative / neutral) from a
`(text, image)` pair and is interpreted with two complementary XAI methods:

| Modality | Method                              | Output                         |
|----------|-------------------------------------|--------------------------------|
| Text     | Layer-Integrated Gradients on word embeddings | Per-token / per-word scores |
| Text     | CLS→tokens attention, last layer    | Per-token attention            |
| Image    | Integrated Gradients on pixel values | Per-pixel heatmap `(H, W)`    |
| Image    | CLS→patches attention, last layer   | Per-patch heatmap              |

A hand-authored **etalon** explanation (`generate_etalon.py`) serves as a
reference "gold" signal that XAI methods are evaluated against. Fidelity is
measured as the drop in model accuracy after removing the top 15 % most
important features according to each method — see
[`plot_fidelity.py`](plot_fidelity.py) and the paper's Figure 3.

See [`docs/architecture.md`](docs/architecture.md) for the full architecture
description and [`docs/paper.md`](docs/paper.md) for publication metadata.

## Repository structure

```
.
├── config.yaml              # Single source of truth for model, data, training, XAI
├── train.py                 # Train the multimodal sentiment model
├── explain.py               # Generate IG + attention explanations for a single sample
├── generate_etalon.py       # Build the hand-authored reference explanation
├── plot_fidelity.py         # Reproduce the paper's fidelity bar chart
│
├── data_handling/           # Dataset class + HF tokenizer / image processor loaders
├── models/                  # MultimodalSentimentModel (BERT + ViT + classifier)
├── xai/                     # Integrated Gradients + attention extractors
├── utils/                   # Config loader + visualization renderer
│
├── data/
│   ├── revitalize_sent_mm.csv  # Demo corpus (train/validation/test splits)
│   └── images/                 # image-01.png, image-02.jpg
│
├── examples/                # Pre-computed sample explanations used in this README
├── docs/                    # paper.md, architecture.md, data_format.md
└── results/                 # Runtime outputs (gitignored except .gitkeep)
    ├── model_checkpoints/
    └── explanations/
```

## Installation

**Prerequisites:** Python 3.10 or newer. A CUDA-capable GPU is strongly
recommended for training (falls back to CPU automatically).

```bash
# Clone
git clone https://github.com/<your-org>/revitalization-msa-xai.git
cd revitalization-msa-xai

# Create a virtual environment
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

The first run will download the pretrained BERT and ViT weights from the
Hugging Face Hub (~1 GB).

## Quick start

### 1. Train

```bash
python train.py --config config.yaml
```

Checkpoints are saved to `results/model_checkpoints/best_model_epoch_{N}.pt`
whenever validation F1 improves. Every setting (batch size, learning rate,
encoder choice, etc.) is driven by [`config.yaml`](config.yaml).

### 2. Explain a single sample

```bash
python explain.py \
    --config config.yaml \
    --checkpoint results/model_checkpoints/best_model_epoch_1.pt \
    --data_index 0 \
    --split test
```

The rendered figure is written to
`results/explanations/explanation_word_<image>_pred<class>.png`.

### 3. Build the etalon reference

```bash
python generate_etalon.py \
    --config config.yaml \
    --image data/images/image-01.png \
    --output results/explanations/ETALON_explanation.png
```

The manually defined importance levels live inside the script
(`ETALON_TEXT_LEVELS`, `ETALON_IMAGE_LEVELS`). Modify them to author new
reference explanations for additional samples.

### 4. Reproduce the fidelity bar chart (paper Figure 3)

```bash
python plot_fidelity.py --output results/figures/figure3_fidelity.png
```

## Dataset

The repository ships with a **minimal demo corpus** (two samples × three
splits) that is sufficient to exercise the full pipeline end-to-end. Replace
`data/revitalize_sent_mm.csv` and the contents of `data/images/` with your
own annotated data to run real experiments — see
[`docs/data_format.md`](docs/data_format.md) for the schema.

## Configuration

All runtime parameters live in [`config.yaml`](config.yaml). The most useful
knobs:

| Key                         | Default                                   | Notes |
|-----------------------------|-------------------------------------------|-------|
| `model.text_encoder`        | `bert-base-multilingual-cased`            | Must support Ukrainian. |
| `model.image_encoder`       | `google/vit-base-patch16-224-in21k`       | Must expose `last_hidden_state` + attentions. |
| `data.max_length`           | `128`                                     | Tokenizer context. |
| `data.image_size`           | `224`                                     | Must match the ViT encoder. |
| `training.batch_size`       | `16`                                      | Lower if you hit GPU OOM. |
| `training.learning_rate`    | `2e-5`                                    | AdamW. |
| `training.epochs`           | `5`                                       | |
| `xai.ig_steps`              | `50`                                      | Steps for Integrated Gradients. |
| `xai.attention_layer_idx`   | `-1`                                      | Transformer layer to read attentions from. |

## Trained weights

Model checkpoints (~750 MB) are **not** tracked in this repository. To obtain
weights compatible with `explain.py`:

- **Option A — train locally:** run `train.py` on your corpus.
- **Option B — release artifact:** download a pretrained checkpoint from the
  repository's GitHub Releases (once published) or from the Hugging Face Hub.

## Reproducing figures

| Figure / artifact                       | Command |
|-----------------------------------------|---------|
| Etalon explanation (manual reference)   | `python generate_etalon.py` |
| Algorithmic explanation (IG + attention)| `python explain.py --checkpoint ...` |
| Fidelity bar chart (paper Fig. 3)       | `python plot_fidelity.py --output fig3.png` |

## Citing this work

If you use this code or the accompanying data, please cite the paper:

```bibtex
@article{dolhopolov2025xaimsa,
  title   = {Explainable artificial intelligence for multimodal sentiment analysis
             in revitalization project management},
  author  = {Dolhopolov, Serhii and Riabchun, Yuliia and
             Delembovskyi, Maksym and Molodid, Oleksandr},
  journal = {Radioelectronic and Computer Systems},
  year    = {2025},
  number  = {4},
  url     = {https://nti.khai.edu/ojs/index.php/reks/article/view/reks.2025.4.07/2946}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is also provided.

## License

Released under the [MIT License](LICENSE).

## Authors

- **Serhii Dolhopolov** · [ORCID 0000-0001-9418-0943](https://orcid.org/0000-0001-9418-0943) · PhD student, Department of Information Technologies, KNUCA
- **Yuliia Riabchun** · [ORCID 0000-0002-8320-4038](https://orcid.org/0000-0002-8320-4038) · PhD, Associate Professor, Department of Information Technologies, KNUCA
- **Maksym Delembovskyi** · [ORCID 0000-0002-6543-0701](https://orcid.org/0000-0002-6543-0701) · PhD, Associate Professor, Department of Cybersecurity and Computer Engineering, KNUCA
- **Oleksandr Molodid** · [ORCID 0000-0001-8781-6579](https://orcid.org/0000-0001-8781-6579) · DSc, Professor, Department of Construction Technologies, Kyiv National University of Civil Engineering and Architecture

Issues and pull requests are welcome.
