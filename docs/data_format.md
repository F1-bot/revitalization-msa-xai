# Dataset format

The multimodal corpus shipped in this repository is a **minimal demo** used
for reproducing the paper's pipeline and visualizations. You are expected to
plug in your own corpus for serious experiments.

## CSV schema (`data/revitalize_sent_mm.csv`)

| column            | type    | description                                                        |
|-------------------|---------|--------------------------------------------------------------------|
| `id`              | int     | Row identifier.                                                    |
| `text`            | string  | Ukrainian news sentence (UTF-8).                                   |
| `image_filename`  | string  | File name inside `data/images/`.                                   |
| `sentiment_label` | string  | One of `Positive`, `Negative`, `Neutral`.                          |
| `split`           | string  | One of `train`, `validation`, `test` — used by the Dataset class.  |
| `source`          | string  | Free-form provenance tag (e.g. `OfficialChannel`, `NewsSiteY`).    |

Column names can be overridden via `config.data.*_col`.

## Images (`data/images/`)

- `image-01.png` — bridge restoration photo (paired with the positive
  sentiment example that talks about the Zdvyzh river bridge).
- `image-02.jpg` — damage photo (paired with the negative example).

Supported extensions: PNG / JPG / JPEG. The image is resized by the
Hugging Face image processor to `config.data.image_size` (default 224).

## Extending the corpus

1. Add your annotated rows to the CSV (respect the schema above).
2. Drop the images into `data/images/`.
3. Ensure every `split` value you intend to use (`train`, `validation`,
   `test`) has at least one row.
4. Re-run training: `python train.py --config config.yaml`.

## Missing images

If an image file cannot be opened, the Dataset class logs a warning and
returns a zero pixel tensor for that row — training will proceed without
crashing, but those rows will contribute no useful visual signal.
