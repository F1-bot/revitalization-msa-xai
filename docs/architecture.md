# Architecture

```
                ┌────────────────────┐
    text ─────► │  BERT (text enc.)  │ ──► CLS₍t₎ ─┐
                └────────────────────┘             │  concat
                                                   ├────────► Linear ► ReLU ► Dropout ► Linear
                ┌────────────────────┐             │                                     │
    image ────► │  ViT (image enc.)  │ ──► CLS₍i₎ ─┘                                     ▼
                └────────────────────┘                                        logits ∈ ℝ³ (Pos/Neg/Neu)
```

- **Text encoder.** By default `bert-base-multilingual-cased`; Ukrainian
  support is required for this dataset, so `bert-base-uncased` (English-only)
  is intentionally *not* used.
- **Image encoder.** `google/vit-base-patch16-224-in21k` — 14×14 = 196 patches
  of 16×16 pixels from a 224×224 image.
- **Fusion.** Concatenation of both CLS tokens (768 + 768 = 1 536). A small
  classifier head projects the fused vector to three sentiment classes.
- **Loss.** Cross-entropy on the valid labels; rows with label `-1` are
  filtered out (e.g. if the label is missing).

## XAI methods implemented

### 1. Integrated Gradients (`xai/gradient_explainer.py`)

- **Text:** `LayerIntegratedGradients` attached to the word embedding layer
  of BERT. Baseline = PAD-token embeddings. Contributions are summed across
  the embedding dimension and L2-normalised, yielding a `(seq_len,)` vector.
- **Image:** `IntegratedGradients` on pixel values. Baseline = zeros.
  Contributions are summed over the channel dimension, yielding an `(H, W)`
  heatmap.
- Both use `n_steps = config.xai.ig_steps` (default 50).

### 2. Attention aggregation (`xai/attention_analyzer.py`)

- Runs the model with `output_attentions=True` and reads the last
  transformer layer of each encoder.
- For the text encoder: attention from the CLS query to every token,
  averaged over heads.
- For the ViT encoder: attention from the CLS query to every image patch,
  averaged over heads.

### 3. Etalon (reference) explanation (`generate_etalon.py`)

Hand-authored ground-truth explanation expressed as keyword-based levels for
text and patch-grid regions for images. Used as the "gold" signal that XAI
methods are compared against.

## Visualization

The renderer in `utils/visualization.py` aggregates sub-word token scores
into words using `offset_mapping`, colours each word by the viridis colormap,
and overlays image heatmaps at patch resolution. The output is a
side-by-side figure with one panel per modality.
