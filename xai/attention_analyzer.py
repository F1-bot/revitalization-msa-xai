"""Extracts CLS-to-tokens / CLS-to-patches attention from the last transformer layer."""
from __future__ import annotations

import logging
from typing import Tuple, Optional

import numpy as np

log = logging.getLogger(__name__)


def extract_aggregate_attention(model, inputs, config) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run a forward pass with ``output_attentions=True`` and aggregate attention.

    Returns
    -------
    (text_scores, image_scores)
        Mean-over-heads attention from the CLS query to every key token
        (text: shape ``(seq_len,)``; image: shape ``(num_patches,)``).
        Either is ``None`` if the corresponding attention tensors are missing.
    """
    import torch  # local import keeps captum-free paths importable

    model.eval()
    layer_idx = config.get("xai", {}).get("attention_layer_idx", -1)

    try:
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
    except Exception:
        log.exception("Attention forward pass failed")
        return None, None

    # ---- Text self-attention ----
    text_attn_scores: Optional[np.ndarray] = None
    text_attentions = outputs.get("text_attentions")
    if text_attentions:
        last_layer = text_attentions[layer_idx]                 # (B, H, S, S)
        mean_heads = last_layer.mean(dim=1).squeeze(0)           # (S, S)
        cls_to_others = mean_heads[0, :]                         # (S,)
        text_attn_scores = cls_to_others.cpu().numpy()
    else:
        log.warning("Text attentions not returned by model.")

    # ---- Image self-attention ----
    image_attn_scores: Optional[np.ndarray] = None
    image_attentions = outputs.get("image_attentions")
    if image_attentions:
        last_layer = image_attentions[layer_idx]                 # (B, H, P+1, P+1)
        mean_heads = last_layer.mean(dim=1).squeeze(0)
        cls_to_patches = mean_heads[0, 1:]                       # drop CLS-to-CLS
        image_attn_scores = cls_to_patches.cpu().numpy()
    else:
        log.warning("Image attentions not returned by model.")

    return text_attn_scores, image_attn_scores
