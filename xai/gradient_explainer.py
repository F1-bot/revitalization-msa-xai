"""Integrated Gradients explainers for the multimodal sentiment model."""
from __future__ import annotations

import logging
from typing import Tuple, Optional

import numpy as np
import torch
from captum.attr import IntegratedGradients, LayerIntegratedGradients

log = logging.getLogger(__name__)


def explain_with_ig(
    model,
    inputs,
    target_class_index: int,
    config,
    device,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute Integrated Gradients attributions for text and image modalities.

    Text attributions use ``LayerIntegratedGradients`` pointed at the word
    embedding layer (baseline = PAD-token embeddings). Image attributions use
    plain ``IntegratedGradients`` on pixel values (baseline = zeros).

    Returns
    -------
    (text_attr, image_attr)
        ``text_attr`` has shape ``(seq_len,)``; ``image_attr`` has shape
        ``(H, W)``. Either entry is ``None`` if its computation failed.
    """
    model.eval()
    model.zero_grad()

    text_explanation: Optional[np.ndarray] = None
    image_explanation: Optional[np.ndarray] = None

    # -------------------- Text: LayerIG on word embeddings --------------------
    try:
        log.info("Computing text LayerIntegratedGradients...")

        def forward_func_for_text_embeds(text_embeds, pixel_values_arg, attention_mask_arg):
            """Score the target class given perturbed text embeddings."""
            with torch.no_grad():
                image_outputs = model.image_encoder(pixel_values=pixel_values_arg)
                image_last_hidden = getattr(
                    image_outputs, "last_hidden_state", image_outputs[0]
                )
                image_cls = image_last_hidden[:, 0, :]

            text_cls = text_embeds[:, 0, :]
            expected_dim = model.classifier[0].in_features
            current_dim = text_cls.shape[-1] + image_cls.shape[-1]
            if current_dim != expected_dim:
                log.warning(
                    "Text IG: dim mismatch (expected %d, got %d)",
                    expected_dim, current_dim,
                )
                return torch.zeros((text_embeds.shape[0], model.num_labels), device=device)

            fused = torch.cat((text_cls, image_cls), dim=1)
            logits = model.classifier(fused)
            return logits[:, target_class_index]

        text_embedding_layer = model.text_encoder.embeddings.word_embeddings
        lig_text = LayerIntegratedGradients(forward_func_for_text_embeds, text_embedding_layer)

        pad_token_id = model.text_encoder.config.pad_token_id or 0
        baseline_ids = torch.ones_like(inputs["input_ids"]) * pad_token_id
        baseline_embeds = text_embedding_layer(baseline_ids)
        with torch.no_grad():
            text_embeds_actual = text_embedding_layer(inputs["input_ids"])

        text_attrs = lig_text.attribute(
            inputs=text_embeds_actual,
            baselines=baseline_embeds,
            additional_forward_args=(inputs["pixel_values"], inputs["attention_mask"]),
            n_steps=config["xai"]["ig_steps"],
            internal_batch_size=1,
        )
        text_attr_tensor = text_attrs[0] if isinstance(text_attrs, tuple) else text_attrs
        text_attr_sum = text_attr_tensor.sum(dim=-1).squeeze(0)
        norm = torch.norm(text_attr_sum) + 1e-9
        text_explanation = (text_attr_sum / norm).cpu().detach().numpy()
        log.info("Text LayerIG attribution finished.")
    except Exception:
        log.exception("Text LayerIG failed")

    # ---------------------- Image: IG on pixel values ----------------------
    try:
        log.info("Computing image IntegratedGradients on pixel values...")

        def image_forward_wrapper(pixel_values_arg):
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=pixel_values_arg,
            )
            return outputs["logits"][:, target_class_index]

        ig_image = IntegratedGradients(image_forward_wrapper)
        baseline_pixels = torch.zeros_like(inputs["pixel_values"])
        image_attr = ig_image.attribute(
            inputs=inputs["pixel_values"],
            baselines=baseline_pixels,
            n_steps=config["xai"]["ig_steps"],
            internal_batch_size=1,
        )
        # Sum of absolute values across color channels -> (H, W)
        image_summary = torch.abs(image_attr).sum(dim=1).squeeze(0)
        norm = torch.norm(image_summary) + 1e-9
        image_explanation = (image_summary / norm).cpu().detach().numpy()
        log.info("Image IG attribution finished.")
    except Exception:
        log.exception("Image IG failed")

    return text_explanation, image_explanation
