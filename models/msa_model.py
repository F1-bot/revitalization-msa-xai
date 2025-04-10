"""Multimodal sentiment classifier: BERT (text) + ViT (image) with late fusion."""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers import AutoModel

log = logging.getLogger(__name__)


class MultimodalSentimentModel(nn.Module):
    """Late-fusion architecture: concatenate text CLS and image CLS then classify.

    Forward pass returns a dict with keys:
        loss, logits, text_embeddings, image_embeddings
    and optionally text_attentions / image_attentions / *_hidden_states when
    requested via the ``output_attentions`` / ``output_hidden_states`` flags.
    """

    def __init__(self, config):
        super().__init__()
        model_cfg = config["model"]
        self.num_labels = model_cfg["num_labels"]
        dropout = model_cfg.get("dropout", 0.1)

        log.info("Loading text encoder: %s", model_cfg["text_encoder"])
        self.text_encoder = AutoModel.from_pretrained(model_cfg["text_encoder"])

        log.info("Loading image encoder: %s", model_cfg["image_encoder"])
        self.image_encoder = AutoModel.from_pretrained(model_cfg["image_encoder"])

        text_hidden = self.text_encoder.config.hidden_size
        image_hidden = self.image_encoder.config.hidden_size
        combined_dim = text_hidden + image_hidden
        log.info(
            "Fusion dim: text(%d) + image(%d) = %d",
            text_hidden, image_hidden, combined_dim,
        )

        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, text_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(text_hidden, self.num_labels),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        labels=None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        **_ignored,
    ):
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        image_outputs = self.image_encoder(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        text_cls = text_outputs.last_hidden_state[:, 0, :]
        image_cls = image_outputs.last_hidden_state[:, 0, :]
        fused = torch.cat((text_cls, image_cls), dim=1)
        logits = self.classifier(fused)

        loss = None
        if labels is not None:
            valid_mask = labels != -1
            if valid_mask.any():
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits[valid_mask], labels[valid_mask])
            else:
                loss = torch.tensor(0.0, device=logits.device)

        output = {
            "loss": loss,
            "logits": logits,
            "text_embeddings": text_outputs.last_hidden_state,
            "image_embeddings": image_outputs.last_hidden_state,
        }
        if output_attentions:
            output["text_attentions"] = text_outputs.attentions
            output["image_attentions"] = image_outputs.attentions
        if output_hidden_states:
            output["text_hidden_states"] = text_outputs.hidden_states
            output["image_hidden_states"] = image_outputs.hidden_states
        return output
