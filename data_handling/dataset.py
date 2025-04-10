"""PyTorch Dataset for the RevitalizeSentMM multimodal sentiment corpus."""
from __future__ import annotations

import logging
import os
from typing import Dict

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

# Mapping from CSV string labels to integer class indices used by the classifier.
LABEL_MAP: Dict[str, int] = {"Positive": 0, "Negative": 1, "Neutral": 2}


class RevitalizeSentMMDataset(Dataset):
    """Pairs Ukrainian news text with its illustrative image and sentiment label.

    The CSV schema is expected to contain (at minimum):
        text, image_filename, sentiment_label, split

    The ``split`` column drives the filtering (``train`` / ``validation`` / ``test``).
    """

    def __init__(self, config, tokenizer, feature_extractor, split: str = "train"):
        self.config = config
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.split = split

        data_cfg = config["data"]
        self.image_dir = data_cfg["image_dir"]
        self.text_col = data_cfg["text_col"]
        self.image_col = data_cfg["image_col"]
        self.label_col = data_cfg["label_col"]
        self.split_col = data_cfg.get("split_col", "split")
        self.max_length = data_cfg["max_length"]
        self.image_size = data_cfg["image_size"]

        full_df = pd.read_csv(data_cfg["dataset_path"])
        if self.split_col in full_df.columns:
            self.data_df = full_df[full_df[self.split_col] == split].reset_index(drop=True)
        else:
            log.warning(
                "Split column '%s' not found in dataset. Using all %d rows for split '%s'.",
                self.split_col, len(full_df), split,
            )
            self.data_df = full_df.reset_index(drop=True)

        log.info("Loaded %d rows for split='%s'", len(self.data_df), split)

    def __len__(self) -> int:
        return len(self.data_df)

    def __getitem__(self, idx: int):
        row = self.data_df.iloc[idx]
        text = str(row[self.text_col])
        image_filename = str(row[self.image_col])
        label = LABEL_MAP.get(row[self.label_col], -1)

        # --- Text ---
        tokenized = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)

        # --- Image ---
        image_path = os.path.join(self.image_dir, image_filename)
        try:
            image = Image.open(image_path).convert("RGB")
            processed = self.feature_extractor(images=image, return_tensors="pt")
            pixel_values = processed["pixel_values"].squeeze(0)
        except FileNotFoundError:
            log.warning("Image not found: %s — using zero tensor placeholder.", image_path)
            pixel_values = torch.zeros((3, self.image_size, self.image_size))
        except Exception as exc:
            log.warning("Failed to process image %s: %s — using zero tensor placeholder.", image_path, exc)
            pixel_values = torch.zeros((3, self.image_size, self.image_size))

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "labels": torch.tensor(label, dtype=torch.long),
            "text": text,
            "image_filename": image_filename,
        }
