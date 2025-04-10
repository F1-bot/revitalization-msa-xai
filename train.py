"""Training entry point for the multimodal sentiment model.

Usage:
    python train.py --config config.yaml
"""
from __future__ import annotations

import argparse
import logging
import os
import random

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from data_handling.dataset import RevitalizeSentMMDataset
from data_handling.preprocessing import get_feature_extractor, get_tokenizer
from models.msa_model import MultimodalSentimentModel
from utils.config_loader import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(preds, labels):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def train(config):
    set_seed(config["training"].get("seed", 42))
    device = torch.device(
        config["training"]["device"] if torch.cuda.is_available() else "cpu"
    )
    log.info("Using device: %s", device)

    tokenizer = get_tokenizer(config["model"]["text_encoder"])
    feature_extractor = get_feature_extractor(config["model"]["image_encoder"])

    log.info("Loading datasets...")
    train_ds = RevitalizeSentMMDataset(config, tokenizer, feature_extractor, split="train")
    val_ds = RevitalizeSentMMDataset(config, tokenizer, feature_extractor, split="validation")

    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    log.info("Initialising model...")
    model = MultimodalSentimentModel(config).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"].get("weight_decay", 0.0),
    )
    total_steps = len(train_loader) * config["training"]["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config["training"].get("warmup_steps", 0),
        num_training_steps=total_steps,
    )

    os.makedirs(config["training"]["output_dir"], exist_ok=True)
    best_val_f1 = -1.0

    for epoch in range(config["training"]["epochs"]):
        model.train()
        epoch_loss = 0.0
        bar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [train]")
        for batch in bar:
            batch_on_dev = {
                k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)
            }
            optimizer.zero_grad()
            outputs = model(**batch_on_dev)
            loss = outputs["loss"]
            if loss is None or not loss.requires_grad:
                continue
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            bar.set_postfix({"loss": loss.item()})
        log.info("Epoch %d avg train loss: %.4f", epoch + 1, epoch_loss / max(1, len(train_loader)))

        # -------- Validation --------
        model.eval()
        all_preds, all_labels = [], []
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1} [val]"):
                tensors = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                outputs = model(**tensors)
                if outputs["loss"] is not None:
                    total_val_loss += outputs["loss"].item()
                preds = torch.argmax(outputs["logits"], dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(tensors["labels"].cpu().numpy())

        valid = [(p, l) for p, l in zip(all_preds, all_labels) if l != -1]
        if not valid:
            log.warning("No valid labels in validation set for epoch %d", epoch + 1)
            continue

        preds_v, labels_v = zip(*valid)
        metrics = compute_metrics(list(preds_v), list(labels_v))
        log.info("Epoch %d val loss: %.4f | metrics: %s",
                 epoch + 1, total_val_loss / max(1, len(val_loader)), metrics)

        if metrics["f1"] > best_val_f1:
            best_val_f1 = metrics["f1"]
            ckpt_path = os.path.join(
                config["training"]["output_dir"], f"best_model_epoch_{epoch + 1}.pt"
            )
            torch.save(model.state_dict(), ckpt_path)
            log.info("Saved new best model (F1=%.4f) -> %s", best_val_f1, ckpt_path)

    log.info("Training finished. Best validation F1: %.4f", best_val_f1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the multimodal sentiment model")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to the YAML configuration file")
    args = parser.parse_args()
    train(load_config(args.config))
