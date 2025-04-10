"""Generate word-level XAI explanations for a single test instance.

Usage:
    python explain.py --checkpoint results/model_checkpoints/best_model_epoch_1.pt \
                      --data_index 0
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import torch
from PIL import Image

from data_handling.dataset import RevitalizeSentMMDataset
from data_handling.preprocessing import get_feature_extractor, get_tokenizer
from models.msa_model import MultimodalSentimentModel
from utils.config_loader import load_config
from utils.visualization import visualize_explanation_word_level
from xai.attention_analyzer import extract_aggregate_attention
from xai.gradient_explainer import explain_with_ig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)


def explain_instance(model, instance, tokenizer, device, config):
    """Run both XAI methods on a single instance and save the visualization."""
    model.eval()

    inputs = {
        "input_ids": instance["input_ids"].unsqueeze(0).to(device),
        "attention_mask": instance["attention_mask"].unsqueeze(0).to(device),
        "pixel_values": instance["pixel_values"].unsqueeze(0).to(device),
    }

    original_text = instance.get("text") or "[empty text]"

    tokenized = tokenizer(
        original_text,
        padding="max_length",
        truncation=True,
        max_length=config["data"]["max_length"],
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    offset_mapping = tokenized["offset_mapping"].squeeze(0).cpu().numpy()
    tokens_with_special = tokenizer.convert_ids_to_tokens(
        tokenized["input_ids"].squeeze(0), skip_special_tokens=False
    )

    # Model prediction
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs["logits"], dim=-1)
        predicted_class = int(torch.argmax(probs, dim=-1).item())
        predicted_prob = float(probs[0, predicted_class].item())
    log.info("Predicted class=%d (prob=%.4f)", predicted_class, predicted_prob)

    # XAI methods
    log.info("Computing Integrated Gradients...")
    text_ig, image_ig = explain_with_ig(model, inputs, predicted_class, config, device)

    log.info("Computing attention aggregation...")
    text_attn, image_attn = extract_aggregate_attention(model, inputs, config)

    # Load original image for visualization
    image_filename = instance.get("image_filename", "unknown.jpg")
    image_path = os.path.join(config["data"]["image_dir"], image_filename)
    if not os.path.isfile(image_path):
        log.error("Original image not found: %s", image_path)
        return
    original_image = Image.open(image_path).convert("RGB")

    base = os.path.splitext(image_filename)[0]
    save_path = os.path.join(
        config["xai"]["output_dir"],
        f"explanation_word_{base}_pred{predicted_class}.png",
    )
    os.makedirs(config["xai"]["output_dir"], exist_ok=True)

    log.info("Saving visualization -> %s", save_path)
    visualize_explanation_word_level(
        image=original_image,
        original_text=original_text,
        tokens=tokens_with_special,
        offset_mapping=offset_mapping,
        text_ig_attr=text_ig,
        image_ig_attr=None,          # pixel-level IG not rendered by this viz
        text_attn_attr=text_attn,
        image_attn_attr=image_attn,  # patch-level is what the viz expects
        save_path=save_path,
        config=config,
        tokenizer=tokenizer,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate word-level XAI explanations for a single test instance"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to a trained model checkpoint (.pt)")
    parser.add_argument("--data_index", type=int, default=0,
                        help="Index within the test split to explain")
    parser.add_argument("--split", type=str, default="test",
                        help="Dataset split to draw the instance from")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(
        config["training"]["device"] if torch.cuda.is_available() else "cpu"
    )
    log.info("Using device: %s", device)

    tokenizer = get_tokenizer(config["model"]["text_encoder"])
    feature_extractor = get_feature_extractor(config["model"]["image_encoder"])

    model = MultimodalSentimentModel(config)
    if not os.path.isfile(args.checkpoint):
        log.error("Checkpoint not found: %s", args.checkpoint)
        sys.exit(1)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model.eval()
    log.info("Loaded checkpoint: %s", args.checkpoint)

    dataset = RevitalizeSentMMDataset(
        config, tokenizer, feature_extractor, split=args.split
    )
    if args.data_index >= len(dataset):
        log.error(
            "data_index %d is out of range for split '%s' (size=%d)",
            args.data_index, args.split, len(dataset),
        )
        sys.exit(1)
    instance = dataset[args.data_index]

    explain_instance(model, instance, tokenizer, device, config)
    log.info("Done.")


if __name__ == "__main__":
    main()
