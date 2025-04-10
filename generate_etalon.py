"""Generate an 'etalon' (reference / ground-truth) explanation for a sample.

The etalon is manually authored: we assign importance scores to specific words
and to specific patch regions of the image, then feed them through the same
visualization pipeline used for the algorithmic explanations. Side-by-side
comparison with Integrated Gradients / attention heatmaps is the basis for
the fidelity evaluation reported in the paper.

Usage:
    python generate_etalon.py --config config.yaml
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from data_handling.preprocessing import get_tokenizer
from utils.config_loader import load_config
from utils.visualization import visualize_explanation_word_level

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

RegionRect = Tuple[Tuple[int, int], Tuple[int, int]]
LevelMap = Dict[str, Dict[str, object]]


def create_dummy_text_attributions(
    tokens: List[str],
    target_levels: LevelMap,
    default_score: float = 0.1,
) -> np.ndarray:
    """Return per-token scores matching ``tokens`` by keyword-based rules."""
    if not tokens:
        log.warning("Empty token list for dummy text attributions.")
        return np.array([], dtype=np.float32)

    scores = np.full(len(tokens), default_score, dtype=np.float32)
    processed = np.zeros(len(tokens), dtype=bool)

    # Walk levels from highest score to lowest so top-priority words stick.
    sorted_levels = sorted(
        target_levels.items(),
        key=lambda item: item[1].get("score", 0.0),
        reverse=True,
    )

    for level_name, data in sorted_levels:
        if "keywords" not in data or "score" not in data:
            log.warning("Skipping level '%s' with missing keys.", level_name)
            continue
        target_words = data["keywords"]
        target_score = float(data["score"])
        if not isinstance(target_words, list):
            continue

        for i, token in enumerate(tokens):
            if processed[i] or not isinstance(token, str):
                continue
            cleaned = token.replace("##", "").lower()
            if not cleaned:
                continue
            for target in target_words:
                if isinstance(target, str) and cleaned in target.lower():
                    scores[i] = target_score
                    processed[i] = True
                    break

    log.debug("Non-default token scores: %d", int(np.sum(scores != default_score)))
    return scores


def create_dummy_image_heatmap(
    img_h: int,
    img_w: int,
    patch_size: int,
    target_regions_levels: LevelMap,
    default_score: float = 0.05,
):
    """Return per-patch scores for an ``img_h x img_w`` image."""
    if patch_size <= 0 or img_h <= 0 or img_w <= 0:
        log.error("Invalid dimensions: %dx%d with patch %d", img_h, img_w, patch_size)
        return None

    h_patches = img_h // patch_size
    w_patches = img_w // patch_size
    if h_patches == 0 or w_patches == 0:
        log.error("Zero patches for size %dx%d / patch %d", img_h, img_w, patch_size)
        return None

    num_patches = h_patches * w_patches
    scores = np.full(num_patches, default_score, dtype=np.float32)
    processed = np.zeros(num_patches, dtype=bool)

    sorted_levels = sorted(
        target_regions_levels.items(),
        key=lambda item: item[1].get("score", 0.0),
        reverse=True,
    )

    for level_name, data in sorted_levels:
        if "regions" not in data or "score" not in data:
            log.warning("Skipping level '%s' with missing keys.", level_name)
            continue
        target_score = float(data["score"])
        for region in data["regions"]:
            if not (
                isinstance(region, tuple) and len(region) == 2
                and isinstance(region[0], tuple) and len(region[0]) == 2
                and isinstance(region[1], tuple) and len(region[1]) == 2
            ):
                log.warning("Invalid region %s in level '%s'.", region, level_name)
                continue

            (r_start, r_end), (c_start, c_end) = region
            for r in range(max(0, r_start), min(r_end, h_patches)):
                for c in range(max(0, c_start), min(c_end, w_patches)):
                    idx = r * w_patches + c
                    if not processed[idx]:
                        scores[idx] = target_score
                        processed[idx] = True

    return scores


# ----------------------------------------------------------------------------
# Etalon definition for the bridge image (paper Figure — positive sentiment).
# Regions are given on the 14x14 ViT patch grid (224 / 16 = 14 patches per side).
# ----------------------------------------------------------------------------
ETALON_TEXT = (
    "На київщині завершено відновлення мосту через річку Здвиж, "
    "зруйнованого ще у лютому 2022 року."
)

ETALON_TEXT_LEVELS: LevelMap = {
    "Core Positive": {
        "keywords": ["завершено", "відновлення", "мосту"],
        "score": 0.95,
    },
    "Context Location/Object": {
        "keywords": ["київщині", "річку", "здвиж"],
        "score": 0.6,
    },
}

ETALON_IMAGE_LEVELS: LevelMap = {
    "Bridge": {
        "regions": [
            ((5, 10), (6, 13)),
            ((1, 3), (1, 3)),
            ((4, 6), (4, 6)),
            ((3, 5), (3, 6)),
        ],
        "score": 0.95,
    },
    "Kyivshchyna (Nature)": {
        "regions": [
            ((0, 5), (0, 14)),
            ((10, 14), (0, 14)),
            ((5, 16), (0, 1)),
            ((5, 16), (13, 14)),
        ],
        "score": 0.65,
    },
    "River": {
        "regions": [
            ((9, 11), (2, 12)),
            ((7, 9), (0, 4)),
            ((4, 7), (11, 14)),
            ((11, 13), (3, 7)),
        ],
        "score": 0.45,
    },
}


def main():
    parser = argparse.ArgumentParser(description="Generate etalon (reference) explanation")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--image", type=str, default="data/images/image-01.png",
                        help="Path to the etalon image.")
    parser.add_argument("--output", type=str,
                        default="results/explanations/ETALON_explanation.png")
    args = parser.parse_args()

    config = load_config(args.config)
    tokenizer = get_tokenizer(config["model"]["text_encoder"])

    if not os.path.isfile(args.image):
        log.error("Etalon image not found: %s", args.image)
        return

    original_image = Image.open(args.image).convert("RGB")
    img_size = int(config.get("data", {}).get("image_size", 224))
    image_resized = original_image.resize((img_size, img_size))
    img_w, img_h = image_resized.size

    max_length = int(config.get("data", {}).get("max_length", 128))
    tokenized = tokenizer(
        ETALON_TEXT,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    input_ids = tokenized["input_ids"]
    offsets = tokenized["offset_mapping"]
    if isinstance(input_ids[0], list):
        input_ids = input_ids[0]
        offsets = offsets[0]
    tokens_with_special = tokenizer.convert_ids_to_tokens(input_ids, skip_special_tokens=False)
    offset_mapping = np.array(offsets)

    # Patch size inferred from model encoder name if possible
    patch_size = int(config.get("model", {}).get("image_patch_size", 16))
    encoder_name = config.get("model", {}).get("image_encoder", "")
    if "patch32" in encoder_name:
        patch_size = 32
    elif "patch16" in encoder_name:
        patch_size = 16

    text_scores = create_dummy_text_attributions(
        tokens_with_special, ETALON_TEXT_LEVELS, default_score=0.05
    )
    image_scores = create_dummy_image_heatmap(
        img_h, img_w, patch_size, ETALON_IMAGE_LEVELS, default_score=0.05
    )

    if image_scores is None:
        log.error("Failed to build image scores; aborting.")
        return

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    log.info("Saving etalon visualization -> %s", args.output)
    visualize_explanation_word_level(
        image=original_image,
        original_text=ETALON_TEXT,
        tokens=tokens_with_special,
        offset_mapping=offset_mapping,
        text_ig_attr=text_scores,
        image_ig_attr=None,
        text_attn_attr=None,
        image_attn_attr=image_scores,
        save_path=args.output,
        config=config,
        tokenizer=tokenizer,
    )
    log.info("Done.")


if __name__ == "__main__":
    main()
