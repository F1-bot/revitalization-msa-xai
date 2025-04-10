"""Hugging Face tokenizer and image processor loaders."""
from __future__ import annotations

import logging

from torchvision import transforms
from transformers import AutoTokenizer

# AutoImageProcessor supersedes AutoFeatureExtractor in transformers>=4.27.
# Fall back to the older API if the host transformers version is too old.
try:
    from transformers import AutoImageProcessor as _AutoImageProcessor
except ImportError:  # pragma: no cover
    from transformers import AutoFeatureExtractor as _AutoImageProcessor

log = logging.getLogger(__name__)


def get_tokenizer(model_name: str):
    """Loads a tokenizer from the Hugging Face Hub."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        log.info("Tokenizer for '%s' loaded.", model_name)
        return tokenizer
    except Exception:
        log.exception("Failed to load tokenizer for '%s'", model_name)
        raise


def get_feature_extractor(model_name: str):
    """Loads an image processor / feature extractor from the Hugging Face Hub."""
    try:
        processor = _AutoImageProcessor.from_pretrained(model_name)
        log.info("Image processor for '%s' loaded.", model_name)
        return processor
    except Exception:
        log.exception("Failed to load image processor for '%s'", model_name)
        raise


def get_image_transform(image_size: int):
    """Basic torchvision transform — kept for callers not using a HF processor."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
