# utils/visualization.py
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.transform import resize
import logging
import re  # used for word splitting

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Function to Normalize Scores ---
def normalize_scale(attr, percentile=99):
    """Normalize attributions, clipping outliers for better visualization."""
    if attr is None:
        logging.warning("normalize_scale received None input.")
        return None
    # Ensure input is numpy array
    if not isinstance(attr, np.ndarray):
        logging.warning(f"Input to normalize_scale not a numpy array (type: {type(attr)}). Attempting conversion.")
        try:
            attr = np.array(attr)
        except Exception as e:
            logging.error(f"Failed to convert input to numpy array in normalize_scale: {e}")
            return None

    attr = attr.astype(np.float32) # Ensure float type for calculations
    attr_flat = attr.flatten()
    if len(attr_flat) == 0:
        logging.warning("Input array to normalize_scale is empty.")
        return attr # Return empty array

    # Handle cases with NaN or Inf values which break percentile calculation
    if np.isnan(attr_flat).any() or np.isinf(attr_flat).any():
        logging.warning("NaN or Inf found in attribution scores. Clamping them.")
        # Replace NaN/Inf with median or zero before percentile calculation
        median_val = np.nanmedian(attr_flat[np.isfinite(attr_flat)]) if np.isfinite(attr_flat).any() else 0.0
        attr_flat = np.nan_to_num(attr_flat, nan=median_val, posinf=median_val, neginf=median_val)
        attr = np.nan_to_num(attr, nan=median_val, posinf=median_val, neginf=median_val) # Apply to original shape too

    # Calculate percentiles, ensure vmin <= vmax
    vmin = np.percentile(attr_flat, max(0, 100 - percentile)) # Ensure percentile is not negative
    vmax = np.percentile(attr_flat, min(100, percentile)) # Ensure percentile is not > 100
    if vmin >= vmax:
        vmin = np.min(attr_flat) # Fallback to min/max if percentile range is too small or inverted
        vmax = np.max(attr_flat)
    if vmin == vmax: # Avoid division by zero if all values are the same
         vmax += 1e-9 # Add small epsilon

    # Clamp and scale to [0, 1]
    attr_norm = np.clip((attr - vmin) / (vmax - vmin), 0, 1)
    # Handle potential NaNs resulting from division by zero if vmax was ~vmin
    attr_norm = np.nan_to_num(attr_norm, nan=0.0)
    return attr_norm

# --- Function to Plot Image Heatmap ---
def plot_image_heatmap(image, scores, ax, config=None):
    """Plots image with heatmap overlay based on patch scores."""
    ax.axis('off') # Turn off axis lines and labels

    # Get config values or use defaults
    patch_size=16
    img_size=224
    if config:
        img_size = config.get('data', {}).get('image_size', 224)
        # Infer patch size from model name or add explicitly to config
        model_name = config.get('model', {}).get('image_encoder', '')
        if 'patch16' in model_name: patch_size = 16
        elif 'patch32' in model_name: patch_size = 32
        # Allow explicit override from config
        patch_size = config.get('model', {}).get('image_patch_size', patch_size)

    logging.debug(f"Plotting image heatmap. Input image size (display): {image.size if hasattr(image, 'size') else 'N/A'}. Assumed model input size: {img_size}. Patch size: {patch_size}")

    if scores is None or not isinstance(scores, np.ndarray) or scores.ndim != 1:
        logging.warning(f"Plot Image: Invalid scores provided (None or not 1D numpy array). Shape: {scores.shape if scores is not None else 'None'}")
        ax.imshow(image)
        ax.text(0.5, 0.5, "Image explanation scores invalid.", color='white', backgroundcolor='black',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
        return

    # Convert PIL image to numpy array if needed
    try:
         if not isinstance(image, np.ndarray):
              img_np = np.array(image)
         else:
              img_np = image
         if img_np.ndim == 2: # Grayscale -> RGB
              img_np = np.stack([img_np]*3, axis=-1)
         elif img_np.shape[2] == 4: # RGBA -> RGB
              img_np = img_np[:,:,:3]
    except Exception as e:
         logging.error(f"Failed to process input image for plotting: {e}")
         ax.text(0.5, 0.5, "Image processing error.", color='white', backgroundcolor='black',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
         return


    # Calculate expected patch grid based on model's input image size
    h_patches = img_size // patch_size
    w_patches = img_size // patch_size
    num_expected_patches = h_patches * w_patches
    score_length = len(scores)
    logging.debug(f"Plot Image: Expected patches: {h_patches}x{w_patches}={num_expected_patches}. Received score length: {score_length}")

    # Scores should already be aligned (CLS removed) by visualize_explanation_word_level's align function
    if score_length != num_expected_patches:
        logging.warning(f"Plot Image: Aligned score length ({score_length}) still doesn't match expected patches ({num_expected_patches}). Cannot plot heatmap accurately.")
        ax.imshow(img_np) # Show original image
        ax.text(0.5, 0.5, "Explanation score/patch mismatch.", color='white', backgroundcolor='black',
                 ha='center', va='center', transform=ax.transAxes, fontsize=9)
        return

    # Reshape scores into 2D grid corresponding to patches
    try:
        scores_grid = scores.reshape((h_patches, w_patches))
    except ValueError as e:
        logging.error(f"Plot Image: Could not reshape scores (shape {scores.shape}) into grid ({h_patches}x{w_patches}): {e}")
        ax.imshow(img_np)
        ax.text(0.5, 0.5, "Score reshape Error.", color='white', backgroundcolor='black',
                 ha='center', va='center', transform=ax.transAxes, fontsize=9)
        return

    # Resize heatmap to original image dimensions using nearest neighbor interpolation
    target_h, target_w, _ = img_np.shape
    # Use order=0 (Nearest Neighbor) to keep patch structure sharp
    heatmap = resize(scores_grid, (target_h, target_w), order=0, preserve_range=True, anti_aliasing=False)
    norm_heatmap = normalize_scale(heatmap) # Normalize after resizing

    if norm_heatmap is None:
         logging.error("Plot Image: Failed to normalize heatmap.")
         ax.imshow(img_np)
         ax.text(0.5, 0.5, "Heatmap normalization failed.", color='white', backgroundcolor='black',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
         return

    ax.imshow(img_np) # Display original image first
    im = ax.imshow(norm_heatmap, cmap='viridis', alpha=0.6) # Overlay heatmap with some transparency
    ax.set_title("Image Attributions (Heatmap)")


# --- Word Aggregation Function ---
def aggregate_attributions_to_words(tokens, scores, offset_mapping, original_text, tokenizer):
    """Aggregates sub-word token attributions to word-level attributions."""
    if scores is None or not isinstance(scores, np.ndarray) or scores.ndim != 1:
        logging.warning("aggregate_attributions: Invalid scores provided.")
        return [], [] # Return empty lists
    # Ensure offset_mapping is valid
    if offset_mapping is None or not isinstance(offset_mapping, np.ndarray) or offset_mapping.ndim != 2 or offset_mapping.shape[1] != 2:
         logging.warning("aggregate_attributions: Invalid or missing offset_mapping.")
         return [], []
    if len(tokens) != len(scores) or len(tokens) != len(offset_mapping):
        logging.warning(f"aggregate_attributions: Mismatch in lengths. "
                        f"Tokens: {len(tokens)}, Scores: {len(scores)}, Offsets: {len(offset_mapping)}")
        # Attempt to proceed with minimum length? Or return empty? Returning empty is safer.
        return [], []

    words = []
    word_scores = []
    word_token_indices = [] # Store indices of tokens belonging to each word

    current_word_token_indices = []
    current_word_agg_score = [] # Temp list for scores of current word

    # Iterate through tokens and use offset_mapping to group them
    for i in range(len(tokens)):
        token = tokens[i]
        score = scores[i]
        offset = offset_mapping[i]

        # Skip special tokens based on offset or value
        if offset[0] == 0 and offset[1] == 0 or token in [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]:
            # If we were building a word, finalize it before skipping
            if current_word_token_indices:
                 word_indices = current_word_token_indices
                 word_reconstructed = "".join([tokens[idx] for idx in word_indices]).replace('##','')
                 words.append(word_reconstructed)
                 word_scores.append(np.mean(current_word_agg_score) if current_word_agg_score else 0.0)
                 word_token_indices.append(word_indices)
                 # Reset for next potential word
                 current_word_token_indices = []
                 current_word_agg_score = []
            continue # Skip the special token

        # Determine if it's a new word
        # Heuristic: token doesn't start with '##' AND (it's the first valid token OR previous offset ended before this one starts)
        is_new_word = True
        if isinstance(token, str) and token.startswith("##"):
            is_new_word = False
        elif i > 0:
            prev_offset_start, prev_offset_end = offset_mapping[i-1]
            # If previous token was not special and current token starts right after previous ends
            if prev_offset_end != 0 and offset[0] == prev_offset_end and tokens[i-1] not in [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]:
                 # It might be the same word (e.g., punctuation attached) - refine this if needed
                 # For now, assume continuation if no space in original text
                 if offset[0] > 0 and not original_text[offset[0]-1].isspace():
                     is_new_word = False


        if is_new_word:
             # Finalize the previous word
             if current_word_token_indices:
                 word_indices = current_word_token_indices
                 word_reconstructed = "".join([tokens[idx] for idx in word_indices]).replace('##','')
                 words.append(word_reconstructed)
                 word_scores.append(np.mean(current_word_agg_score) if current_word_agg_score else 0.0)
                 word_token_indices.append(word_indices)

             # Start new word
             current_word_token_indices = [i]
             current_word_agg_score = [score]
        else:
             # Continue current word
             current_word_token_indices.append(i)
             current_word_agg_score.append(score)

    # Finalize the last word after loop
    if current_word_token_indices:
        word_indices = current_word_token_indices
        word_reconstructed = "".join([tokens[idx] for idx in word_indices]).replace('##','')
        words.append(word_reconstructed)
        word_scores.append(np.mean(current_word_agg_score) if current_word_agg_score else 0.0)
        word_token_indices.append(word_indices)

    # Final check
    if len(words) != len(word_scores):
        logging.error(f"Word aggregation final length mismatch! Words: {len(words)}, Scores: {len(word_scores)}. Check aggregation logic.")
        return [], [] # Return empty on error

    logging.info(f"Aggregated {len(scores)} token scores to {len(words)} word scores.")
    return words, np.array(word_scores)


# --- Word Level Text Visualization ---
def plot_text_heatmap_word_level(original_words, word_scores, ax):
    """Visualizes aggregated word-level attributions using background colors."""
    ax.axis('off')

    if word_scores is None or not isinstance(word_scores, np.ndarray) or word_scores.ndim != 1:
        logging.warning(f"Plot Word Text: Invalid word scores provided.")
        ax.text(0.5, 0.5, "Word text explanation scores invalid.", ha='center', va='center', fontsize=9)
        return

    if not original_words or len(original_words) == 0:
         logging.warning("Plot Word Text: No words provided.")
         ax.text(0.5, 0.5, "No words provided.", ha='center', va='center', fontsize=9)
         return

    if len(original_words) != len(word_scores):
        # Log detailed info for debugging
        logging.warning(f"Plot Word Text: Word count ({len(original_words)}) mismatch with scores count ({len(word_scores)}). Words: {original_words[:10]}... Scores: {word_scores[:10]}...")
        ax.text(0.5, 0.5, f"Word/Score count mismatch:\nWords:{len(original_words)}, Scores:{len(word_scores)}", ha='center', va='center', fontsize=9)
        return

    norm_scores = normalize_scale(word_scores) # Normalize word scores

    if norm_scores is None:
         logging.error("Plot Word Text: Failed to normalize word scores.")
         ax.text(0.5, 0.5, "Word score normalization failed.", ha='center', va='center', fontsize=9)
         return

    # --- Simple Text Layout Logic for Words ---
    # Estimate needed lines and dynamically adjust layout slightly
    words_per_line_target = 10 # Target words per line
    est_chars_per_line = 70 # Rough estimate of characters that fit
    line_texts = []
    current_line = []
    current_line_len = 0
    for word in original_words:
        if not current_line or current_line_len + len(word) + 1 < est_chars_per_line:
            current_line.append(word)
            current_line_len += len(word) + 1 # +1 for space
        else:
            line_texts.append(" ".join(current_line))
            current_line = [word]
            current_line_len = len(word)
    if current_line: # Add last line
        line_texts.append(" ".join(current_line))

    num_lines = len(line_texts)
    line_height = 1.0 / (num_lines + 1) # Relative line height based on actual lines needed
    start_y = 1.0 - line_height * 0.5

    font_size = 9
    word_idx_counter = 0 # Keep track of overall word index

    for line_num, line_text in enumerate(line_texts):
        # Use matplotlib's text layout within the line if possible, simpler: place word by word
        current_x = 0.01
        current_y = start_y - line_num * line_height * 1.2 # Add line spacing

        words_in_line = line_text.split(" ")
        for word in words_in_line:
            if word_idx_counter >= len(norm_scores): # Safety break
                 logging.error(f"Word index counter ({word_idx_counter}) exceeds score length ({len(norm_scores)})")
                 break

            # Get color
            try:
                score_val = float(norm_scores[word_idx_counter])
                score_val = max(0.0, min(1.0, score_val))
                color = plt.cm.viridis(score_val) # Colormap for score
            except (IndexError, ValueError, TypeError) as e:
                 logging.error(f"Error getting color for word '{word}' at index {word_idx_counter}: {e}")
                 color = 'lightgrey' # Default color on error

            # Draw text and attempt background coloring
            t = ax.text(current_x, current_y, word,
                        fontsize=font_size,
                        verticalalignment='center',
                        horizontalalignment='left',
                        transform=ax.transAxes) # Use axes coordinates

            # Render figure briefly to get text extent (can be slow)
            fig = ax.figure
            renderer = fig.canvas.get_renderer()
            try:
                 bbox = t.get_window_extent(renderer=renderer)
                 bbox_ax = bbox.transformed(ax.transAxes.inverted())
                 rect = plt.Rectangle((bbox_ax.x0 - 0.002, bbox_ax.y0 - 0.005), # Padding
                                      bbox_ax.width + 0.004, bbox_ax.height + 0.01,
                                      facecolor=color, alpha=0.5, zorder=-1,
                                      transform=ax.transAxes, clip_on=False) # Allow drawing outside axes slightly
                 ax.add_patch(rect)
                 adv_width = bbox_ax.width # Advance by calculated width
            except (RuntimeError, AttributeError) as e:
                 # Fallback if renderer not available or fails
                 logging.debug(f"Could not get text extent for precise background: {e}. Using approximate.")
                 adv_width = len(word) * 0.011 # Rough estimate based on chars
                 bbox_props = dict(boxstyle="square,pad=0.1", fc=color, ec="none", lw=0, alpha=0.6)
                 t.set_bbox(bbox_props) # Less accurate background

            current_x += adv_width + 0.008 # Add spacing between words

            word_idx_counter += 1 # Move to next word score
        if word_idx_counter >= len(norm_scores): break # Exit outer loop too


    ax.set_title("Text Attributions (Word Level)")

# --- Main Visualization Function ---
def visualize_explanation_word_level(
    image, original_text, tokens, offset_mapping, # Input args
    text_ig_attr=None, image_ig_attr=None,
    text_attn_attr=None, image_attn_attr=None,
    save_path="explanation_word.png", config=None, tokenizer=None
    ):
    """
    Generates combined visualization with word-level text aggregation.
    """
    if tokenizer is None:
         logging.error("Tokenizer required for word-level aggregation and visualization.")
         return

    # --- Aggregate Text Scores ---
    logging.debug(f"Aggregating Text IG. Tokens: {len(tokens) if tokens else 0}, Scores: {len(text_ig_attr) if text_ig_attr is not None else 'None'}")
    agg_words_ig, agg_scores_ig = aggregate_attributions_to_words(
        tokens, text_ig_attr, offset_mapping, original_text, tokenizer
    )
    logging.debug(f"Aggregating Text Attention. Tokens: {len(tokens) if tokens else 0}, Scores: {len(text_attn_attr) if text_attn_attr is not None else 'None'}")
    agg_words_attn, agg_scores_attn = aggregate_attributions_to_words(
        tokens, text_attn_attr, offset_mapping, original_text, tokenizer
    )

    # Use the list of words derived from IG aggregation (assuming it's more primary)
    display_words = []
    if agg_words_ig:
         display_words = agg_words_ig
         # Basic check if attention aggregation produced drastically different word count
         if agg_words_attn and len(agg_words_ig) != len(agg_words_attn):
              logging.warning(f"Word lists from IG ({len(agg_words_ig)}) and Attention ({len(agg_words_attn)}) aggregation differ in length. Using IG words.")
    elif agg_words_attn:
         display_words = agg_words_attn
         logging.warning("Word list from IG aggregation is empty, using Attention words.")
    else:
        logging.warning("Could not aggregate words for text explanation.")


    # --- Align Image Scores ---
    img_size = config.get('data', {}).get('image_size', 224) if config else 224
    patch_size = 16
    if config:
        model_name = config.get('model', {}).get('image_encoder', '')
        if 'patch16' in model_name: patch_size = 16
        elif 'patch32' in model_name: patch_size = 32
        patch_size = config.get('model', {}).get('image_patch_size', patch_size)
    num_patches = (img_size // patch_size) ** 2

    def align_image_scores(scores, num_expected, name):
        """Helper to align image scores, removing potential CLS token score."""
        if scores is None: return None
        if not isinstance(scores, np.ndarray): scores = np.array(scores)
        scores = scores.flatten()
        score_len = len(scores)
        if score_len == num_expected + 1:
            logging.debug(f"Aligning {name}: Removing presumed CLS token. Length {score_len} -> {num_expected}")
            return scores[1:] # Return all except the first element
        elif score_len == num_expected:
            return scores # Length already matches patches
        else:
            logging.warning(f"Aligning {name}: Score length {score_len} mismatch with expected patches {num_expected}. Returning None.")
            return None

    image_ig_attr_aligned = align_image_scores(image_ig_attr, num_patches, "Image IG")
    image_attn_attr_aligned = align_image_scores(image_attn_attr, num_patches, "Image Attention")


    # --- Determine Plots & Check Data Validity ---
    plot_configs = []
    # Check if data is valid numpy array before adding
    if image_ig_attr_aligned is not None and isinstance(image_ig_attr_aligned, np.ndarray):
        plot_configs.append({'title': "Image IG Attributions", 'type': 'image', 'scores': image_ig_attr_aligned})
    elif image_attn_attr_aligned is not None and isinstance(image_attn_attr_aligned, np.ndarray):
         plot_configs.append({'title': "Image Attention (Patches)", 'type': 'image', 'scores': image_attn_attr_aligned})

    if display_words and agg_scores_ig is not None and isinstance(agg_scores_ig, np.ndarray):
         plot_configs.append({'title': "Text IG Attributions (Word)", 'type': 'text', 'words': display_words, 'scores': agg_scores_ig})
    elif display_words and agg_scores_attn is not None and isinstance(agg_scores_attn, np.ndarray):
         plot_configs.append({'title': "Text Attention (Word)", 'type': 'text', 'words': display_words, 'scores': agg_scores_attn})


    plot_count = len(plot_configs)
    if plot_count == 0:
         logging.error("No valid or aggregatable explanation data available to visualize.")
         fig, ax = plt.subplots(1, 1)
         ax.text(0.5, 0.5, "No explanations generated or processed.", ha='center', va='center')
         ax.axis('off')
         plt.savefig(save_path, dpi=150)
         plt.close(fig)
         return

    # --- Create Figure ---
    fig, axs = plt.subplots(1, plot_count, figsize=(6.5 * plot_count, 5.5))
    if plot_count == 1: axs = [axs] # Ensure axs is always iterable

    # --- Plot Data ---
    for i, p_config in enumerate(plot_configs):
        ax = axs[i]
        if p_config['type'] == 'image':
             plot_image_heatmap(image, p_config['scores'], ax, config=config)
             ax.set_title(p_config['title'], fontsize=10) # Set title after plotting
        elif p_config['type'] == 'text':
             plot_text_heatmap_word_level(p_config['words'], p_config['scores'], ax)
             # Title is set within plot_text_heatmap_word_level

    plt.suptitle("Multimodal Explanation (Word Level Text)", fontsize=14)
    plt.tight_layout(rect=[0, 0.01, 1, 0.93]) # Adjust rect
    try:
        plt.savefig(save_path, dpi=150)
        logging.info(f"Word-level explanation saved to {save_path}")
    except Exception as e:
        logging.error(f"Failed to save explanation figure: {e}")
    finally:
        plt.close(fig) # Ensure figure is closed even if save fails