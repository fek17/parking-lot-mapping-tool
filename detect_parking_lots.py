#!/usr/bin/env python3
"""
Parking Lot Detection Script

This script takes a large PNG image, detects parking lots using a pretrained SegFormer model,
and outputs an annotated image with detected parking lots highlighted.

Usage:
    python detect_parking_lots.py --input <input_image.png> --output <output_image.png>
"""

import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from transformers import SegformerFeatureExtractor, SegformerForSemanticSegmentation
from torch import nn
import shutil
from tqdm import tqdm


def split_image_into_tiles(img, tile_size=512):
    """
    Split a large image into smaller tiles.

    Args:
        img (np.ndarray): Input image as a NumPy array (H, W, C).
        tile_size (int): Size of the tiles. Defaults to 512.

    Returns:
        list: List of tile images
        dict: Metadata about the tiling (rows, cols, original shape)
    """
    img_h, img_w, img_c = img.shape
    tiles = []
    positions = []

    for i in range(0, img_h, tile_size):
        for j in range(0, img_w, tile_size):
            # Extract tile and pad if needed
            tile = img[i:i+tile_size, j:j+tile_size, :]
            h, w, _ = tile.shape

            if h < tile_size or w < tile_size:
                padded_tile = np.zeros((tile_size, tile_size, img_c), dtype=img.dtype)
                padded_tile[:h, :w, :] = tile
                tile = padded_tile

            tiles.append(tile)
            positions.append((i, j, h, w))

    metadata = {
        'tile_size': tile_size,
        'original_shape': (img_h, img_w, img_c),
        'positions': positions
    }

    return tiles, metadata


def predict_tile(tile, feature_extractor, model, device='cpu'):
    """
    Run inference on a single tile.

    Args:
        tile (np.ndarray): Image tile as NumPy array.
        feature_extractor: SegFormer feature extractor.
        model: SegFormer model.
        device (str): Device to run inference on.

    Returns:
        np.ndarray: Predicted segmentation mask for the tile.
    """
    # Convert numpy array to PIL Image
    tile_pil = Image.fromarray(tile)

    # Prepare input
    inputs = feature_extractor(images=tile_pil, return_tensors="pt")
    pixel_values = inputs['pixel_values'].to(device)

    # Run inference
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits

    # Upsample to original tile size
    upsampled_logits = nn.functional.interpolate(
        logits,
        size=(tile.shape[0], tile.shape[1]),
        mode="bilinear",
        align_corners=False
    )

    # Get predicted class
    predicted_mask = upsampled_logits.argmax(dim=1).cpu().numpy()
    return np.squeeze(predicted_mask)


def reconstruct_segmentation(tiles_predictions, metadata):
    """
    Reconstruct the full segmentation mask from tile predictions.

    Args:
        tiles_predictions (list): List of predicted masks for each tile.
        metadata (dict): Metadata from the tiling process.

    Returns:
        np.ndarray: Full reconstructed segmentation mask.
    """
    orig_h, orig_w, _ = metadata['original_shape']
    tile_size = metadata['tile_size']
    positions = metadata['positions']

    # Initialize full mask
    full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    # Place each tile prediction in the full mask
    for pred, (i, j, h, w) in zip(tiles_predictions, positions):
        # Only use the valid portion of the tile (not padding)
        full_mask[i:i+h, j:j+w] = pred[:h, :w]

    return full_mask


def create_annotated_image(original_image, segmentation_mask, alpha=0.5, color=[255, 0, 0]):
    """
    Create an annotated image with parking lots highlighted.

    Args:
        original_image (np.ndarray): Original input image (H, W, C).
        segmentation_mask (np.ndarray): Binary segmentation mask (H, W).
        alpha (float): Transparency of the overlay. Defaults to 0.5.
        color (list): RGB color for parking lot highlights. Defaults to red.

    Returns:
        np.ndarray: Annotated image with parking lots highlighted.
    """
    # Ensure original image is RGB
    if len(original_image.shape) == 2:
        original_image = np.stack([original_image] * 3, axis=-1)
    elif original_image.shape[2] == 4:
        original_image = original_image[:, :, :3]

    # Create a copy of the original image
    annotated = original_image.copy().astype(np.float32)

    # Create colored overlay for parking lots (class 1)
    parking_mask = (segmentation_mask == 1)

    # Apply colored overlay
    for c in range(3):
        annotated[:, :, c] = np.where(
            parking_mask,
            annotated[:, :, c] * (1 - alpha) + color[c] * alpha,
            annotated[:, :, c]
        )

    return annotated.astype(np.uint8)


def detect_parking_lots(input_path, output_path, model_name="UTEL-UIUC/SegFormer-large-parking",
                       tile_size=512, device=None, alpha=0.5, color=[255, 0, 0]):
    """
    Main function to detect parking lots in an image and create an annotated output.

    Args:
        input_path (str): Path to input PNG image.
        output_path (str): Path to save the annotated output image.
        model_name (str): Hugging Face model name. Defaults to pretrained parking lot model.
        tile_size (int): Size of tiles for processing. Defaults to 512.
        device (str): Device to run inference on ('cpu' or 'cuda'). Auto-detected if None.
        alpha (float): Transparency of the overlay. Defaults to 0.5.
        color (list): RGB color for parking lot highlights. Defaults to red [255, 0, 0].
    """
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load the image
    print(f"Loading image from {input_path}...")
    image = Image.open(input_path)

    # Convert to RGB if necessary
    if image.mode != 'RGB':
        print(f"Converting image from {image.mode} to RGB...")
        image = image.convert('RGB')

    img_array = np.array(image)
    print(f"Image shape: {img_array.shape}")

    # Split into tiles
    print(f"Splitting image into {tile_size}x{tile_size} tiles...")
    tiles, metadata = split_image_into_tiles(img_array, tile_size=tile_size)
    print(f"Created {len(tiles)} tiles")

    # Load the model and feature extractor
    print(f"Loading model: {model_name}...")
    try:
        feature_extractor = SegformerFeatureExtractor.from_pretrained(model_name)
        model = SegformerForSemanticSegmentation.from_pretrained(model_name)
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure you have internet connection and the model exists on Hugging Face.")
        return

    # Run inference on each tile
    print("Running inference on tiles...")
    predictions = []
    for i, tile in enumerate(tqdm(tiles, desc="Processing tiles")):
        pred = predict_tile(tile, feature_extractor, model, device=device)
        predictions.append(pred)

    # Reconstruct full segmentation mask
    print("Reconstructing full segmentation mask...")
    full_mask = reconstruct_segmentation(predictions, metadata)

    # Create annotated image
    print("Creating annotated image...")
    annotated_image = create_annotated_image(img_array, full_mask, alpha=alpha, color=color)

    # Save the output
    print(f"Saving annotated image to {output_path}...")
    Image.fromarray(annotated_image).save(output_path, quality=95)

    # Also save the raw segmentation mask
    mask_output_path = output_path.replace('.png', '_mask.png')
    print(f"Saving segmentation mask to {mask_output_path}...")
    Image.fromarray((full_mask * 255).astype(np.uint8)).save(mask_output_path)

    # Print statistics
    total_pixels = full_mask.size
    parking_pixels = np.sum(full_mask == 1)
    parking_percentage = (parking_pixels / total_pixels) * 100
    print(f"\nResults:")
    print(f"  Total pixels: {total_pixels:,}")
    print(f"  Parking lot pixels: {parking_pixels:,}")
    print(f"  Parking lot coverage: {parking_percentage:.2f}%")
    print(f"\nDone! Check the output files:")
    print(f"  - Annotated image: {output_path}")
    print(f"  - Segmentation mask: {mask_output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Detect parking lots in a PNG image and create an annotated output."
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path to input PNG image'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='Path to output annotated PNG image'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='UTEL-UIUC/SegFormer-large-parking',
        help='Hugging Face model name (default: UTEL-UIUC/SegFormer-large-parking)'
    )
    parser.add_argument(
        '--tile-size',
        type=int,
        default=512,
        help='Tile size for processing (default: 512)'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default=None,
        help='Device to run inference on (default: auto-detect)'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Transparency of the overlay (0.0-1.0, default: 0.5)'
    )
    parser.add_argument(
        '--color',
        type=str,
        default='255,0,0',
        help='RGB color for parking lot highlights (default: 255,0,0 for red)'
    )

    args = parser.parse_args()

    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.")
        sys.exit(1)

    # Parse color
    try:
        color = [int(c) for c in args.color.split(',')]
        if len(color) != 3 or any(c < 0 or c > 255 for c in color):
            raise ValueError
    except ValueError:
        print("Error: Color must be in format 'R,G,B' with values 0-255.")
        sys.exit(1)

    # Run detection
    detect_parking_lots(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        tile_size=args.tile_size,
        device=args.device,
        alpha=args.alpha,
        color=color
    )


if __name__ == "__main__":
    main()
