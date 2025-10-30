# PNG Parking Lot Detection Script

## Overview

The `detect_parking_lots.py` script provides a simple way to detect and visualize parking lots in large PNG images using the pretrained SegFormer model.

## Features

- Takes any large PNG image as input
- Automatically tiles large images for efficient processing
- Uses the pretrained SegFormer-large-parking model from Hugging Face
- Outputs an annotated image with parking lots highlighted
- Also saves a binary segmentation mask
- Supports GPU acceleration (CUDA) for faster processing
- Customizable overlay color and transparency

## Installation

Make sure you have all dependencies installed:

```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Basic usage:
```bash
python detect_parking_lots.py --input your_image.png --output annotated_output.png
```

With custom settings:
```bash
python detect_parking_lots.py \
    --input satellite_image.png \
    --output parking_lots_detected.png \
    --alpha 0.6 \
    --color 0,255,0 \
    --device cuda
```

### Command Line Arguments

- `--input`, `-i`: (Required) Path to input PNG image
- `--output`, `-o`: (Required) Path to output annotated PNG image
- `--model`: Hugging Face model name (default: UTEL-UIUC/SegFormer-large-parking)
- `--tile-size`: Tile size for processing (default: 512)
- `--device`: Device to use - 'cpu' or 'cuda' (default: auto-detect)
- `--alpha`: Transparency of the overlay, 0.0-1.0 (default: 0.5)
- `--color`: RGB color for highlights in format R,G,B (default: 255,0,0 for red)

### Programmatic Usage

You can also import and use the function in your own scripts:

```python
from detect_parking_lots import detect_parking_lots

# Basic usage
detect_parking_lots(
    input_path='input.png',
    output_path='output.png'
)

# With custom settings
detect_parking_lots(
    input_path='satellite.png',
    output_path='result.png',
    alpha=0.6,
    color=[0, 255, 0],  # Green
    device='cuda'
)
```

See `example_usage.py` for more examples.

## Output Files

The script produces two output files:

1. **Annotated Image**: The original image with parking lots highlighted in the specified color
   - Filename: As specified in `--output`
   - Example: `output_annotated.png`

2. **Segmentation Mask**: A binary mask showing parking lots in white (255) and background in black (0)
   - Filename: Same as output with `_mask` suffix
   - Example: `output_annotated_mask.png`

## How It Works

1. **Image Loading**: Loads the input PNG and converts to RGB if needed
2. **Tiling**: Splits large images into 512x512 tiles (configurable)
3. **Model Inference**: Runs the pretrained SegFormer model on each tile
4. **Reconstruction**: Reconstructs the full segmentation mask from tile predictions
5. **Annotation**: Creates an overlay with parking lots highlighted
6. **Output**: Saves both the annotated image and the binary mask

## Performance Tips

- **GPU Acceleration**: Use `--device cuda` if you have a NVIDIA GPU for 10-100x speedup
- **Tile Size**: Larger tiles (e.g., 1024) are faster but require more GPU memory
- **Image Format**: The script handles PNG, but works with any format PIL can read
- **Large Images**: The script automatically handles images of any size through tiling

## Example Results

After running the script, you'll see output like:

```
Using device: cuda
Loading image from satellite_image.png...
Image shape: (4096, 4096, 3)
Splitting image into 512x512 tiles...
Created 64 tiles
Loading model: UTEL-UIUC/SegFormer-large-parking...
Running inference on tiles...
Processing tiles: 100%|████████████████████| 64/64 [00:15<00:00,  4.12it/s]
Reconstructing full segmentation mask...
Creating annotated image...
Saving annotated image to parking_lots_detected.png...
Saving segmentation mask to parking_lots_detected_mask.png...

Results:
  Total pixels: 16,777,216
  Parking lot pixels: 856,342
  Parking lot coverage: 5.10%

Done! Check the output files:
  - Annotated image: parking_lots_detected.png
  - Segmentation mask: parking_lots_detected_mask.png
```

## Troubleshooting

**Model Download Issues**: The script downloads the PyTorch Lightning checkpoint (`best_model.ckpt`) from Hugging Face on first run. Make sure you have:
- Internet connection
- Sufficient disk space (~1.5GB for the model)
- The model will be cached in `.model_cache` folder for subsequent runs

**Out of Memory Errors**: If you get CUDA out of memory errors:
- Reduce `--tile-size` to 256 or 128
- Use `--device cpu` instead

**Poor Detection Quality**: The model is trained on satellite imagery. For best results:
- Use overhead/aerial images
- Ensure good image quality
- Images should show parking lots clearly from above

## Integration with Existing Pipeline

This script complements the existing GeoJSON-based pipeline:

- Use `detect_parking_lots.py` for quick visual inspection of PNG images
- Use the main notebook workflow for GeoTIFF satellite imagery with coordinate data
- Both use the same pretrained SegFormer model

## Credits

This script uses the SegFormer model from the WACV 2025 paper:
"A Pipeline and NIR-Enhanced Dataset for Parking Lot Segmentation"

Model: [UTEL-UIUC/SegFormer-large-parking](https://huggingface.co/UTEL-UIUC/SegFormer-large-parking)
