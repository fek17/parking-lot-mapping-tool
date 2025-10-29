#!/usr/bin/env python3
"""
Example usage of the parking lot detection script.

This demonstrates how to use the detect_parking_lots function programmatically.
"""

from detect_parking_lots import detect_parking_lots

# Example 1: Basic usage with default settings
detect_parking_lots(
    input_path='input_image.png',
    output_path='output_annotated.png'
)

# Example 2: Custom settings with blue highlighting
detect_parking_lots(
    input_path='satellite_image.png',
    output_path='parking_lots_blue.png',
    alpha=0.6,  # More opaque overlay
    color=[0, 0, 255]  # Blue color
)

# Example 3: Using GPU and custom tile size
detect_parking_lots(
    input_path='large_satellite_image.png',
    output_path='parking_lots_detected.png',
    tile_size=1024,  # Larger tiles (requires more GPU memory)
    device='cuda',  # Use GPU
    alpha=0.4,  # More transparent overlay
    color=[255, 255, 0]  # Yellow color
)
