"""Palette and class metadata for ATLAS mask visualization and UI.

Index 0 remains the implicit empty/background channel used internally by the
app. Named classes start at 1 and are the source of truth for the GUI class
count.
"""

from __future__ import annotations

import numpy as np


color_palette = {
    1: (200, 150, 100),   # Abdominal wall - Beige
    2: (150, 100, 50),    # Liver - Brown
    3: (255, 150, 50),    # Liver ligament - Orange
    4: (0, 255, 0),       # GI Tract - Green
    5: (255, 200, 100),   # Omentum - Light Orange
    6: (180, 180, 0),     # Connective tissue - Olive Yellow
    7: (255, 0, 0),       # Blood - Red
    8: (255, 255, 255),   # Coagulated tissue - White
    9: (255, 255, 0),     # Fat - Yellow
    10: (120, 120, 80),   # Other tissue A - Olive Gray
    11: (0, 200, 255),    # Gallbladder Fundus - Teal
    12: (0, 150, 200),    # Gallbladder Body - Deep Teal
    13: (0, 100, 255),    # Gallbladder Neck - Light Blue
    14: (255, 105, 180),  # Gallbladder Resection Bed / Cystic plate - Light Pink
    15: (0, 255, 255),    # Cystic duct - Cyan
    16: (180, 0, 0),      # Cystic artery - Dark Red
    17: (247, 255, 0),    # Fatty Tissue - Bright Yellow
    18: (90, 90, 60),     # Other tissue B - Dark Olive
    19: (60, 60, 40),     # Other tissue C - Deep Olive
    20: (200, 0, 200),    # Other instrument - Purple
    21: (0, 0, 255),      # Monopolar hook - Blue
    22: (0, 0, 180),      # Grasper - Dark Blue
    23: (0, 0, 100),      # Curved scissors - Navy
    24: (0, 0, 50),       # Scissors CMR Blue Cover - Dark Navy
    25: (80, 0, 160),     # Clipping tool - Indigo
    26: (140, 0, 220),    # Clip - Violet
    27: (160, 160, 160),  # Shaft - Gray
    28: (255, 180, 255),  # Endobag - Light Magenta
    29: (50, 50, 50),     # HUD Overlay - Dark Gray
    30: (0, 0, 0),        # Background - Black
}


custom_names = {
    1: "Abdominal wall",
    2: "Liver",
    3: "Liver ligament",
    4: "GI Tract",
    5: "Omentum",
    6: "Connective tissue",
    7: "Blood",
    8: "Coagulated tissue",
    9: "Fat",
    10: "Other tissue A",
    11: "Gallbladder Fundus",
    12: "Gallbladder Body",
    13: "Gallbladder Neck",
    14: "Gallbladder Resection Bed / Cystic plate",
    15: "Cystic duct",
    16: "Cystic artery",
    17: "Fatty Tissue",
    18: "Other tissue B",
    19: "Other tissue C",
    20: "Other instrument",
    21: "Monopolar hook",
    22: "Grasper",
    23: "Curved scissors",
    24: "Scissors CMR Blue Cover",
    25: "Clipping tool",
    26: "Clip",
    27: "Shaft",
    28: "Endobag",
    29: "HUD Overlay",
    30: "Background",
}


NUM_OBJECTS = max(custom_names, default=0)
_PALETTE_SIZE = max(NUM_OBJECTS, max(color_palette, default=0)) + 1

custom_palette_np = np.array(
    [color_palette.get(i, (0, 0, 0)) for i in range(_PALETTE_SIZE)],
    dtype=np.uint8,
)
custom_palette = custom_palette_np.tobytes()
