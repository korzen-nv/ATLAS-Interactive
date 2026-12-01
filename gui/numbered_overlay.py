"""Shared label rasterization for CPU exports and the transparent GL label layer."""
import cv2
import numpy as np


def number_layer(mask, min_area=20):
    layer = np.zeros((*mask.shape, 4), dtype=np.uint8)
    for obj in np.unique(mask):
        if obj == 0:
            continue
        count, labels, stats, centers = cv2.connectedComponentsWithStats(
            (mask == obj).astype(np.uint8), connectivity=8)
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] < min_area:
                continue
            # Nearest actual component pixel to its centroid; stays within
            # concave components where the centroid can fall outside the mask.
            ys, xs = np.where(labels == component)
            cx, cy = centers[component]
            nearest = np.argmin((xs - cx)**2 + (ys - cy)**2)
            text = str(int(obj))
            (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
            x = int(np.clip(xs[nearest] - width // 2, 0, max(0, mask.shape[1] - width)))
            y = int(np.clip(ys[nearest] + height // 2, height, max(height, mask.shape[0] - 1)))
            for color, thickness in [((0, 0, 0, 255), 3), ((255, 255, 255, 255), 1)]:
                cv2.putText(layer, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5,
                            color, thickness, cv2.LINE_8)
    return layer


def composite_numbers(image, mask):
    layer = number_layer(mask)
    result = image.copy()
    visible = layer[..., 3] > 0
    result[visible] = layer[visible, :3]
    return result
