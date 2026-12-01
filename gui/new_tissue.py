"""Detect tissue newly exposed during propagation and label it with the auto-labeller.

Memory-based propagation only re-finds objects it already holds, so tissue that
comes into view during a large motion (e.g. rotating the gallbladder) stays
unlabelled.  Unlabelled pixels are allowed, so the trigger is *growth* of the
unlabelled area relative to a baseline, sustained for a few frames.  When it
fires, the auto-labeller's result is merged into unlabelled pixels only.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def unlabelled_fraction(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask == 0)) / mask.size


class NewTissueTrigger:
    """Fires when the unlabelled area grows by ``growth`` (fraction of the frame)
    over the baseline for ``persist`` consecutive frames.  After each detector run
    the baseline is reset and the trigger stays quiet for ``cooldown`` frames, so
    regions the user leaves unlabelled on purpose do not re-trigger it.
    """

    def __init__(self, growth: float = 0.03, persist: int = 3, cooldown: int = 15) -> None:
        self.growth = growth
        self.persist = max(1, int(persist))
        self.cooldown = max(0, int(cooldown))
        self._baseline = 0.0
        self._streak = 0
        self._quiet = 0

    def reset(self, mask: np.ndarray) -> None:
        """Start a run: the anchor frame's unlabelled area is the baseline."""
        self._baseline = unlabelled_fraction(mask)
        self._streak = 0
        self._quiet = 0

    def rebase(self, mask: np.ndarray) -> None:
        """After a detector run (filled or not): accept the remaining area, cool down."""
        self._baseline = unlabelled_fraction(mask)
        self._streak = 0
        self._quiet = self.cooldown

    def update(self, mask: np.ndarray) -> bool:
        frac = unlabelled_fraction(mask)
        # Tracked objects re-covering the gap lowers the baseline too.
        self._baseline = min(self._baseline, frac)
        if self._quiet > 0:
            self._quiet -= 1
            return False
        if frac - self._baseline >= self.growth:
            self._streak += 1
        else:
            self._streak = 0
        return self._streak >= self.persist


def merge_new_regions(mask: np.ndarray, proposal: np.ndarray,
                      min_area_px: int) -> Tuple[np.ndarray, int]:
    """Copy auto-label regions into unlabelled pixels of ``mask``.

    Only connected components of at least ``min_area_px`` pixels are kept, so
    thin slivers along object boundaries are ignored.  Existing labels are
    never overwritten.

    Returns:
        (merged mask, number of pixels added)
    """
    candidate = (mask == 0) & (proposal > 0)
    merged = mask.copy()
    added = 0
    for obj_id in np.unique(proposal[candidate]):
        region = (candidate & (proposal == obj_id)).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= min_area_px:
                merged[comp == i] = obj_id
                added += area
    return merged, added
