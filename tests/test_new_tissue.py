"""Newly exposed tissue detection during propagation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from PIL import Image
from PySide6.QtWidgets import QApplication

from gui.backends.base import MemoryStatus
from gui.cutie.utils.palette import NUM_OBJECTS
from gui.new_tissue import NewTissueTrigger, merge_new_regions, unlabelled_fraction

H, W, T = 48, 64, 10
TRACKED, NEW = 2, 9


def frame(unlabelled_cols: int) -> np.ndarray:
    mask = np.full((H, W), TRACKED, np.uint8)
    if unlabelled_cols:
        mask[:, -unlabelled_cols:] = 0
    return mask


class TriggerTest(unittest.TestCase):
    def test_growth_must_persist(self):
        trig = NewTissueTrigger(growth=0.1, persist=2, cooldown=0)
        trig.reset(frame(0))
        self.assertFalse(trig.update(frame(8)))   # 12.5% but only 1 frame
        self.assertTrue(trig.update(frame(8)))

    def test_preexisting_unlabelled_area_does_not_trigger(self):
        trig = NewTissueTrigger(growth=0.1, persist=1, cooldown=0)
        trig.reset(frame(32))                      # 50% unlabelled at the anchor
        self.assertFalse(trig.update(frame(32)))
        self.assertFalse(trig.update(frame(34)))   # +3% < growth
        self.assertTrue(trig.update(frame(40)))

    def test_rebase_accepts_area_and_cools_down(self):
        trig = NewTissueTrigger(growth=0.1, persist=1, cooldown=2)
        trig.reset(frame(0))
        self.assertTrue(trig.update(frame(16)))
        trig.rebase(frame(16))                     # user leaves it unlabelled
        self.assertFalse(trig.update(frame(40)))   # cooldown
        self.assertFalse(trig.update(frame(40)))
        self.assertTrue(trig.update(frame(40)))    # grew again beyond new baseline
        trig.rebase(frame(40))
        self.assertFalse(trig.update(frame(40)))

    def test_baseline_follows_recovered_coverage(self):
        trig = NewTissueTrigger(growth=0.1, persist=1, cooldown=0)
        trig.reset(frame(16))
        self.assertFalse(trig.update(frame(0)))    # tracker re-covered the gap
        self.assertTrue(trig.update(frame(8)))     # growth measured from the new low


class MergeTest(unittest.TestCase):
    def test_only_unlabelled_pixels_and_large_components(self):
        mask = frame(16)
        proposal = np.zeros((H, W), np.uint8)
        proposal[:, 40:] = NEW          # overlaps tracked cols 40..47 + new cols 48..63
        proposal[0, 0] = 5              # sits on a labelled pixel
        merged, added = merge_new_regions(mask, proposal, min_area_px=50)
        self.assertEqual(added, 16 * H)
        np.testing.assert_array_equal(merged[:, :48], TRACKED)   # never overwritten
        np.testing.assert_array_equal(merged[:, 48:], NEW)

    def test_small_slivers_are_ignored(self):
        mask = frame(16)
        proposal = np.zeros((H, W), np.uint8)
        proposal[:2, 60:] = NEW         # 8 px
        merged, added = merge_new_regions(mask, proposal, min_area_px=50)
        self.assertEqual(added, 0)
        np.testing.assert_array_equal(merged, mask)

    def test_unlabelled_fraction(self):
        self.assertAlmostEqual(unlabelled_fraction(frame(16)), 0.25)


class ShrinkingTracker:
    """Fake propagation backend: the tracked object loses 6 columns per frame (as if the
    camera rotated), but anything re-anchored as object NEW is tracked from then on."""

    def __init__(self, shrink=6):
        self.anchors = []     # (frame_idx, set of object ids)
        self.has_new = False
        self.cleared = 0
        self.shrink = shrink

    def clear_non_permanent_memory(self):
        self.cleared += 1

    def _prob(self, mask):
        prob = torch.zeros(NUM_OBJECTS + 1, H, W)
        prob.scatter_(0, torch.from_numpy(mask).long()[None], 1.0)
        return prob

    def step(self, image, mask=None, objects=None, *, frame_idx=None, idx_mask=True,
             end=False, force_permanent=False):
        if mask is not None:
            ids = {int(i) + 1 for i in (mask.flatten(1).amax(1) > 0.5).nonzero().flatten()}
            self.anchors.append((frame_idx, ids))
            self.has_new = self.has_new or NEW in ids
            return torch.cat([1 - mask.amax(0, keepdim=True), mask])
        cols = min(self.shrink * frame_idx, W)
        out = frame(cols)
        if self.has_new and cols:
            out[:, -cols:] = NEW
        return self._prob(out)

    def clear_sensory_memory(self):
        pass

    def output_prob_to_mask(self, prob):
        return prob.argmax(0)

    def update_config(self, cfg):
        pass

    def get_memory_status(self):
        return MemoryStatus()


class FakeAutoSeg:
    name = 'fake'

    def __init__(self):
        self.calls = 0

    def segment(self, image_np):
        self.calls += 1
        return np.full(image_np.shape[:2], NEW, np.uint8)


class PropagationNewTissueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make(self, mode, persist=2):
        from gui.main_controller import MainController
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / 'v' / 'images').mkdir(parents=True)
        for ti in range(T):
            Image.fromarray(np.full((H, W, 3), ti * 10, np.uint8)).save(
                root / 'v' / 'images' / f'{ti:07d}.png')
        config_dir = str(Path(__file__).resolve().parents[1] / 'gui/cutie/config')
        with initialize_config_dir(version_base='1.3.2', config_dir=config_dir):
            cfg = compose(config_name='gui_config')
        with open_dict(cfg):
            cfg.workspace = str(root / 'v')
            cfg.workspace_root = str(root)
            cfg.images = cfg.video = None
            cfg.device = 'cpu'
            cfg.amp = False
            cfg.num_objects = NUM_OBJECTS
            cfg.use_gl_canvas = False
            cfg.preload = False
            cfg.new_tissue_detect = True
            cfg.new_tissue_mode = mode
            cfg.new_tissue_growth = 0.05
            cfg.new_tissue_persist = persist
            cfg.new_tissue_cooldown = 0
            cfg.new_tissue_min_area = 0.01
        self.tracker = ShrinkingTracker()
        with patch('gui.main_controller.create_backends',
                   return_value=(self.tracker, MagicMock())):
            c = MainController(cfg)
        self.addCleanup(self.close, c)
        c._auto_seg = self.seg = FakeAutoSeg()
        c.curr_mask = frame(0)
        c.curr_prob = self.tracker._prob(c.curr_mask)
        c.save_current_mask()
        return c

    def close(self, c):
        c.close()
        c.gui._replacing = True
        c.gui.close()
        c.gui.deleteLater()
        self.app.processEvents()

    def saved(self, c, ti):
        c.res_man.flush()
        path = Path(c.res_man.mask_dir) / f'{ti:07d}.png'
        return np.array(Image.open(path)) if path.exists() else None

    def test_review_mode_stops_at_trigger_frame_with_suggestion(self):
        c = self.make('review')
        c.on_forward_propagation()
        # 6 cols/frame = 9.4% growth; persist=2 -> fires on frame 2
        self.assertEqual(self.seg.calls, 1)
        self.assertEqual(c.curr_ti, 2)
        self.assertFalse(c.propagating)
        np.testing.assert_array_equal(c.curr_mask[:, :W - 12], TRACKED)
        np.testing.assert_array_equal(c.curr_mask[:, W - 12:], NEW)
        np.testing.assert_array_equal(self.saved(c, 2), c.curr_mask)
        self.assertIsNone(self.saved(c, 3))   # dispatched frame discarded, nothing beyond
        self.assertEqual([a for a in self.tracker.anchors if a[0] != 0], [])

        # undo restores the propagated mask without the suggestion
        c.on_undo()
        np.testing.assert_array_equal(c.curr_mask, frame(12))

    def test_accept_mode_reanchors_and_keeps_propagating(self):
        c = self.make('accept')
        c.on_forward_propagation()
        self.assertEqual(self.seg.calls, 1)
        self.assertIn((2, {TRACKED, NEW}), self.tracker.anchors)
        self.assertEqual(self.tracker.cleared, 1)  # stale working memory dropped first
        for ti in range(2, T):
            mask = self.saved(c, ti)
            self.assertIsNotNone(mask, ti)
            self.assertFalse((mask == 0).any(), f'frame {ti} has unlabelled pixels')
        # frame 3 was dispatched before the fill; it must have been recomputed
        np.testing.assert_array_equal(self.saved(c, 3)[:, W - 18:], NEW)

    def test_trigger_on_final_frame_is_not_dropped(self):
        for mode in ('review', 'accept'):
            with self.subTest(mode=mode):
                c = self.make(mode, persist=T - 1)   # fires exactly on the last frame
                c.on_forward_propagation()
                self.assertEqual(self.seg.calls, 1)
                self.assertEqual(c.curr_ti, T - 1)
                self.assertFalse((self.saved(c, T - 1) == 0).any())

    def test_disabled_never_calls_autoseg(self):
        c = self.make('review')
        c.gui.new_tissue_checkbox.setChecked(False)
        c.on_forward_propagation()
        self.assertEqual(self.seg.calls, 0)
        self.assertTrue((self.saved(c, T - 1) == 0).any())


if __name__ == '__main__':
    unittest.main()
