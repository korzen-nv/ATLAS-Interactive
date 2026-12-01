"""Regression tests for segmentation/propagation workflow bugs."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from gui.backends.sam2_backend import Sam2PropagationBackend
from gui.backends.sam3_backend import Sam3PropagationBackend
from gui.cutie.inference.kv_memory_store import KeyValueMemoryStore

REPO = Path(__file__).resolve().parents[1]


def _token(marker: float) -> torch.Tensor:
    # (bs=1, C=1, N=1) tensor whose single value identifies the frame
    return torch.full((1, 1, 1), marker)


class KVStorePermanentResetTest(unittest.TestCase):
    def _add(self, store, marker, as_permanent):
        store.add(_token(marker), {1: _token(marker)}, _token(marker), None,
                  as_permanent=as_permanent)

    def test_keys_and_values_stay_aligned_after_clearing_permanent(self):
        store = KeyValueMemoryStore(save_selection=False, save_usage=True)
        self._add(store, 0., 'first')  # permanent seed
        self._add(store, 1., 'no')
        self._add(store, 2., 'no')
        store.clear_permanent_memory()
        self._add(store, 9., 'first')  # next propagation seed re-arms 'first'

        bucket = store.buckets and next(iter(store.buckets))
        keys = store.k[bucket].flatten().tolist()
        self.assertEqual(keys, [9., 1., 2.])
        self.assertEqual(store.v[1].flatten().tolist(), keys)
        self.assertEqual(store.v_t[1].flatten().tolist(), keys)
        self.assertEqual(store.s[bucket].flatten().tolist(), keys)
        self.assertEqual(store.perm_end_pt[bucket], 1)
        # usage counters cover only the non-permanent part
        self.assertEqual(store.use_cnt[bucket].shape[-1], 2)

    def test_first_on_populated_permanent_bucket_appends(self):
        store = KeyValueMemoryStore(save_selection=False, save_usage=True)
        self._add(store, 0., 'first')
        self._add(store, 1., 'first')  # permanent already exists -> normal memory
        bucket = next(iter(store.buckets))
        self.assertEqual(store.k[bucket].flatten().tolist(), [0., 1.])
        self.assertEqual(store.v[1].flatten().tolist(), [0., 1.])


def _make_sam2():
    backend = Sam2PropagationBackend.__new__(Sam2PropagationBackend)
    predictor = MagicMock()
    backend._predictor = predictor
    backend._device = 'cpu'
    backend._image_dir = None
    backend._num_objects = 30
    backend._state = {}
    backend._propagation_gen = None
    backend._curr_ti = -1
    backend._reverse = False
    backend._object_ids = set()
    backend._permanent_anchors = {}
    backend._all_anchors = {}
    backend._ensure_state = lambda: None
    return backend, predictor


def _make_sam3():
    tracker = MagicMock()
    backend = Sam3PropagationBackend.__new__(Sam3PropagationBackend)
    Sam3PropagationBackend.__init__(backend, 'unused', None, 'cpu', None, 30,
                                    shared_model=SimpleNamespace(tracker=tracker))
    backend._ensure_state = lambda: setattr(backend, '_state', backend._state or {})
    backend._state = {}
    return backend, tracker


def _prob_stack(h=6, w=8):
    """(30, H, W) probability stack as passed by the controller (curr_prob[1:])."""
    prob = torch.zeros(30, h, w)
    prob[1, 1:3, 1:3] = 1.  # object 2
    prob[4, 4:6, 4:6] = 1.  # object 5
    return prob


class SamBackendRegressionTest(unittest.TestCase):
    def test_sam2_propagation_returns_probabilities(self):
        backend, predictor = _make_sam2()
        backend._object_ids = {2}
        logits = torch.tensor([[[[8., -8.]]]])
        predictor.propagate_in_video.return_value = iter([(1, [2], logits)])
        out = backend.step(torch.zeros(3, 1, 2), frame_idx=1)
        torch.testing.assert_close(out[2], logits[0, 0].sigmoid())
        self.assertTrue(out.min() >= 0 and out.max() <= 1)
        self.assertEqual(int(out[:, 0, 0].argmax()), 2)
        self.assertEqual(int(out[:, 0, 1].argmax()), 0)

    def test_sam3_propagation_returns_probabilities(self):
        backend, tracker = _make_sam3()
        backend._object_ids = {2}
        logits = torch.tensor([[[[8., -8.]]]])
        tracker.propagate_in_video.return_value = iter([(1, [2], None, logits, None)])
        out = backend.step(torch.zeros(3, 1, 2), frame_idx=1)
        torch.testing.assert_close(out[2], logits[0, 0].sigmoid())
        self.assertTrue(out.min() >= 0 and out.max() <= 1)

    def _assert_replay_uses_2d_masks(self, backend, add_new_mask):
        prob = _prob_stack()
        backend.step(torch.zeros(3, 6, 8), prob, idx_mask=False, frame_idx=3,
                     force_permanent=True)
        add_new_mask.reset_mock()
        backend.clear_non_permanent_memory()
        replayed = {c.args[2]: c.args[3] for c in add_new_mask.call_args_list}
        for obj_id, ch in ((2, 1), (5, 4)):
            self.assertEqual(replayed[obj_id].dim(), 2)
            torch.testing.assert_close(replayed[obj_id], prob[ch])
        for c in add_new_mask.call_args_list:
            self.assertEqual(c.args[1], 3)

    def test_sam2_clear_non_permanent_replays_prob_anchor_as_2d_masks(self):
        backend, predictor = _make_sam2()
        self._assert_replay_uses_2d_masks(backend, predictor.add_new_mask)

    def test_sam3_clear_non_permanent_replays_prob_anchor_as_2d_masks(self):
        backend, tracker = _make_sam3()
        self._assert_replay_uses_2d_masks(backend, tracker.add_new_mask)


class ControllerRegressionTest(unittest.TestCase):
    def test_mouse_motion_handler_is_defined_once(self):
        tree = ast.parse((REPO / 'gui/main_controller.py').read_text())
        cls = next(n for n in tree.body
                   if isinstance(n, ast.ClassDef) and n.name == 'MainController')
        names = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(names.count('on_mouse_motion_xy'), 1)

    def test_play_timer_does_not_move_curr_ti_before_slider_update(self):
        from gui.main_controller import MainController
        for step_fn, start, expected in ((MainController.on_play_video_timer, 5, 6),
                                         (MainController.on_play_video_timer_x4, 5, 15),
                                         (MainController.on_play_video_timer, 19, 0)):
            ctrl = SimpleNamespace(curr_ti=start, T=20, gui=MagicMock())
            ctrl._advance_playback = lambda s, c=ctrl: MainController._advance_playback(c, s)
            step_fn(ctrl)
            # curr_ti must still be the old frame when the slider handler saves the mask
            self.assertEqual(ctrl.curr_ti, start)
            ctrl.gui.tl_slider.setValue.assert_called_once_with(expected)


if __name__ == '__main__':
    unittest.main()
