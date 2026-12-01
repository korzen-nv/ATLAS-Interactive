import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from gui.backends.factory import create_backends
from gui.backends.sam3_backend import Sam3PropagationBackend
from gui.backends.surgslot_backend import (SurgslotPropagationBackend, SurgslotClickBackend,
                                           load_surgslot_builder, surgslot_precision)


class SurgslotBackendTest(unittest.TestCase):
    def make_backend(self):
        tracker = MagicMock()
        backend = SurgslotPropagationBackend.__new__(SurgslotPropagationBackend)
        Sam3PropagationBackend.__init__(
            backend, 'unused', None, 'cpu', None, 30,
            shared_model=SimpleNamespace(tracker=tracker))
        backend._ensure_state = lambda: setattr(backend, '_state', {})
        return backend, tracker

    def test_sparse_canonical_ids_do_not_register_blank_classes(self):
        backend, tracker = self.make_backend()
        mask = torch.zeros(30, 8, 10)
        mask[1, 1:3, 1:3] = 1
        mask[29, 4:6, 4:6] = 1
        output = backend.step(torch.zeros(3, 8, 10), mask, idx_mask=False, frame_idx=0)
        self.assertEqual(backend._object_ids, {2, 30})
        self.assertEqual([call.args[2] for call in tracker.add_new_mask.call_args_list], [2, 30])
        torch.testing.assert_close(tracker.add_new_mask.call_args_list[0].args[3], mask[1])
        self.assertEqual(int(output[:, 1, 1].argmax()), 2)
        self.assertEqual(int(output[:, 4, 4].argmax()), 30)
        # Explicit zeros for an already tracked class must remain removals.
        tracker.add_new_mask.reset_mock()
        mask[1] = 0
        backend.step(torch.zeros(3, 8, 10), mask, idx_mask=False, frame_idx=1)
        self.assertEqual([call.args[2] for call in tracker.add_new_mask.call_args_list], [2, 30])
        self.assertEqual(float(tracker.add_new_mask.call_args_list[0].args[3].sum()), 0)

    def test_explicit_channel_order_is_preserved(self):
        backend, tracker = self.make_backend()
        mask = torch.zeros(2, 8, 10)
        mask[0, 0, 0] = 1
        mask[1, 1, 1] = 1
        output = backend.step(torch.zeros(3, 8, 10), mask, objects=[30, 2], idx_mask=False)
        self.assertEqual([call.args[2] for call in tracker.add_new_mask.call_args_list], [30, 2])
        self.assertEqual(int(output[:, 0, 0].argmax()), 30)
        self.assertEqual(int(output[:, 1, 1].argmax()), 2)

    def test_blank_seed_and_unseeded_frames_keep_canvas(self):
        backend, tracker = self.make_backend()
        image = torch.zeros(3, 9, 17)
        backend._state = {}  # also covers an initialized tracker after clear_memory()
        for mask, idx in [(torch.zeros(30, 9, 17), False),
                          (torch.zeros(9, 17), True), (None, True)]:
            output = backend.step(image, mask, idx_mask=idx)
            self.assertEqual(tuple(output.shape), (31, 9, 17))
            self.assertTrue(torch.all(output[0] == 1))
            self.assertFalse(output[1:].any())
        tracker.add_new_mask.assert_not_called()

    def test_new_object_after_tracking_started_replays_anchors(self):
        backend, tracker = self.make_backend()
        first = torch.zeros(8, 10)
        first[1, 1] = 2
        backend.step(torch.zeros(3, 8, 10), first, frame_idx=0)
        backend._ensure_state = lambda: None
        # Simulate the tracker after propagation began (SAM2-style lock).
        backend._state.update(obj_id_to_idx={2: 0}, tracking_has_started=True)
        tracker.add_new_mask.reset_mock()
        second = first.clone()
        second[4, 4] = 25
        backend.step(torch.zeros(3, 8, 10), second, frame_idx=309)
        tracker._reset_tracking_results.assert_called_once_with(backend._state)
        calls = [(c.args[1], c.args[2]) for c in tracker.add_new_mask.call_args_list]
        self.assertEqual(calls, [(0, 2), (309, 2), (309, 25)])
        self.assertEqual(backend._object_ids, {2, 25})

    def test_index_annotations_infer_actual_palette_ids(self):
        backend, tracker = self.make_backend()
        mask = torch.zeros(8, 10)
        mask[1, 1] = 30
        backend.step(torch.zeros(3, 8, 10), mask)
        self.assertEqual(backend._object_ids, {30})
        self.assertEqual(tracker.add_new_mask.call_args.args[2], 30)

    def test_logits_are_converted_to_canonical_probabilities(self):
        backend, tracker = self.make_backend()
        backend._state = {}
        backend._object_ids = {2, 30}
        logits = torch.tensor([[[[2., -2.]]], [[[-3., 3.]]]])
        tracker.propagate_in_video.return_value = iter([(1, [30, 2], None, logits, None)])
        output = backend.step(torch.zeros(3, 1, 2), frame_idx=1)
        torch.testing.assert_close(output[30], logits[0, 0].sigmoid())
        torch.testing.assert_close(output[2], logits[1, 0].sigmoid())
        self.assertTrue(output.min() >= 0 and output.max() <= 1)
        self.assertEqual(output.argmax(0).tolist(), [[30, 2]])

    def test_reverse_direction_and_exhaustion(self):
        backend, tracker = self.make_backend()
        backend._object_ids = {2}
        backend._state = {}
        backend.set_propagation_direction(True)
        tracker.propagate_in_video.return_value = iter([])
        with self.assertRaisesRegex(RuntimeError, 'before frame 2'):
            backend.step(torch.zeros(3, 8, 10), frame_idx=2)
        self.assertTrue(tracker.propagate_in_video.call_args.kwargs['reverse'])

    def test_missing_source_and_weights_fail_before_import(self):
        with self.assertRaisesRegex(ValueError, 'surgslot_repo'):
            load_surgslot_builder(None)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_surgslot_builder(folder)
            with patch('gui.backends.surgslot_backend.load_surgslot_builder') as builder:
                with self.assertRaisesRegex(FileNotFoundError, 'checkpoint'):
                    SurgslotPropagationBackend({'surgslot_repo': folder}, 'cuda', None)
                builder.assert_not_called()

    def test_conflicting_loaded_sam3_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'sam3').mkdir()
            (root / 'sam3/model_builder.py').touch()
            existing = SimpleNamespace(__file__='/another/sam3/__init__.py')
            with patch.dict(sys.modules, {'sam3': existing}):
                with self.assertRaisesRegex(RuntimeError, 'Restart the app'):
                    load_surgslot_builder(root)
                self.assertIs(sys.modules['sam3'], existing)

    def test_release_builder_and_autocast_context_are_used(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'weights.pt'
            checkpoint.touch()
            tracker = MagicMock()
            cfg = dict(surgslot_repo=folder, surgslot_weights=str(checkpoint), num_objects=30)
            builder = MagicMock(return_value=tracker)
            with patch('gui.backends.surgslot_backend.load_surgslot_builder',
                       return_value=(Path(folder), builder)):
                backend = SurgslotPropagationBackend(cfg, 'cuda', '/frames')
            builder.assert_called_once_with(checkpoint_path=str(checkpoint), image_size=672)
            tracker.bf16_context.__exit__.assert_called_once_with(None, None, None)
            tracker.eval.return_value.to.assert_called_once_with('cuda')
            self.assertIs(backend._tracker, tracker)
            self.assertFalse(backend.supports_text_prompts)
            with self.assertRaises(NotImplementedError):
                backend.add_text_prompt(text='liver')

    def test_invalid_resolution_and_cpu_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            SurgslotPropagationBackend({}, 'cpu', None)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'weights.pt'
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, 'multiple of 14'):
                SurgslotPropagationBackend(dict(surgslot_repo=folder,
                                                surgslot_weights=str(checkpoint),
                                                surgslot_image_size=512), 'cuda', None)

    def test_click_feature_shapes_follow_tracker_resolution(self):
        def fake_init(backend, tracker, device):
            backend._predictor = SimpleNamespace()
        with patch('gui.backends.sam3_backend.Sam3ClickBackend.__init__', fake_init):
            click = SurgslotClickBackend(SimpleNamespace(sam_image_embedding_size=48), 'cpu')
        self.assertEqual(click._predictor._bb_feat_sizes, [(192, 192), (96, 96), (48, 48)])

    def test_click_decoder_view_keeps_tracking_semantic_output(self):
        from gui.backends.surgslot_backend import _ClickTrackerView
        decoder = MagicMock(return_value=('mask', 'iou', 'tokens', 'object', 'semantic'))
        tracker = SimpleNamespace(sam_mask_decoder=decoder)
        view = _ClickTrackerView(tracker)
        self.assertEqual(view.sam_mask_decoder(), ('mask', 'iou', 'tokens', 'object'))
        self.assertEqual(tracker.sam_mask_decoder()[-1], 'semantic')
        self.assertIs(tracker.sam_mask_decoder, decoder)

    def test_factory_builds_shared_tracker_click_adapter(self):
        with patch('gui.backends.surgslot_backend.SurgslotPropagationBackend') as propagation, \
             patch('gui.backends.surgslot_backend.SurgslotClickBackend') as click:
            cfg = {'backend': 'surgslot_sam3'}
            result = create_backends(cfg, 'cuda', image_dir='/frames')
            propagation.assert_called_once_with(cfg, 'cuda', '/frames')
            click.assert_called_once_with(propagation.return_value._tracker, 'cuda')
            self.assertEqual(result, (propagation.return_value, click.return_value))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_bfloat16_does_not_leak_into_callers_precision(self):
        with torch.autocast('cuda', dtype=torch.float16):
            with surgslot_precision('cuda'):
                self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)
            self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)
