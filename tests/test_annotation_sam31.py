import unittest
from unittest.mock import MagicMock, patch
import torch
from gui.backends.sam31_backend import Sam31PropagationBackend
from annotation.evaluate import scores
import numpy as np
from PIL import Image
from annotation.references import palette_kind
from gui.cutie.utils.palette import custom_palette_np


class PaletteContractTest(unittest.TestCase):

    def test_changed_later_class_color_is_rejected(self):
        image = Image.fromarray(np.zeros((2, 2), np.uint8), mode='P')
        colors = custom_palette_np.flatten().tolist()
        image.putpalette(colors)
        self.assertEqual(palette_kind(image), 'current30')
        colors[60] ^= 1
        image.putpalette(colors)
        with self.assertRaisesRegex(ValueError, 'Unknown palette'):
            palette_kind(image)


class SamContractTest(unittest.TestCase):

    def test_shared_model_uses_evaluation_mode(self):
        model = MagicMock()
        with patch.object(Sam31PropagationBackend, '_patch_get_image_feature'):
            Sam31PropagationBackend(None, 'cpu', None, 30, shared_model=model)
        model.eval.assert_called_once_with()

    def backend(self):
        b = Sam31PropagationBackend.__new__(Sam31PropagationBackend)
        b._device = 'cpu'
        b._num_objects = 30
        b._curr_ti = 5
        b._reverse = False
        b._model = MagicMock()
        b._state = {}
        b._all_anchors = {}
        b._permanent_anchors = {}
        b._object_ids = set()
        return b

    def test_exhausted_generator_is_error(self):
        b = self.backend()
        b._propagation_gen = iter([])
        with self.assertRaisesRegex(RuntimeError, 'exhausted'):
            b._step_propagate()

    def test_malformed_logits_is_error(self):
        b = self.backend()
        b._propagation_gen = iter([(5, [2], None, torch.zeros(2, 1, 3, 3))])
        with self.assertRaisesRegex(RuntimeError, 'Malformed'):
            b._step_propagate()

    def test_empty_anchor_replaces_existing_mask(self):
        b = self.backend()
        b._all_anchors[5] = (torch.ones(3, 3, dtype=torch.long) * 2, [2])
        b._replay_anchors = MagicMock()
        result = b._step_with_mask(torch.zeros(3, 3, dtype=torch.long), [2],
                                   idx_mask=True,
                                   force_permanent=True)
        self.assertEqual(tuple(result.shape), (31, 3, 3))
        self.assertTrue((result[0] == 1).all())
        self.assertFalse(b._all_anchors[5][0].any())
        b._replay_anchors.assert_called_once()

    def test_empty_anchor_keeps_absent_object_in_replay(self):
        b = self.backend()
        b._all_anchors = {
            0: (torch.ones(3, 3, dtype=torch.long) * 2, [2]),
            5: (torch.zeros(3, 3, dtype=torch.long), [2])
        }
        b._replay_anchors()
        self.assertEqual(b._model.add_new_masks.call_count, 2)
        calls = b._model.add_new_masks.call_args_list
        self.assertEqual(calls[-1].args[2], [2])
        self.assertFalse(calls[-1].args[3].any())
        b.set_propagation_direction(True)
        self.assertTrue(b._reverse)

    def test_first_click_has_no_empty_mask_prompt(self):
        from gui.backends.sam31_backend import Sam31ClickBackend
        b = Sam31ClickBackend.__new__(Sam31ClickBackend)
        b._device = 'cpu'
        b._anchored = False
        b._predictor = MagicMock()
        b._predictor.predict.return_value = (np.ones((1, 3, 3)), None, np.ones((1, 2, 2)))
        b.interact(torch.zeros(1, 3, 3, 3), 1, 1, True, torch.zeros(1, 1, 3, 3))
        self.assertIsNone(b._predictor.predict.call_args.kwargs['mask_input'])
        b.interact(torch.zeros(1, 3, 3, 3), 2, 2, False, None)
        self.assertIsNotNone(b._predictor.predict.call_args.kwargs['mask_input'])

    def test_lazy_frames_match_native_sam_preprocessing(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from gui.backends.lazy_frames import Sam31LazyFrames
        from sam3.model.io_utils import AsyncImageFrameLoader
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for frame in range(3):
                path = Path(directory) / f'{frame:07d}.jpg'
                Image.fromarray(
                    np.random.default_rng(frame).integers(0, 256, (12, 20, 3),
                                                          dtype=np.uint8)).save(path)
                paths.append(str(path))
            mean = torch.tensor((.5, .5, .5), dtype=torch.float16)[:, None, None]
            native = AsyncImageFrameLoader(paths, 16, True, mean, mean)
            native.thread.join()
            lazy = Sam31LazyFrames(directory, 16, capacity=1)
            for frame in [0, 2, 1, 0]:
                torch.testing.assert_close(lazy[frame], native[frame], atol=0, rtol=0)
                self.assertLessEqual(len(lazy.cache), 1)
            self.assertEqual((lazy.video_height, lazy.video_width), (12, 20))

    def test_metrics_identity_absent_and_swap(self):
        a = np.zeros((20, 20), np.uint8)
        a[3:12, 4:15] = 2
        self.assertEqual(scores(a, a)[0]['boundary_f'], 1.)
        self.assertEqual(scores(a, a)[0]['dice'], 1.)
        self.assertEqual(scores(np.zeros_like(a), np.zeros_like(a)), [])
        b = a.copy()
        b[b == 2] = 12
        rows = scores(b, a)
        self.assertTrue(all(r['iou'] == 0 for r in rows))
        self.assertTrue(next(r for r in rows if r['class_id'] == 12)['false_appearance'])


if __name__ == '__main__': unittest.main()
