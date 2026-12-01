"""Tests for the pluggable auto-label (auto-segmentation) backends."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from omegaconf import OmegaConf

from gui.backends import factory
from gui.backends.sam31_text_seg import (Sam31TextSegBackend, compose_label_map,
                                         detector_state_dict, load_detector_weights)


def _det(obj_id, masks, scores):
    return obj_id, torch.tensor(masks, dtype=torch.float32), torch.tensor(scores)


class ComposeLabelMapTest(unittest.TestCase):
    def test_overlap_goes_to_higher_score_times_prob(self):
        a = _det(2, [[[0.9, 0.9, 0.0]]], [0.5])   # conf .45 at px0, px1
        b = _det(12, [[[0.6, 0.9, 0.9]]], [0.9])  # conf .54, .81, .81
        labels = compose_label_map([a, b], (1, 3))
        np.testing.assert_array_equal(labels, [[12, 12, 12]])
        labels = compose_label_map([b, a], (1, 3))  # order-independent
        np.testing.assert_array_equal(labels, [[12, 12, 12]])

    def test_low_mask_prob_is_not_claimed(self):
        labels = compose_label_map([_det(2, [[[0.4, 0.6]]], [1.0])], (1, 2))
        np.testing.assert_array_equal(labels, [[0, 2]])

    def test_instances_of_one_class_merge(self):
        labels = compose_label_map([_det(22, [[[1, 0]], [[0, 1]]], [0.9, 0.8])], (1, 2))
        np.testing.assert_array_equal(labels, [[22, 22]])

    def test_fallback_only_fills_unlabeled_pixels(self):
        specific = _det(22, [[[1.0, 0.0, 0.0]]], [0.6])
        generic = _det(20, [[[1.0, 1.0, 0.0]]], [0.99])
        labels = compose_label_map([generic, specific], (1, 3), fallback_ids=[20])
        np.testing.assert_array_equal(labels, [[22, 20, 0]])

    def test_empty_detections(self):
        empty = (2, torch.zeros(0, 2, 2), torch.zeros(0))
        labels = compose_label_map([empty], (2, 2))
        self.assertEqual(labels.dtype, np.uint8)
        self.assertFalse(labels.any())


class DetectorWeightsTest(unittest.TestCase):
    def test_multiplex_checkpoint_keeps_only_detector(self):
        ckpt = {'model': {'detector.backbone.w': 1, 'tracker.model.x': 2}}
        self.assertEqual(detector_state_dict(ckpt), {'backbone.w': 1})

    def test_bare_checkpoint_passes_through(self):
        ckpt = {'backbone.w': 1, 'transformer.y': 2, 'tracker.z': 3}
        self.assertEqual(detector_state_dict(ckpt), {'backbone.w': 1, 'transformer.y': 2})

    def test_tracker_only_checkpoint_is_rejected(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        with self.assertRaisesRegex(ValueError, 'not a SAM 3.1 detector checkpoint'):
            load_detector_weights(model, {'tracker.model.w': torch.zeros(1)}, 'x.pt')

    def test_detector_checkpoint_loads(self):
        model = torch.nn.Linear(2, 2)
        sd = {f'detector.{k}': torch.full_like(v, 7.) for k, v in model.state_dict().items()}
        load_detector_weights(model, sd)
        self.assertTrue(torch.all(model.weight == 7.))


class Sam31TextSegBackendTest(unittest.TestCase):
    def test_segment_prompts_each_class_once_and_maps_ids(self):
        proc = MagicMock()
        proc.set_image.return_value = {}
        outputs = {
            'liver': {'masks_logits': torch.ones(1, 1, 2, 3), 'scores': torch.tensor([0.8])},
            'grasper': {'masks_logits': torch.zeros(0, 1, 2, 3), 'scores': torch.zeros(0)},
        }
        proc.set_text_prompt.side_effect = lambda state, prompt: outputs[prompt]
        with patch('sam3.model.sam3_image_processor.Sam3Processor', return_value=proc):
            seg = Sam31TextSegBackend('unused', 'cpu', prompts={2: 'liver', 22: 'grasper'},
                                      model=MagicMock())
        labels = seg.segment(np.zeros((2, 3, 3), np.uint8))
        self.assertEqual(labels.shape, (2, 3))
        self.assertTrue((labels == 2).all())
        self.assertEqual([c.kwargs['prompt'] for c in proc.set_text_prompt.call_args_list],
                         ['liver', 'grasper'])
        proc.set_image.assert_called_once()


class FactoryDispatchTest(unittest.TestCase):
    def test_default_surgnet_without_weights_is_none(self):
        self.assertIsNone(factory.create_auto_segmenter(OmegaConf.create({}), 'cpu'))

    def test_unknown_backend_raises(self):
        with self.assertRaisesRegex(ValueError, 'Unknown autoseg_backend'):
            factory.create_auto_segmenter(OmegaConf.create({}), 'cpu', 'nope')

    MODELS = {'surgical_sam': {'label': 'Surgical-SAM 3.1', 'weights': 'surg.pt'},
              'vish_sam31': {'label': 'SAM 3.1 vish v2', 'weights': 'vish.pt',
                             'prompts': {22: 'grasper'}, 'threshold': 0.7}}

    def test_options_list_surgnet_then_sam31_models_in_order(self):
        cfg = OmegaConf.create({'autoseg_sam31_models': self.MODELS})
        self.assertEqual(factory.autoseg_options(cfg),
                         [('surgnet', 'SurgNetXL'), ('surgical_sam', 'Surgical-SAM 3.1'),
                          ('vish_sam31', 'SAM 3.1 vish v2')])

    def test_each_model_uses_its_own_checkpoint_with_shared_settings(self):
        cfg = OmegaConf.create({'autoseg_sam31_models': self.MODELS, 'num_objects': 30,
                                'autoseg_sam31_prompts': {2: 'liver'},
                                'autoseg_sam31_fallback': [], 'autoseg_sam31_threshold': 0.3})
        with patch('gui.backends.sam31_text_seg.Sam31TextSegBackend') as cls:
            seg = factory.create_auto_segmenter(cfg, 'cpu', 'surgical_sam')
        args, kwargs = cls.call_args
        self.assertEqual(args, ('surg.pt', 'cpu'))
        self.assertEqual(kwargs['prompts'], {2: 'liver'})
        self.assertEqual(kwargs['fallback_ids'], [])
        self.assertEqual(kwargs['threshold'], 0.3)
        self.assertEqual(seg.name, 'Surgical-SAM 3.1')

    def test_per_model_prompts_and_threshold_override_shared(self):
        cfg = OmegaConf.create({'autoseg_sam31_models': self.MODELS,
                                'autoseg_sam31_prompts': {2: 'liver'}})
        with patch('gui.backends.sam31_text_seg.Sam31TextSegBackend') as cls:
            factory.create_auto_segmenter(cfg, 'cpu', 'vish_sam31')
        self.assertEqual(cls.call_args.args[0], 'vish.pt')
        self.assertEqual(cls.call_args.kwargs['prompts'], {22: 'grasper'})
        self.assertEqual(cls.call_args.kwargs['threshold'], 0.7)

    def test_model_without_weights_is_none(self):
        cfg = OmegaConf.create({'autoseg_sam31_models': {'empty': {'label': 'x'}}})
        self.assertIsNone(factory.create_auto_segmenter(cfg, 'cpu', 'empty'))

    def test_prompt_ids_outside_palette_are_rejected(self):
        cfg = OmegaConf.create({'autoseg_sam31_models': self.MODELS, 'num_objects': 30,
                                'autoseg_sam31_prompts': {31: 'liver'}})
        with self.assertRaisesRegex(ValueError, 'outside 1..30'):
            factory.create_auto_segmenter(cfg, 'cpu', 'surgical_sam')


class ControllerAutosegSwitchTest(unittest.TestCase):
    def test_switch_drops_cached_model_and_next_load_uses_new_backend(self):
        from gui.main_controller import MainController
        ctrl = SimpleNamespace(autoseg_backend='surgnet', _auto_seg=object(), device='cpu',
                               gui=MagicMock())
        MainController.on_autoseg_backend_changed(ctrl, 'surgical_sam')
        self.assertEqual(ctrl.autoseg_backend, 'surgical_sam')
        self.assertIsNone(ctrl._auto_seg)
        cached = object()
        ctrl._auto_seg = cached
        MainController.on_autoseg_backend_changed(ctrl, 'surgical_sam')  # no-op
        self.assertIs(ctrl._auto_seg, cached)


if __name__ == '__main__':
    unittest.main()


class TextPromptFallbackTest(unittest.TestCase):
    def make_ctrl(self, backend='surgnet'):
        from gui.main_controller import MainController
        cfg = OmegaConf.create({'autoseg_sam31_models': {
            'surgical_sam': {'weights': 's.pt'}, 'vish_sam31': {'weights': 'v.pt'}}})
        ctrl = SimpleNamespace(cfg=cfg, device='cpu', gui=MagicMock(), autoseg_backend=backend,
                               _auto_seg=None, _text_seg=None, num_objects=30, curr_ti=0,
                               curr_object=22, curr_image_np=np.zeros((2, 3, 3), np.uint8),
                               curr_mask=np.array([[22, 22, 2], [0, 0, 2]], np.uint8),
                               _snapshot_mask=MagicMock(), save_current_mask=MagicMock(),
                               show_current_frame=MagicMock())
        for name in ('_load_auto_segmenter', '_text_segmenter', '_text_prompt_with_autoseg',
                     'on_autoseg_backend_changed'):
            setattr(ctrl, name, getattr(MainController, name).__get__(ctrl))
        return ctrl

    def test_surgnet_selected_loads_first_sam_model_without_changing_selection(self):
        ctrl = self.make_ctrl('surgnet')
        seg = MagicMock()
        seg.segment_prompt.return_value = np.array([[False, False, True], [False, True, False]])
        with patch('gui.main_controller.create_auto_segmenter', return_value=seg) as create:
            ctrl._text_prompt_with_autoseg('grasper')
            ctrl._text_prompt_with_autoseg('grasper')  # cached, not reloaded
        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.args[2], 'surgical_sam')
        self.assertEqual(ctrl.autoseg_backend, 'surgnet')
        self.assertIsNone(ctrl._auto_seg)
        # old object-22 pixels cleared, matched region painted (over class 2 too)
        np.testing.assert_array_equal(ctrl.curr_mask, [[0, 0, 22], [0, 22, 2]])
        self.assertEqual(tuple(ctrl.curr_prob.shape), (31, 2, 3))

    def test_selected_sam_model_is_reused_for_text(self):
        ctrl = self.make_ctrl('vish_sam31')
        seg = MagicMock()
        seg.segment_prompt.return_value = np.zeros((2, 3), bool)
        with patch('gui.main_controller.create_auto_segmenter', return_value=seg) as create:
            ctrl._text_prompt_with_autoseg('liver')
        self.assertEqual(create.call_args.args[2], 'vish_sam31')
        self.assertIs(ctrl._auto_seg, seg)
        ctrl.save_current_mask.assert_not_called()  # no match -> mask untouched

    def test_switching_to_the_text_model_key_reuses_it(self):
        ctrl = self.make_ctrl('surgnet')
        loaded = object()
        ctrl._text_seg = ('surgical_sam', loaded)
        ctrl.on_autoseg_backend_changed('surgical_sam')
        self.assertIs(ctrl._auto_seg, loaded)
        self.assertIsNone(ctrl._text_seg)
