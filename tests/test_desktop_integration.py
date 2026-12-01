"""Desktop mutation and lifecycle regressions, using lightweight model doubles."""
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from PIL import Image
from PySide6.QtWidgets import QApplication, QMessageBox

from gui.editing import protect_locked_pixels
from gui.history_logger import HistoryLogger
from gui.main_controller import MainController
from gui.numbered_overlay import number_layer, composite_numbers
from gui.resource_manager import ResourceManager, resolve_workspace
from gui.interactive_utils import index_numpy_to_one_hot_torch
from gui.cutie.utils.palette import NUM_OBJECTS


class PropagationDouble:
    supports_text_prompts = True

    def output_prob_to_mask(self, prob):
        return prob.argmax(0)

    def update_config(self, cfg):
        pass

    def add_text_prompt(self, **kwargs):
        return self.prediction


class DesktopIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name, hw, count in [('first', (48, 64), 3), ('second', (64, 80), 2)]:
            folder = self.root / name / 'images'
            folder.mkdir(parents=True)
            for ti in range(count):
                Image.fromarray(np.full((*hw, 3), ti * 10, np.uint8)).save(
                    folder / f'{ti:07d}.png')
        config_dir = str(Path(__file__).resolve().parents[1] / 'gui/cutie/config')
        with initialize_config_dir(version_base='1.3.2', config_dir=config_dir):
            self.cfg = compose(config_name='gui_config')
        with open_dict(self.cfg):
            self.cfg.workspace = str(self.root / 'first')
            self.cfg.workspace_root = str(self.root)
            self.cfg.images = self.cfg.video = None
            self.cfg.device = 'cpu'
            self.cfg.amp = False
            self.cfg.num_objects = NUM_OBJECTS
            self.cfg.use_gl_canvas = False
        self.factory = patch('gui.main_controller.create_backends',
                             side_effect=lambda *a, **kw: (PropagationDouble(), MagicMock()))
        self.factory_mock = self.factory.start()
        self.c = MainController(self.cfg)
        self.addCleanup(self.factory.stop)
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.cleanup_controller)
        self.set_mask()

    def cleanup_controller(self):
        self.c.close()
        self.c.gui._replacing = True
        self.c.gui.close()
        self.c.gui.deleteLater()
        self.app.processEvents()

    def set_mask(self):
        self.c.curr_mask.fill(0)
        self.c.curr_mask[4:12, 4:12] = 2
        self.c.curr_mask[20:30, 20:30] = 1
        self.c.curr_prob = index_numpy_to_one_hot_torch(self.c.curr_mask, NUM_OBJECTS + 1)
        self.c.locked_classes = {2}
        self.previous = self.c.curr_mask.copy()

    def assert_locked(self):
        np.testing.assert_array_equal(self.c.curr_mask == 2, self.previous == 2)

    def test_timeline_saves_departing_frame_and_propagation_advances(self):
        self.c.curr_frame_dirty = True
        saved = []
        with patch.object(self.c.res_man, 'save_mask',
                          side_effect=lambda ti, mask: saved.append((ti, mask.copy()))) as save:
            self.c.gui.tl_slider.setValue(1)
            self.assertEqual(save.call_args.args[0], 0)
            np.testing.assert_array_equal(saved[0][1], self.previous)
        self.c.propagating = True
        self.c.gui.tl_slider.setValue(2)
        self.assertEqual(self.c.curr_ti, 2)
        self.c.propagating = False

    def test_brush_and_erase_overlap_and_direct_locked_target(self):
        for erase in (False, True):
            with self.subTest(erase=erase):
                self.set_mask()
                self.c.curr_object = 1
                self.c.brush_size = 20
                self.c._brush_stamp(8, 8, erase)
                self.assert_locked()
        self.set_mask()
        self.c.curr_object = 2
        self.c._brush_stamp(40, 40)
        np.testing.assert_array_equal(self.c.curr_mask, self.previous)

    def test_click_prediction_and_polygon_preserve_locked_pixels(self):
        self.c.interacted_prob = torch.zeros_like(self.c.curr_prob)
        self.c.interacted_prob[2] = 1  # cannot grow the locked class
        self.c.update_interacted_mask()
        self.assert_locked()
        self.c.curr_object = 1
        self.c.in_polygon_mode = True
        self.c.polygon_points = [(1, 1), (40, 1), (40, 40), (1, 40)]
        self.c.click_fn('left', 1, 1)
        self.assert_locked()
        self.assertEqual(self.c.curr_mask[18, 18], 1)

    def test_locked_click_and_text_never_invoke_backend(self):
        self.c.curr_object = 2
        self.c.click_fn('left', 40, 40)
        self.c.click_ctrl.unanchor.reset_mock()
        with patch.object(self.c._propagation, 'add_text_prompt') as prompt:
            self.c.on_text_prompt('liver')
            prompt.assert_not_called()
        self.c.curr_object = 1
        self.c.click_fn('right', 6, 6)  # implicit negative click on locked object
        self.c.click_ctrl.unanchor.assert_not_called()

    def test_reset_import_auto_text_and_crf(self):
        maskfile = self.root / 'import.png'
        proposed = np.full_like(self.previous, 2)
        Image.fromarray(proposed).save(maskfile)
        self.c._auto_seg = MagicMock()
        self.c._auto_seg.segment.return_value = proposed
        prediction = index_numpy_to_one_hot_torch(proposed, NUM_OBJECTS + 1)
        self.c._propagation.prediction = prediction
        for route in ('reset', 'object', 'import', 'auto', 'text', 'crf', 'power'):
            with self.subTest(route=route):
                self.set_mask()
                self.c.curr_object = 1
                if route == 'reset': self.c.on_reset_mask()
                elif route == 'object': self.c.on_reset_object()
                elif route == 'import':
                    with patch.object(self.c.gui, 'open_file', return_value=str(maskfile)):
                        self.c.on_import_mask()
                elif route == 'auto': self.c.on_auto_segment()
                elif route == 'text': self.c.on_text_prompt('tissue')
                elif route == 'crf':
                    with patch('gui.main_controller._crf_available', return_value=True), \
                         patch('gui.main_controller._apply_crf', return_value=prediction.clone()):
                        self.c.on_apply_crf_current_frame()
                else:
                    self.c.curr_prob = prediction.clone()
                    self.c.on_global_power_changed(2)
                self.assert_locked()

    def test_undo_uses_target_frame_locks_and_polygon_point_first(self):
        self.c._snapshot_mask()
        self.c.on_reset_mask()
        self.c.on_undo()
        self.assert_locked()
        self.c.in_polygon_mode = True
        self.c.polygon_points = [(1, 1), (2, 2)]
        size = len(self.c._undo_stack)
        self.c.on_undo()
        self.assertEqual(self.c.polygon_points, [(1, 1)])
        self.assertEqual(len(self.c._undo_stack), size)
        self.c.in_polygon_mode = False
        self.c._undo_stack.clear()
        self.c._undo_stack.append((1, np.full_like(self.previous, 2), None))
        self.c.on_undo()
        self.assertEqual(self.c.curr_ti, 1)
        self.assertFalse(np.any(self.c.curr_mask == 2))

    def test_propagation_save_can_change_locked_class(self):
        self.c.propagating = True
        self.c.curr_mask.fill(2)
        self.c.save_current_mask()
        self.c.propagating = False
        self.assertTrue(np.all(self.c.res_man.get_mask(0) == 2))

    def test_bulk_clearing_and_locked_removal(self):
        for ti in range(3): self.c.res_man.save_mask(ti, self.previous)
        self.c.res_man.flush()
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
            self.c.on_clear_masks_to_end()
            for ti in range(3):
                mask = self.c.res_man.get_mask(ti)
                np.testing.assert_array_equal(mask == 2, self.previous == 2)
                self.assertFalse(np.any(mask == 1))
            self.c.curr_object = 2
            self.c.on_remove_object_all_frames()
            self.assertTrue(np.any(self.c.res_man.get_mask(2) == 2))

    def test_version_navigation_allowed_with_locks(self):
        self.c.res_man.save_mask(0, np.full_like(self.previous, 2))
        self.c.res_man.flush()
        self.c.res_man.snapshot_masks_named('test', copy_all=True)
        self.c.res_man.save_mask(0, np.zeros_like(self.previous))
        self.c.on_switch_to_slot('test')
        self.assertTrue(np.all(self.c.curr_mask == 2))

    def test_source_cancel_invalid_and_propagation_leave_session(self):
        manager, processor = self.c.res_man, self.c.processor
        with patch('gui.source_dialog.prompt_for_source', return_value=None):
            self.c.on_load_new_source()
        with patch.object(QMessageBox, 'warning'):
            self.assertFalse(self.c.switch_source({'images': str(self.root / 'missing')}))
        self.c.propagating = True
        self.assertFalse(self.c.switch_source({'images': str(self.root / 'second')}))
        self.c.propagating = False
        self.assertIs(self.c.res_man, manager)
        self.assertIs(self.c.processor, processor)

    def test_repeat_switch_pending_writes_reset_and_reopen(self):
        old = self.c.res_man
        self.c.curr_frame_dirty = True
        self.c._snapshot_mask()
        self.c.permanent_memory_frames.add(1)
        self.c.change_markers.add(2)
        self.c.global_power_weight = 1.5
        for backend in ('sam2', 'sam3', 'sam31', 'cutie', 'surgslot_sam3'):
            with open_dict(self.c.cfg): self.c.cfg.backend = backend
            self.assertTrue(self.c.switch_source({'images': str(self.root / 'second')}))
            self.assertEqual((self.c.h, self.c.w, self.c.T), (64, 80, 2))
            self.assertFalse(self.c.locked_classes)
            self.assertFalse(self.c._undo_stack)
            self.assertFalse(self.c.change_markers)
            self.assertFalse(self.c.permanent_memory_frames)
            self.assertEqual(self.c.global_power_weight, 1.5)
            self.assertTrue(all(not t.is_alive() for t in old.save_threads))
            self.assertTrue(all(not t.is_alive() for t in old._preload_threads))
            old = self.c.res_man
        self.assertTrue(self.c.switch_source({'images': str(self.root / 'first')}))
        np.testing.assert_array_equal(self.c.curr_mask, self.previous)
        self.assertEqual(self.factory_mock.call_args.kwargs['image_dir'],
                         str(self.root / 'first/images'))

    def test_backend_failure_reopens_previous_at_saved_frame(self):
        self.c.gui.tl_slider.setValue(1)
        old = self.c.res_man
        self.factory_mock.side_effect = [RuntimeError('backend failed'),
                                         (PropagationDouble(), MagicMock())]
        with patch.object(QMessageBox, 'warning') as warning:
            self.assertFalse(self.c.switch_source({'images': str(self.root / 'second')}))
        self.assertEqual(self.c.curr_ti, 1)
        self.assertEqual(self.c.h, 48)
        self.assertIn('Inference memory was reset', warning.call_args.args[2])
        self.assertTrue(all(not t.is_alive() for t in old.save_threads))

    def test_workspace_resolution_import_and_worker_close(self):
        with open_dict(self.cfg):
            self.cfg.workspace = None
            self.cfg.images = str(self.root / 'second')
        resolve_workspace(self.cfg)
        self.assertEqual(self.cfg.workspace, str(self.root / 'second'))
        folder = self.root / 'raw'
        folder.mkdir()
        (folder / 'directory').mkdir()
        (folder / 'bad.txt').write_text('not an image')
        Image.new('RGB', (24, 32)).save(folder / 'frame.jpeg')
        with open_dict(self.cfg):
            self.cfg.workspace = str(self.root / 'imported')
            self.cfg.images = str(folder)
            self.cfg.max_overall_size = -1
        manager = ResourceManager(self.cfg)
        manager.save_mask(0, np.ones((32, 24), np.uint8))
        manager.close()
        manager.close()
        self.assertEqual(manager.T, 1)
        self.assertTrue((self.root / 'imported/masks/frame.png').exists())
        self.assertTrue(all(not t.is_alive() for t in manager.save_threads))

    def test_history_append_and_failure_does_not_discard_edit(self):
        legacy = self.root / 'first/history.json'
        legacy.write_text('legacy content')
        self.c.history.log('one')
        HistoryLogger(str(self.root / 'first')).log('two')
        lines = [json.loads(line) for line in Path(self.c.history.path).read_text().splitlines()]
        self.assertEqual([line['event'] for line in lines][-2:], ['one', 'two'])
        self.assertEqual(legacy.read_text(), 'legacy content')
        self.c.history.path = str(self.root / 'missing/history.jsonl')
        with patch.object(self.c.gui, 'text') as text:
            self.c.on_reset_mask()
            self.assertTrue(any('History logging failed' in str(c) for c in text.call_args_list))
        self.assert_locked()

    def test_mixed_dimensions_rejected_before_releasing_source(self):
        Image.new('RGB', (32, 24)).save(self.root / 'second/images/0000001.png')
        old = self.c.res_man
        with patch.object(QMessageBox, 'warning'):
            self.assertFalse(self.c.switch_source({'images': str(self.root / 'second')}))
        self.assertIs(self.c.res_man, old)
        self.assertFalse(old._closed)

    def test_failed_write_prevents_source_release(self):
        old = self.c.res_man
        with patch.object(old, '_write_item', side_effect=OSError('disk full')):
            old.save_mask(0, self.previous)
            old.save_queue.join()
        with patch.object(QMessageBox, 'warning') as warning:
            self.assertFalse(self.c.switch_source({'images': str(self.root / 'second')}))
        self.assertIs(self.c.res_man, old)
        self.assertFalse(old._closed)
        self.assertIn('disk full', warning.call_args.args[2])
        # Retry the same frame after storage is restored.
        old.save_mask(0, self.previous)
        old.flush()

    def test_startup_status_and_shutdown_are_explicit(self):
        self.c.close()
        status = []
        self.c.__init__(self.cfg, status_callback=status.append)
        self.assertEqual(status[-1], None)
        self.assertIn('Loading segmentation backends...', status)
        manager = self.c.res_man
        self.c.close()
        self.c.close()
        self.assertTrue(all(not t.is_alive() for t in manager.save_threads))

    def test_lock_all_and_unlock_all(self):
        self.c.set_all_classes_locked(True)
        self.assertEqual(self.c.locked_classes, set(range(1, NUM_OBJECTS + 1)))
        self.c.set_all_classes_locked(False)
        self.assertFalse(self.c.locked_classes)


    def test_same_workspace_reopens_latest_pending_mask(self):
        self.c.curr_frame_dirty = True
        self.assertTrue(self.c.switch_source({'workspace': self.cfg.workspace}))
        np.testing.assert_array_equal(self.c.curr_mask, self.previous)

    def test_shutdown_saves_unfinished_brush_stroke(self):
        self.c._brush_begin(40, 35)
        expected = self.c.curr_mask.copy()
        self.c.close()
        with Image.open(self.root / 'first/masks/0000000.png') as mask:
            np.testing.assert_array_equal(np.array(mask), expected)

    def test_source_reset_cancels_queued_startup_action(self):
        self.c._startup_auto_pending = True
        self.c._single_shot(0, self.c._auto_start_forward_propagation)
        self.assertTrue(self.c.switch_source({'images': str(self.root / 'second')}))
        with patch.object(self.c, 'on_forward_propagation') as propagate:
            self.app.processEvents()
        propagate.assert_not_called()


    def test_timeline_finishes_brush_on_departing_frame(self):
        self.c._brush_begin(40, 35)
        expected = self.c.curr_mask.copy()
        self.c.gui.tl_slider.setValue(1)
        self.c.res_man.flush()
        self.assertEqual(self.c.curr_ti, 1)
        self.assertFalse(self.c._brush_drawing)
        with Image.open(self.root / 'first/masks/0000000.png') as mask:
            np.testing.assert_array_equal(np.array(mask), expected)



class NumberLayerTest(unittest.TestCase):
    def test_area_threshold_and_export_placement(self):
        mask = np.zeros((60, 90), np.uint8)
        mask[2:6, 2:6] = 1  # 16 pixels must be ignored
        self.assertFalse(number_layer(mask).any())
        mask[20:40, 20:50] = 30
        layer = number_layer(mask)
        image = np.full((*mask.shape, 3), 100, np.uint8)
        result = composite_numbers(image, mask)
        visible = layer[..., 3] > 0
        self.assertTrue(visible.any())
        np.testing.assert_array_equal(result[visible], layer[visible, :3])
        np.testing.assert_array_equal(result[~visible], image[~visible])


class BackendLifecycleTest(unittest.TestCase):
    def test_sam_closes_generator_and_frame_loader(self):
        from gui.backends.sam2_backend import Sam2PropagationBackend
        from gui.backends.sam3_backend import Sam3PropagationBackend
        from gui.backends.sam31_backend import Sam31PropagationBackend
        from gui.backends.virtual_frames import VirtualFrameProxy
        for kind in (Sam2PropagationBackend, Sam3PropagationBackend, Sam31PropagationBackend):
            with self.subTest(backend=kind.__name__):
                backend = kind.__new__(kind)
                generator, loader = MagicMock(), MagicMock()
                backend._propagation_gen = generator
                backend._state = {'images': VirtualFrameProxy(loader)}
                backend.close()
                backend.close()
                generator.close.assert_called_once()
                loader.close.assert_called_once()
                self.assertIsNone(backend._state)
