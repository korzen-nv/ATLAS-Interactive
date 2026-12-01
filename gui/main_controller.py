import os
from collections import deque
from contextlib import contextmanager
from os import path
import logging
from typing import Literal

import cv2
# fix conflicts between qt5 and cv2
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from scipy.ndimage import binary_dilation

import torch
try:
    from torch import mps
except:
    print('torch.MPS not available.')
from torch import autocast
from torchvision.transforms.functional import to_tensor
import numpy as np
from omegaconf import DictConfig, open_dict

from gui.backends.factory import autoseg_options, create_auto_segmenter, create_backends

from gui.interaction import *
from gui.interactive_utils import *
from gui.resource_manager import ResourceManager, resolve_workspace
from gui.history_logger import HistoryLogger
from gui.editing import manual_edit, protect_locked_pixels, propagation_session
from gui.new_tissue import NewTissueTrigger, merge_new_regions
from gui.gui import GUI
from gui.reader import PropagationPrefetcher, PropagationReader, get_data_loader
from gui.change_detector import detect_change_points
from gui.exporter import convert_frames_to_video, convert_mask_to_binary
from gui.global_memory import GlobalMemoryStore

from gui.cutie.utils.palette import custom_palette_np # added
from gui.crf_refine import apply_crf as _apply_crf, is_available as _crf_available
from gui.torch_rt import TorchRT

log = logging.getLogger()


class _PropagationWallProfiler:
    """Lightweight wall-clock profiler for the propagation loop."""

    def __init__(self, print_every: int = 50) -> None:
        self.enabled = False
        self.print_every = print_every
        self._accum: dict[str, float] = {}
        self._order: list[str] = []
        self._count = 0

    def add(self, label: str, seconds: float) -> None:
        if not self.enabled:
            return
        if label not in self._accum:
            self._accum[label] = 0.0
            self._order.append(label)
        self._accum[label] += seconds

    @contextmanager
    def section(self, label: str):
        if not self.enabled:
            yield
            return
        import time
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(label, time.perf_counter() - start)

    def finish_frame(self) -> None:
        if not self.enabled:
            return
        self._count += 1
        if self._count >= self.print_every:
            self._print()

    def flush(self) -> None:
        if not self.enabled or self._count == 0:
            return
        self._print()

    def _print(self) -> None:
        n = self._count
        print(f"\n=== Propagation wall profiler ({n} frames) ===")
        for name in self._order:
            total_s = self._accum.get(name, 0.0)
            print(f"  {name:<40s} {1000.0 * total_s / n:6.2f} ms/frame")
        print()
        self._accum.clear()
        self._order.clear()
        self._count = 0



class MainController():

    def __init__(self, cfg: DictConfig, status_callback=None, resource_manager=None,
                 start_frame=0) -> None:
        super().__init__()
        self.initialized = False
        self._closed = False
        self._session_token = object()
        self._manual_base = None
        self.locked_classes = set()
        self._status_callback = status_callback or (lambda message: None)
        self._status_callback('Preparing workspace...')
        resolve_workspace(cfg)

        # reading arguments
        self.cfg = cfg
        self.num_objects = cfg['num_objects']
        self.device = cfg['device']
        self.amp = cfg['amp']

        # main components
        self.res_man = resource_manager or ResourceManager(cfg)
        self.history = HistoryLogger(cfg['workspace'], self._history_error)
        if 'workspace_init_only' in cfg and cfg['workspace_init_only']:
            self.res_man.close()
            self._status_callback(None)
            return

        # persistent cross-video memory
        workspace_root = cfg.get('workspace_root', os.path.dirname(cfg['workspace']))
        global_mem_dir = cfg.get('global_memory_dir',
                                 os.path.join(workspace_root, 'global_memory'))
        self.global_memory = GlobalMemoryStore(global_mem_dir)

        # initializing the network(s) — after ResourceManager so image_dir is available
        self._status_callback('Loading segmentation backends...')
        self.initialize_networks()
        self.processor = self._propagation
        self.new_tissue_enabled: bool = bool(cfg.get('new_tissue_detect', False))
        self.new_tissue_mode: str = cfg.get('new_tissue_mode', 'review')
        if self.new_tissue_mode not in ('review', 'accept'):
            raise ValueError("new_tissue_mode must be 'review' or 'accept'")
        self.gui = GUI(self, self.cfg)
        display_skip = self.cfg.get('display_skip', None)
        if display_skip is not None:
            self.gui.display_skip_slider.setValue(int(display_skip))
        self.propagation_profiler = _PropagationWallProfiler()
        self.propagation_profiler.enabled = cfg.get('profile', False)
        self._propagation_preview_state = None
        self._propagation_preview_interval_s = max(
            0.05, float(cfg.get('propagation_preview_interval_s', 0.12)))
        self._startup_auto_pending = False
        self._startup_auto_scheduled = False

        # initialize control info
        self.length: int = self.res_man.length
        self.interaction: Interaction = None
        self.interaction_type: str = 'Click'
        self.curr_ti: int = min(start_frame, self.length - 1)
        self.curr_object: int = 1
        self.propagating: bool = False
        self._propagation_running = False
        self.propagate_direction: Literal['forward', 'backward', 'none'] = 'none'
        self.last_ex = self.last_ey = 0

        # current frame info
        self.curr_frame_dirty: bool = False
        self.curr_image_np: np.ndarray = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.curr_image_torch: torch.Tensor = None
        self.curr_mask: np.ndarray = np.zeros((self.h, self.w), dtype=np.uint8)
        self.curr_prob: torch.Tensor = torch.zeros((self.num_objects + 1, self.h, self.w),
                                                   dtype=torch.float).to(self.device)
        self.curr_prob[0] = 1

        # undo stack — stores (frame_idx, mask, prob) snapshots before each edit
        self._undo_stack: deque = deque(maxlen=20)

        # track which frames have been committed to permanent memory
        self.permanent_memory_frames: set[int] = set()

        # change point detection state
        self.change_markers: set[int] = set()
        self._detecting_changes: bool = False
        self._change_heatmaps: dict[int, np.ndarray] = {}
        self._show_change_heatmap: bool = False
        self._show_mask_diff: bool = False

        # uncertainty markers (computed during propagation)
        self.uncertainty_markers: set[int] = set()
        self._uncertainty_scores: dict[int, float] = {}

        # CRF post-processing
        self.crf_enabled = False

        # visualization info
        self.vis_mode: str = 'davis'
        self.vis_image: np.ndarray = None
        self.save_visualization_mode: str = 'None'
        self.save_soft_mask: bool = False
        self.fill_gaps: bool = False

        # mask slot tracking (None = primary "masks" dir)
        self._current_mask_slot = None
        self._previous_mask_slot = None

        # class power weights: index 0 = background (always 1.0), 1..N = per-class
        self.class_power_weights = torch.ones(self.num_objects + 1, dtype=torch.float)
        self.global_power_weight: float = 1.0
        self.class_power_mode: str = 'multiply'  # 'multiply' or 'exponent'

        self.interacted_prob: torch.Tensor = None
        self.overlay_layer: np.ndarray = None
        self.overlay_layer_torch: torch.Tensor = None

        # the object id used for popup/layer overlay
        self.vis_target_objects = list(range(1, self.num_objects + 1))

        self.load_current_image_mask()
        self.show_current_frame()

        # initialize stuff
        self.update_memory_gauges()
        self.update_gpu_gauges()
        if hasattr(self.processor, 'memory'):
            # CUTIE-specific memory tuning spinboxes
            self.gui.work_mem_min.setValue(self.processor.memory.min_mem_frames)
            self.gui.work_mem_max.setValue(self.processor.memory.max_mem_frames)
            self.gui.long_mem_max.setValue(self.processor.memory.max_long_tokens)
            self.gui.mem_every_box.setValue(self.processor.mem_every)

        # for exporting videos
        self.output_fps = cfg['output_fps']
        self.output_bitrate = cfg['output_bitrate']

        # set callbacks
        self.gui.on_mouse_motion_xy = self.on_mouse_motion_xy
        self.gui.click_fn = self.click_fn
        self.gui.on_mouse_release_fn = self.on_mouse_release

        # Variables for polygon drawing and hovering first point
        self.polygon_points = []
        self.hover_first_point = False
        self.hover_threshold = 8  # pixels
        self.in_polygon_mode = False

        # Brush/eraser mode state
        self.in_brush_mode = False
        self.brush_eraser = False
        self.brush_size = 10
        self._brush_drawing = False

        self.gui.show()
        self.gui.begin_gl_startup_check()
        if self.gui._gl_canvas_active:
            # The first frame may be queued before the QOpenGLWidget has a
            # valid context. Re-render once the event loop processes show/GL init.
            from PySide6.QtCore import QTimer
            self._single_shot(0, self.show_current_frame)
        self._refresh_global_memory_list()
        self._update_mask_slot_buttons()
        self.gui.text('Initialized.')
        self.history.log('source_opened', frame=self.curr_ti)
        self._status_callback(None)
        self.initialized = True

        # preload progress polling
        if self.res_man.preload and not self.res_man._preload_finished:
            from PySide6.QtCore import QTimer
            self._preload_timer = QTimer()
            self._preload_timer.setInterval(500)
            self._preload_timer.timeout.connect(self._on_preload_progress)
            self._preload_timer.start()
            self.gui.text('Preloading frames into memory...')

        # try to load the default overlay
        self._try_load_layer('./docs/uiuc.png')
        self.gui.set_object_color(self.curr_object)
        self.gui.highlight_selected_class(self.curr_object)
        self.update_config()
        self._maybe_schedule_startup_automation()

    def _single_shot(self, delay_ms, callback):
        from PySide6.QtCore import QTimer
        token = self._session_token
        QTimer.singleShot(delay_ms, lambda: callback() if
                          token is self._session_token and not self._closed else None)

    def _history_error(self, message):
        if hasattr(self, 'gui'):
            self.gui.text(message)

    def _enforce_manual_locks(self):
        base = self._manual_base
        if base is None or not self.locked_classes or base[0] != self.curr_ti:
            return
        corrected = protect_locked_pixels(base[1], self.curr_mask, self.locked_classes)
        changed = corrected != self.curr_mask
        self.curr_mask = corrected
        if changed.any() and self.curr_prob is not None:
            # Preserve soft probabilities elsewhere; protected pixels must agree
            # with the accepted hard mask before the next interaction/commit.
            where = torch.from_numpy(changed).to(self.device)
            accepted = index_numpy_to_one_hot_torch(corrected, self.num_objects + 1).to(self.device)
            self.curr_prob[:, where] = accepted[:, where]
        if self.interacted_prob is not None and changed.any():
            self.interacted_prob = self.curr_prob

    def set_class_locked(self, obj_id, locked):
        if self.propagating:
            return
        self.reset_this_interaction()
        self.polygon_points = []
        self._brush_end()
        if locked:
            self.locked_classes.add(obj_id)
        else:
            self.locked_classes.discard(obj_id)
        self.history.log('class_lock', object=obj_id, locked=locked)

    def set_all_classes_locked(self, locked):
        if self.propagating:
            return
        for checkbox in self.gui.class_lock_boxes:
            checkbox.setChecked(locked)

    def _release_session(self):
        self._startup_auto_pending = False
        for name in ('_preload_timer',):
            timer = getattr(self, name, None)
            if timer is not None:
                timer.stop()
        if hasattr(self, 'gui'):
            for name in ('timer', 'timer_x4', 'gpu_timer'):
                getattr(self.gui, name).stop()
        self.res_man.close()
        close_backend = getattr(getattr(self, '_propagation', None), 'close', None)
        if callable(close_backend):
            close_backend()
        for name in ('processor', '_propagation', 'click_ctrl', '_auto_seg', '_text_seg',
                     'torch_rt',
                     'interaction', 'interacted_prob', 'curr_prob', 'curr_image_torch'):
            setattr(self, name, None)
        if hasattr(self, '_undo_stack'):
            self._undo_stack.clear()
        self._propagation_preview_state = None
        import gc
        gc.collect()
        if self.device == 'cuda':
            torch.cuda.empty_cache()

    def close(self):
        if self._closed:
            return
        if getattr(self, '_propagation_running', False):
            self.propagating = False
            return False
        if getattr(self, 'propagating', False):
            self.propagating = False
        if getattr(self, '_brush_drawing', False):
            self._brush_end()
        if getattr(self, 'curr_frame_dirty', False):
            self.save_current_mask()
        try:
            self.res_man.flush()
        except OSError as error:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self.gui, 'Unable to save annotations', str(error))
            return False
        self._closed = True
        self.initialized = False
        self.history.log('source_closed', frame=getattr(self, 'curr_ti', 0))
        self._release_session()

    def on_load_new_source(self):
        if self.propagating or self._propagation_running:
            return
        from gui.source_dialog import prompt_for_source
        source = prompt_for_source()
        if source is not None:
            self.switch_source(source)

    def switch_source(self, source):
        """Validate first, then rebuild all source-specific state via the backend factory."""
        if self.propagating or self._propagation_running or not source:
            return False
        from copy import deepcopy
        from PySide6.QtWidgets import QMessageBox
        cfg = deepcopy(self.cfg)
        with open_dict(cfg):
            cfg['workspace'] = source.get('workspace')
            cfg['images'] = source.get('images')
            cfg['video'] = source.get('video')
            cfg['auto_propagate_forward'] = False
        candidate = None
        try:
            candidate = ResourceManager(cfg)
            # Validate every frame before releasing a working backend. Mixed
            # resolutions cannot share fixed-resolution runtime/GL state.
            for ti in range(len(candidate)):
                if candidate.get_image(ti).shape[:2] != (candidate.h, candidate.w):
                    raise ValueError('All frames in a source must have the same dimensions.')
        except Exception as error:
            if candidate is not None:
                candidate.close()
            QMessageBox.warning(self.gui, 'Unable to load source', str(error))
            return False

        old_cfg, old_frame, old_gui = deepcopy(self.cfg), self.curr_ti, self.gui
        with open_dict(old_cfg):
            old_cfg['auto_propagate_forward'] = False
        old_slot = self._current_mask_slot
        settings = self._session_settings()
        self._brush_end()
        if self.curr_frame_dirty:
            self.save_current_mask()
        try:
            self.res_man.flush()
        except OSError as error:
            candidate.close()
            QMessageBox.warning(self.gui, 'Unable to save annotations', str(error))
            return False
        # A candidate for the same workspace may have cached masks before the
        # current session's pending edits reached disk. Refresh after draining.
        candidate.wait_for_preload()
        with candidate.get_mask.lock:
            candidate.get_mask.cache.clear()
        self.history.log('source_switch', destination=cfg['workspace'], frame=old_frame)
        self._release_session()
        old_gui._replacing = True
        old_gui.hide()
        try:
            self.__init__(cfg, resource_manager=candidate)
        except Exception as error:
            candidate.close()
            # Drop any partially initialized model before reopening the source.
            self._release_session()
            failed_gui = getattr(self, 'gui', None)
            if failed_gui is not old_gui:
                failed_gui._replacing = True
                failed_gui.hide()
                failed_gui.deleteLater()
            self.__init__(old_cfg, start_frame=old_frame)
            if old_slot is not None:
                self.res_man.switch_mask_dir(old_slot)
                self._current_mask_slot = old_slot
                self.load_current_image_mask()
                self._update_mask_slot_buttons()
            self._restore_session_settings(settings)
            QMessageBox.warning(self.gui, 'Source switch failed',
                                f'{error}\nPrevious source reopened at frame {old_frame}. '
                                'Inference memory was reset.')
            old_gui.deleteLater()
            return False
        self._restore_session_settings(settings)
        old_gui.deleteLater()
        return True

    def _session_settings(self):
        return dict(vis_mode=self.vis_mode, save_visualization_mode=self.save_visualization_mode,
                    output_fps=self.output_fps, output_bitrate=self.output_bitrate,
                    display_skip=self.gui.display_skip_slider.value(),
                    global_power=self.global_power_weight,
                    class_weights=self.class_power_weights.clone(),
                    power_mode=self.class_power_mode,
                    fill_gaps=self.fill_gaps, crf_enabled=self.crf_enabled,
                    new_tissue=self.new_tissue_enabled, new_tissue_mode=self.new_tissue_mode,
                    save_soft_mask=self.save_soft_mask, brush_size=self.brush_size,
                    inject_every=self.gui.perm_inject_every.value(),
                    sensitivity=self.gui.change_sensitivity.value())

    def _restore_session_settings(self, settings):
        self.gui.display_skip_slider.setValue(settings['display_skip'])
        self.gui.perm_inject_every.setValue(settings['inject_every'])
        self.gui.change_sensitivity.setValue(settings['sensitivity'])
        self.brush_size = settings['brush_size']
        self.gui.combo.setCurrentText(settings['vis_mode'])
        self.save_visualization_mode = settings['save_visualization_mode']
        self.output_fps = settings['output_fps']
        self.output_bitrate = settings['output_bitrate']
        # Sliders are blocked so restoring preferences does not edit annotations.
        pairs = [(self.gui.global_power_slider, round(settings['global_power'] * 100))]
        pairs += [(slider, round(float(weight) * 100)) for slider, weight in
                  zip(self.gui._class_power_sliders, settings['class_weights'][1:])]
        for slider, value in pairs:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self.gui.global_power_label.setText(f"{settings['global_power']:.2f}")
        for label, weight in zip(self.gui._class_power_labels, settings['class_weights'][1:]):
            label.setText(f'{float(weight):.2f}')
        self.class_power_weights = settings['class_weights']
        self.global_power_weight = settings['global_power']
        self.class_power_mode = settings['power_mode']
        radio = (self.gui.power_mode_multiply if self.class_power_mode == 'multiply'
                 else self.gui.power_mode_exponent)
        radio.setChecked(True)
        self.gui.fill_gaps_checkbox.setChecked(settings['fill_gaps'])
        self.gui.new_tissue_checkbox.setChecked(settings['new_tissue'])
        self.gui.new_tissue_mode_combo.setCurrentIndex(
            self.gui.new_tissue_mode_combo.findData(settings['new_tissue_mode']))
        self.gui.crf_checkbox.setChecked(settings['crf_enabled'])
        self.gui.save_soft_mask_checkbox.setChecked(settings['save_soft_mask'])
        self.show_current_frame()

    def _maybe_schedule_startup_automation(self) -> None:
        if not self.cfg.get('auto_propagate_forward', False):
            return

        self._startup_auto_pending = True
        self._try_schedule_startup_automation()

    def _try_schedule_startup_automation(self) -> None:
        if not self._startup_auto_pending or self._startup_auto_scheduled:
            return
        if self.res_man.preload and not self.res_man._preload_finished:
            return

        from PySide6.QtCore import QTimer

        self._startup_auto_scheduled = True
        self._single_shot(750, self._auto_start_forward_propagation)

    def _auto_start_forward_propagation(self) -> None:
        if not self.initialized or self.propagating or not self._startup_auto_pending:
            return

        self._startup_auto_pending = False
        self.gui.text('Auto-starting forward propagation.')
        self.on_forward_propagation()

    def _on_preload_progress(self):
        progress = self.res_man.preload_progress()
        self.gui.progressbar.setValue(int(progress * 100))
        if self.res_man._preload_finished:
            self._preload_timer.stop()
            self.gui.progressbar.setValue(100)
            gb = self.res_man._estimate_cache_gb()
            self.gui.text(f'Preload complete: {self.res_man.length} frames cached ({gb:.1f} GB)')
            self._try_schedule_startup_automation()
            from PySide6.QtCore import QTimer
            self._single_shot(3000, lambda: self.gui.progressbar.setValue(0))

    def _upload_propagation_frame(self, frame_tensor: torch.Tensor) -> torch.Tensor:
        if frame_tensor.device.type == 'cuda':
            return frame_tensor

        if frame_tensor.ndim == 3 and frame_tensor.shape[0] == 3 and frame_tensor.dtype.is_floating_point:
            return frame_tensor.to(self.device, non_blocking=True)

        frame_tensor = frame_tensor.to(self.device, non_blocking=True)
        if frame_tensor.ndim == 3 and frame_tensor.shape[0] != 3:
            frame_tensor = frame_tensor.permute(2, 0, 1).contiguous()
        elif not frame_tensor.is_contiguous():
            frame_tensor = frame_tensor.contiguous()

        if frame_tensor.dtype == torch.uint8:
            frame_tensor = frame_tensor.to(dtype=torch.float32)
            frame_tensor.mul_(1.0 / 255.0)
        elif frame_tensor.dtype != torch.float32:
            frame_tensor = frame_tensor.to(dtype=torch.float32)
        return frame_tensor

    def _queue_propagation_preview(self,
                                   ti: int,
                                   image_np: np.ndarray,
                                   image_torch: torch.Tensor,
                                   prob: torch.Tensor,
                                   mask: np.ndarray) -> None:
        # Latest-only preview: keep only the newest propagated frame.
        self._propagation_preview_state = (ti, image_np, image_torch, prob, mask)

    def _flush_propagation_preview(self) -> bool:
        if self._propagation_preview_state is None:
            return False

        ti, image_np, image_torch, prob, mask = self._propagation_preview_state
        self.curr_ti = ti
        self.curr_image_np = image_np
        self.curr_image_torch = image_torch
        self.curr_prob = prob
        self.curr_mask = mask
        self.gui.update_slider(self.curr_ti)
        if self.curr_image_torch is not None and self.curr_prob is not None:
            self.show_current_frame(fast=True)
        else:
            self.show_current_frame(fast=False)
        self._propagation_preview_state = None
        return True

    def initialize_networks(self) -> None:
        # TorchRT: compiled resize ops for fixed resolution pairs (720 / 1080)
        internal_sizes = {720, 1080}
        mis = self.cfg.get('max_internal_size', 0)
        if mis > 0:
            internal_sizes.add(mis)
        self.torch_rt = TorchRT(
            canvas_hw=(self.res_man.h, self.res_man.w),
            internal_sizes=sorted(internal_sizes),
            device=self.device,
        )
        log.info("TorchRT: %s", self.torch_rt)

        self._propagation, self.click_ctrl = create_backends(
            self.cfg, self.device, image_dir=self.res_man.image_dir,
            torch_rt=self.torch_rt,
        )
        self._auto_seg = None  # lazy-loaded on first use
        self._text_seg = None  # (key, model) SAM 3.1 text model when surgnet is selected
        self.autoseg_backend = (getattr(self, 'autoseg_backend', None)
                                or self.cfg.get('autoseg_backend') or 'surgnet')

    def hit_number_key(self, number: int):
        if number == self.curr_object:
            return
        self.curr_object = number
        self.gui.object_dial.setValue(number)
        if self.click_ctrl is not None:
            self.click_ctrl.unanchor()
        self.gui.text(f'Current object changed to {number}.')
        self.gui.set_object_color(number)
        self.gui.set_current_object_id(number)
        self.gui.highlight_selected_class(number)
        self.show_current_frame()
    
    def on_mouse_motion_xy(self, x: int, y: int):
        # Brush mode: drag painting or hover cursor
        if self.in_brush_mode:
            from PySide6.QtCore import Qt
            buttons = self.gui._mouse_buttons
            lmb = buttons is not None and buttons & Qt.MouseButton.LeftButton
            rmb = buttons is not None and buttons & Qt.MouseButton.RightButton
            if self._brush_drawing and (lmb or rmb):
                self._brush_continue(x, y)
            elif lmb and not self._brush_drawing:
                self._brush_begin(x, y, erase=False)
            elif rmb and not self._brush_drawing:
                self._brush_begin(x, y, erase=True)
            else:
                if self._brush_drawing:
                    self._brush_end()
                self.compose_current_im()
                self._compose_brush_cursor(x, y)
                self.update_canvas()
            self.last_ex, self.last_ey = x, y
            return

        # Check if polygon is being drawn and at least one point exists
        if self.polygon_points:
            # Check distance to first point
            first_pt = self.polygon_points[0]
            dist = ((x - first_pt[0])**2 + (y - first_pt[1])**2)**0.5
            was_hovering = self.hover_first_point
            self.hover_first_point = dist <= self.hover_threshold

            # If hover state changed, redraw polygon overlay to update color
            if self.hover_first_point != was_hovering:
                self.compose_polygon_overlay()
                self.update_canvas()
        self.last_ex, self.last_ey = x, y

    def compose_polygon_overlay(self):
        # Reset to base visualization image
        self.compose_current_im()

        # Draw polygon points and lines
        pts = [(int(px), int(py)) for (px, py) in self.polygon_points]

        # Get color for the current object
        r, g, b = custom_palette_np[self.curr_object] 
        r, g, b = int(r), int(g), int(b)

        # Draw lines between points
        if len(pts) > 1:
            for i in range(len(pts) - 1):
                cv2.line(self.vis_image, pts[i], pts[i + 1], color=(r,g,b), thickness=1)

        # Draw points with hover effect on first point
        for i, pt in enumerate(pts):
            if i == 0 and self.hover_first_point:
                # Hover color: white
                color = (255, 255, 255)
                radius = 6
            else:
                # Normal color: yellow
                color = (r,g,b)
                radius = 4
            cv2.circle(self.vis_image, pt, radius=radius, color=color, thickness=-1)

    # ── Brush / Eraser mode ──────────────────────────────────────────────

    def on_toggle_brush_mode(self):
        self.in_brush_mode = not self.in_brush_mode
        if self.in_brush_mode:
            self.in_polygon_mode = False
            self.polygon_points = []
            self.hover_first_point = False
            self.gui.text(f'Brush mode ON  (size {self.brush_size})  LMB=paint  RMB=erase')
        else:
            self._brush_drawing = False
            self.gui.text('Click mode ON')
        self.show_current_frame()

    def on_brush_size_change(self, delta: int):
        self.brush_size = max(1, min(100, self.brush_size + delta))
        self.gui.text(f'Brush size: {self.brush_size}')
        if self.in_brush_mode and not self._brush_drawing:
            self.compose_current_im()
            self._compose_brush_cursor(self.last_ex, self.last_ey)
            self.update_canvas()

    @manual_edit(targeted=True)
    def _brush_stamp(self, x: int, y: int, erase: bool = False):
        stamp = np.zeros((self.h, self.w), dtype=np.uint8)
        cv2.circle(stamp, (int(x), int(y)), self.brush_size, 1, -1)
        if erase:
            self.curr_mask[stamp > 0] = 0
        else:
            self.curr_mask[stamp > 0] = self.curr_object
        self.curr_frame_dirty = True

    def _brush_begin(self, x: int, y: int, erase: bool = False):
        self._snapshot_mask()
        self._brush_drawing = True
        self.brush_eraser = erase
        self._brush_stamp(x, y, erase=erase)
        self.compose_current_im()
        self._compose_brush_cursor(x, y)
        self.update_canvas()

    def _brush_continue(self, x: int, y: int):
        self._brush_stamp(x, y, erase=self.brush_eraser)
        self.compose_current_im()
        self._compose_brush_cursor(x, y)
        self.update_canvas()

    def _brush_end(self):
        if not self._brush_drawing:
            return
        self._brush_drawing = False
        self.curr_frame_dirty = False
        self.curr_prob = index_numpy_to_one_hot_torch(
            self.curr_mask, self.num_objects + 1
        ).to(self.device)
        self.save_current_mask()
        self.show_current_frame()

    def on_mouse_release(self):
        if self.in_brush_mode and self._brush_drawing:
            self._brush_end()

    def _compose_brush_cursor(self, x: int, y: int):
        if self.brush_eraser:
            color = (255, 255, 255)
        else:
            r, g, b = custom_palette_np[self.curr_object]
            color = (int(r), int(g), int(b))
        cv2.circle(self.vis_image, (int(x), int(y)), self.brush_size,
                   color, thickness=1, lineType=cv2.LINE_AA)

    @manual_edit()
    def click_fn(self, action: Literal['left', 'right', 'middle', 'pick'], x: int, y: int):
        if self.propagating:
            return

        if action == 'pick':
            obj_id = int(self.curr_mask[int(y), int(x)])
            if obj_id > 0 and obj_id != self.curr_object:
                self.hit_number_key(obj_id)
            elif obj_id == 0:
                self.gui.text('No object at this position.')
            return

        target = self.curr_object
        if action == 'right' and not self.in_brush_mode and not self.in_polygon_mode:
            target = int(self.curr_mask[int(y), int(x)]) or target
        if action != 'middle' and target in self.locked_classes:
            self.gui.text(f'Class {target} is locked for manual editing.')
            return

        if not hasattr(self, 'in_polygon_mode'):
            self.in_polygon_mode = False  # new flag to track current mode

        # Brush mode dispatch: LMB = paint, RMB = erase
        if self.in_brush_mode:
            if action == 'left':
                self._brush_begin(x, y, erase=False)
            elif action == 'right':
                self._brush_begin(x, y, erase=True)
            elif action == 'middle':
                self.in_brush_mode = False
                self._brush_drawing = False
                self.gui.text('Click mode ON')
                self.show_current_frame()
            return

        if action == 'middle':
            # Toggle polygon mode
            self.in_polygon_mode = not self.in_polygon_mode
            self.polygon_points = []
            self.hover_first_point = False
            mode_text = 'Polygon mode ON' if self.in_polygon_mode else 'Click mode ON'
            self.gui.text(mode_text)
            self.compose_current_im()
            self.update_canvas()
            return

        if self.in_polygon_mode:
            # In polygon drawing mode
            if action == 'left':
                if self.polygon_points:
                    first_pt = self.polygon_points[0]
                    dist = ((x - first_pt[0])**2 + (y - first_pt[1])**2)**0.5
                    if dist <= self.hover_threshold:
                        # Finalize polygon
                        self.gui.text('Finalizing polygon.')

                        # Close polygon loop
                        if self.polygon_points[-1] != first_pt:
                            self.polygon_points.append(first_pt)

                        # Create binary mask
                        mask = np.zeros((self.h, self.w), dtype=np.uint8)
                        pts_np = np.array([[(int(px), int(py)) for px, py in self.polygon_points]], dtype=np.int32)
                        cv2.fillPoly(mask, pts_np, color=1)
                        self._snapshot_mask()
                        self.curr_mask[mask > 0] = self.curr_object
                        self.save_current_mask()

                        # ✅ Update probability map so it's used for propagation
                        self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(self.device)

                        self.polygon_points = []
                        self.hover_first_point = False
                        self.show_current_frame()
                        self.gui.text('Polygon finalized and added to segmentation.')
                        return
                # Add new point
                self.polygon_points.append((x, y))
                self.gui.text(f'Polygon point added: ({x}, {y})')
                self.compose_polygon_overlay()
                self.update_canvas()
                return

            elif action == 'right':
                # Remove last point
                if self.polygon_points:
                    removed = self.polygon_points.pop()
                    self.gui.text(f'Removed polygon point: {removed}')
                    self.compose_polygon_overlay()
                    self.update_canvas()
                else:
                    self.gui.text('No points to remove.')
                return

            else:
                # Do nothing in polygon mode for other actions
                return

        # Not in polygon mode: do normal click interaction
        last_interaction = self.interaction
        new_interaction = None

        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            if action in ['left', 'right']:
                # RMB on a different class's mask: temporarily switch to that class
                # so the negative point removes its mask, then switch back
                original_object = None
                if action == 'right':
                    obj_at_click = int(self.curr_mask[int(y), int(x)])
                    if obj_at_click > 0 and obj_at_click != self.curr_object:
                        original_object = self.curr_object
                        self.curr_object = obj_at_click

                self.convert_current_image_mask_torch()
                image = self.curr_image_torch
                if (last_interaction is None or last_interaction.tar_obj != self.curr_object):
                    self.complete_interaction()
                    self.click_ctrl.unanchor()
                    new_interaction = ClickInteraction(image, self.curr_prob, (self.h, self.w),
                                                    self.click_ctrl, self.curr_object)
                    if new_interaction is not None:
                        self.interaction = new_interaction

                self.interaction.push_point(x, y, is_neg=(action == 'right'))
                self.interacted_prob = self.interaction.predict().to(self.device, non_blocking=True)
                self.update_interacted_mask()
                self.update_gpu_gauges()

                # Restore original class after removing a different class's mask
                if original_object is not None:
                    self.curr_object = original_object
                    self.complete_interaction()
                    self.click_ctrl.unanchor()

    def load_current_image_mask(self, no_mask: bool = False):
        self.curr_image_np = self.res_man.get_image(self.curr_ti)
        self.curr_image_torch = None

        if not no_mask:
            loaded_mask = self.res_man.get_mask(self.curr_ti)
            if loaded_mask is None:
                self.curr_mask.fill(0)
            else:
                self.curr_mask = loaded_mask.copy().copy()
            # try to load saved soft probabilities; fall back to None (→ one-hot later)
            soft = self.res_man.load_soft_mask(self.curr_ti, self.num_objects)
            if soft is not None:
                self.curr_prob = torch.from_numpy(soft).to(self.device)
            else:
                self.curr_prob = None

    def convert_current_image_mask_torch(self, no_mask: bool = False):
        if self.curr_image_torch is None:
            self.curr_image_torch = to_tensor(self.curr_image_np).to(self.device, non_blocking=True)

        if self.curr_prob is None and not no_mask:
            self.curr_prob = index_numpy_to_one_hot_torch(self.curr_mask, self.num_objects + 1).to(
                self.device, non_blocking=True)

    def compose_current_im(self):
        self._enforce_manual_locks()
        # Only materialize full probabilities on CPU for soft-mask visualization.
        prob_np = None
        if self.vis_mode == 'soft' and self.curr_prob is not None:
            prob_np = self.curr_prob.cpu().numpy()
        self.vis_image = get_visualization(self.vis_mode, self.curr_image_np, self.curr_mask,
                                           self.overlay_layer, self.vis_target_objects,
                                           prob_np=prob_np,
                                           selected_obj=self.curr_object)
        if self._show_change_heatmap and self.curr_ti in self._change_heatmaps:
            self.vis_image = self._apply_change_heatmap(self.vis_image)
        if self._show_mask_diff:
            self.vis_image = self._apply_mask_diff(self.vis_image)

    def _apply_change_heatmap(self, image: np.ndarray) -> np.ndarray:
        dist_map = self._change_heatmaps[self.curr_ti]  # (16, 16) float
        h, w = image.shape[:2]
        upsampled = cv2.resize(dist_map, (w, h), interpolation=cv2.INTER_LINEAR)
        # normalize to [0, 1]
        mn, mx = upsampled.min(), upsampled.max()
        if mx - mn > 1e-8:
            upsampled = (upsampled - mn) / (mx - mn)
        else:
            upsampled = np.zeros_like(upsampled)
        # smooth for nicer visualization
        ksize = max(h, w) // 30
        ksize = ksize + 1 if ksize % 2 == 0 else ksize
        upsampled = cv2.GaussianBlur(upsampled, (ksize, ksize), 0)
        return overlay_change_heatmap(image, upsampled)

    def update_canvas(self):
        self.gui.set_canvas(self.vis_image)

    def _vis_alpha(self) -> float:
        """Return the blend alpha for the current visualization mode."""
        if self.vis_mode == 'light':
            return 0.9
        return 0.5

    def update_current_image_fast(self, invalid_soft_mask: bool = False):
        # fast path, uses gpu.
        # do_no_save_soft_mask is an override to solve #41
        # Apply class power weights to visualization so the preview matches the saved mask.
        vis_prob = self.curr_prob
        if self._has_non_default_class_power() and vis_prob is not None:
            w = self._effective_weights().to(vis_prob.device).view(-1, 1, 1)
            if self.class_power_mode == 'exponent':
                vis_prob = vis_prob.clamp(min=1e-7) ** w
            else:
                vis_prob = vis_prob * w

        # GPU-direct display path (no CPU roundtrip).
        if self.gui._gl_canvas_active:
            self.gui.set_canvas_gpu(
                self.curr_image_torch, vis_prob,
                self.vis_mode, self.vis_target_objects,
                alpha=self._vis_alpha(),
                overlay_tensor=self.overlay_layer_torch)
            # GL path does NOT mutate curr_image_torch — keep it valid

            # Save visualization to disk if requested (requires CPU materialization)
            save_visualization = self.save_visualization_mode in [
                'Propagation only (higher quality)', 'Always'
            ]
            if save_visualization and not invalid_soft_mask:
                self.vis_image = get_visualization_torch(
                    self.vis_mode, self.curr_image_torch.clone(),
                    vis_prob, self.overlay_layer_torch,
                    self.vis_target_objects,
                    selected_obj=self.curr_object)
                self.vis_image = np.ascontiguousarray(self.vis_image)
                self.res_man.save_visualization(self.curr_ti, self.vis_mode, self.vis_image)
            if self.save_soft_mask and not invalid_soft_mask:
                self.res_man.save_soft_mask(self.curr_ti, self.curr_prob.cpu().numpy())
            return

        # Non-GL fallback: stay on the CPU image+mask path to avoid copying the
        # full composited frame back from CUDA on every preview update.
        self.compose_current_im()
        self.vis_image = np.ascontiguousarray(self.vis_image)
        save_visualization = self.save_visualization_mode in [
            'Propagation only (higher quality)', 'Always'
        ]
        if save_visualization and not invalid_soft_mask:
            self.res_man.save_visualization(self.curr_ti, self.vis_mode, self.vis_image)
        if self.save_soft_mask and not invalid_soft_mask:
            self.res_man.save_soft_mask(self.curr_ti, self.curr_prob.cpu().numpy())
        self.gui.set_canvas(self.vis_image)

    def _has_cpu_overlays(self) -> bool:
        """True if any CPU-side overlays are active (heatmap, brush cursor)."""
        if self._show_change_heatmap and self.curr_ti in self._change_heatmaps:
            return True
        return False

    def show_current_frame(self, fast: bool = False, invalid_soft_mask: bool = False):
        self._enforce_manual_locks()
        # Re-compute overlay and show the image
        if fast:
            self.update_current_image_fast(invalid_soft_mask)
        elif self.gui._gl_canvas_active and not self._has_cpu_overlays():
            # GL numpy path: upload image + mask as textures, shader composites
            self.gui.set_canvas_numpy_gpu(
                self.curr_image_np, self.curr_mask,
                self.vis_mode, self.vis_target_objects,
                alpha=self._vis_alpha(),
                overlay_np=self.overlay_layer)
            if self.save_visualization_mode == 'Always':
                # Materialize for disk save
                self.compose_current_im()
                self.res_man.save_visualization(self.curr_ti, self.vis_mode, self.vis_image)
        else:
            # Legacy CPU path (brush cursor, heatmap, or no GL)
            self.compose_current_im()
            if self.save_visualization_mode == 'Always':
                self.res_man.save_visualization(self.curr_ti, self.vis_mode, self.vis_image)
            self.update_canvas()

        if self.gui._gl_canvas_active:
            from gui.numbered_overlay import number_layer
            layer = number_layer(self.curr_mask) if self.vis_mode == 'overlay+numbers' else None
            self.gui.main_canvas.set_number_layer(layer)
        self.gui.update_slider(self.curr_ti)
        self.gui.frame_name.setText(self.res_man.names[self.curr_ti] + '.jpg')
        if not self.propagating:
            has_soft = self.res_man.load_soft_mask(self.curr_ti, self.num_objects) is not None
            if has_soft:
                self.gui.soft_mask_indicator.setText('soft')
                self.gui.soft_mask_indicator.setStyleSheet(
                    'color: #00cc66; font-size: 10px; font-weight: bold;')
            else:
                self.gui.soft_mask_indicator.setText('')

    def set_vis_mode(self):
        self.vis_mode = self.gui.combo.currentText()
        self.show_current_frame()

    def set_vis_mode_direct(self, mode: str):
        self.vis_mode = mode
        self.gui.combo.setCurrentText(mode)
        self.show_current_frame()

    def _snapshot_mask(self):
        """Push the current mask state onto the undo stack (before mutation)."""
        prob = self.curr_prob.cpu().clone() if self.curr_prob is not None else None
        self._undo_stack.append((self.curr_ti, self.curr_mask.copy(), prob))

    def on_undo(self):
        if self.propagating or self._propagation_running:
            return
        if self.in_polygon_mode and self.polygon_points:
            self.polygon_points.pop()
            self.compose_polygon_overlay()
            self.update_canvas()
            self.history.log('polygon_undo', frame=self.curr_ti)
            return
        if not self._undo_stack:
            return
        ti, mask, prob = self._undo_stack.pop()
        if ti != self.curr_ti:
            if self.curr_frame_dirty:
                self.save_current_mask()
            self.curr_ti = ti
            self.load_current_image_mask()
        previous = self.curr_mask.copy()
        self.curr_mask = protect_locked_pixels(previous, mask, self.locked_classes)
        if np.array_equal(self.curr_mask, mask):
            self.curr_prob = prob.to(self.device) if prob is not None else None
        else:
            self.curr_prob = index_numpy_to_one_hot_torch(
                self.curr_mask, self.num_objects + 1).to(self.device)
        self.save_current_mask()
        self.reset_this_interaction()
        self.show_current_frame()
        self.gui.update_slider(self.curr_ti)
        self.history.log('undo', frame=ti)
        self.gui.text('Undo.')

    def save_current_mask(self):
        self._enforce_manual_locks()
        # save mask to hard disk
        self.res_man.save_mask(self.curr_ti, self.curr_mask)

    def on_slider_update(self):
        if self.propagating:
            self.curr_ti = self.gui.tl_slider.value()
            return
        requested_ti = self.gui.tl_slider.value()
        if self._brush_drawing:
            self._brush_end()
        if self.curr_frame_dirty:
            self.save_current_mask()
        self.curr_frame_dirty = False
        self.reset_this_interaction()
        self.curr_ti = requested_ti
        self.load_current_image_mask()
        self.show_current_frame()

    def on_forward_propagation(self):
        if self.propagating:
            # acts as a pause button
            self.propagating = False
            self.propagate_direction = 'none'
        else:
            self.propagate_fn = self.on_next_frame
            self.gui.forward_propagation_start()
            self.propagate_direction = 'forward'
            self.on_propagate()

    def on_backward_propagation(self):
        if self.propagating:
            # acts as a pause button
            self.propagating = False
            self.propagate_direction = 'none'
        else:
            self.propagate_fn = self.on_prev_frame
            self.gui.backward_propagation_start()
            self.propagate_direction = 'backward'
            self.on_propagate()

    def on_pause(self):
        self.propagating = False
        self.gui.text(f'Propagation stopped at t={self.curr_ti}.')
        self.gui.pause_propagation()

    @propagation_session
    def on_propagate(self):
        self._propagation_running = True
        self.history.log('on_propagate', frame=self.curr_ti)
        # start to propagate
        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            prop_prof = self.propagation_profiler
            self.convert_current_image_mask_torch()

            self.gui.text(f'Propagation started at t={self.curr_ti}.')
            if getattr(self, '_new_tissue_review_ti', None) == self.curr_ti:
                # Resuming from a reviewed new-tissue frame: drop working memory that
                # holds the new tissue as unlabelled (see the auto-accept path below).
                self.processor.clear_non_permanent_memory()
            self._new_tissue_review_ti = None
            self.processor.clear_sensory_memory()
            if hasattr(self.processor, 'set_propagation_direction'):
                self.processor.set_propagation_direction(
                    self.propagate_direction == 'backward')
            self.curr_prob = self.processor.step(self.curr_image_torch,
                                                 self.curr_prob[1:],
                                                 idx_mask=False,
                                                 frame_idx=self.curr_ti)
            self.curr_mask = self._prob_to_mask(self.curr_prob)
            if self.fill_gaps:
                self.curr_mask = self.fill_mask_gaps(self.curr_mask)
            # clear
            self.interacted_prob = None
            self.reset_this_interaction()
            # override this for #41
            self.show_current_frame(fast=True, invalid_soft_mask=True)

            # newly exposed tissue -> auto-label it (see gui/new_tissue.py)
            _nt = _nt_seg = None
            _nt_review = None   # (ti, merged mask) awaiting user review
            _nt_event = None    # (ti, merged mask) found in the frame just processed
            _nt_filled = []     # frames auto-accepted during this run
            if self.new_tissue_enabled:
                _nt_seg = self._new_tissue_model()
                if _nt_seg is not None:
                    _nt = NewTissueTrigger(
                        growth=float(self.cfg.get('new_tissue_growth', 0.03)),
                        persist=int(self.cfg.get('new_tissue_persist', 3)),
                        cooldown=int(self.cfg.get('new_tissue_cooldown', 15)))
                    _nt.reset(self.curr_mask)
                    _nt_min_px = max(1, int(float(self.cfg.get('new_tissue_min_area', 0.002))
                                            * self.curr_mask.size))

            self.propagating = True
            self.gui.clear_all_mem_button.setEnabled(False)
            self.gui.clear_non_perm_mem_button.setEnabled(False)
            self.gui.tl_slider.setEnabled(False)

            dataset = PropagationReader(self.res_man, self.curr_ti, self.propagate_direction)
            use_direct_prefetch = self.res_man.preload and self.res_man._preload_finished
            if use_direct_prefetch:
                loader_iter = iter(PropagationPrefetcher(dataset, self.device))
            else:
                loader = get_data_loader(dataset, self.cfg.num_read_workers)
                loader_iter = iter(loader)

            # uncertainty: batched after propagation
            _prop_tis = []

            # Double-buffered propagation: process frame N-1 results while
            # GPU runs inference on frame N, maximizing GPU utilization.
            import time
            _THROTTLE_N = max(1, self.gui.display_skip_slider.value())
            _prop_t0 = time.perf_counter()
            _last_ui_pump = _prop_t0
            _auto_pause_after = self.cfg.get('auto_pause_after', None)
            _auto_paused = False
            _prop_frames = 0

            # Pending results from previous iteration (to process while GPU is busy)
            _pending_prob = None
            _pending_ti = None
            _pending_image_np = None
            _pending_image_torch = None

            def _process_pending(force_preview: bool = False):
                """Process the previous frame's results (runs while GPU computes next frame)."""
                nonlocal _prop_frames, _last_ui_pump, _nt_event
                with prop_prof.section('pending_total'):
                    self.curr_ti = _pending_ti
                    self.curr_image_np = _pending_image_np
                    self.curr_image_torch = _pending_image_torch
                    self.curr_prob = _pending_prob

                    with prop_prof.section('pending_mask_to_numpy'):
                        self.curr_mask = self._prob_to_mask(self.curr_prob)
                    if self.fill_gaps:
                        with prop_prof.section('pending_fill_gaps'):
                            self.curr_mask = self.fill_mask_gaps(self.curr_mask)

                    if _nt is not None and _nt.update(self.curr_mask):
                        with prop_prof.section('pending_new_tissue'):
                            proposal = np.asarray(_nt_seg.segment(self.curr_image_np))
                            proposal = np.where(proposal <= self.num_objects, proposal, 0)
                            merged, added = merge_new_regions(self.curr_mask, proposal,
                                                              _nt_min_px)
                        if added:
                            _nt_event = (self.curr_ti, merged)
                            if self.new_tissue_mode == 'accept':
                                self.curr_mask = merged
                                self.curr_prob = index_numpy_to_one_hot_torch(
                                    merged, self.num_objects + 1).to(self.curr_prob.device,
                                                                      self.curr_prob.dtype)
                        _nt.rebase(self.curr_mask)

                    with prop_prof.section('pending_save_mask'):
                        self.save_current_mask()
                    _prop_tis.append(self.curr_ti)
                    _prop_frames += 1

                    if force_preview or (_prop_frames % _THROTTLE_N == 0):
                        self._queue_propagation_preview(self.curr_ti,
                                                        self.curr_image_np,
                                                        self.curr_image_torch,
                                                        self.curr_prob,
                                                        self.curr_mask)

                    now = time.perf_counter()
                    if (now - _last_ui_pump) >= self._propagation_preview_interval_s:
                        with prop_prof.section('pending_display_frame'):
                            displayed = self._flush_propagation_preview()
                        if displayed:
                            with prop_prof.section('pending_update_memory_gauges'):
                                self.update_memory_gauges()
                        with prop_prof.section('pending_process_events'):
                            self.gui.process_events()
                        _last_ui_pump = now

                prop_prof.finish_frame()

            while True:
                if not self.propagating:
                    break
                if _auto_pause_after is not None and _auto_pause_after > 0:
                    if (time.perf_counter() - _prop_t0) >= _auto_pause_after:
                        _auto_paused = True
                        self.propagating = False
                        break

                _loader_t0 = time.perf_counter()
                try:
                    if use_direct_prefetch:
                        curr_image_np, curr_image_torch, ready_event = next(loader_iter)
                    else:
                        curr_image_np, curr_image_torch = next(loader_iter)
                        ready_event = None
                except StopIteration:
                    break
                prop_prof.add('loader_wait', time.perf_counter() - _loader_t0)
                with prop_prof.section('frame_upload'):
                    if ready_event is not None:
                        torch.cuda.current_stream().wait_event(ready_event)
                    curr_image_torch = self._upload_propagation_frame(curr_image_torch)
                with prop_prof.section('advance_frame'):
                    self.propagate_fn()
                curr_ti = self.curr_ti

                # Launch inference (GPU works asynchronously)
                self.curr_image_torch = curr_image_torch
                with prop_prof.section('step_dispatch'):
                    curr_prob = self.processor.step(curr_image_torch,
                                                    frame_idx=curr_ti)
                if self.crf_enabled and _crf_available():
                    with prop_prof.section('crf'):
                        curr_prob = _apply_crf(curr_image_np, curr_prob)

                # While GPU may still be finishing, process PREVIOUS frame's results
                if _pending_prob is not None:
                    _saved_ti = self.curr_ti
                    _process_pending()
                    self.curr_ti = _saved_ti  # restore so propagate_fn advances correctly

                    if _nt_event is not None:
                        _nt_ti, _nt_mask = _nt_event
                        _nt_event = None
                        if self.new_tissue_mode == 'accept':
                            # Re-anchor on the filled frame, then redo the frame that was
                            # already dispatched so it sees the new regions in memory.
                            # Working memory is cleared first: the lead-up frames (and the
                            # dispatched frame) hold the new tissue as unlabelled and
                            # otherwise outvote the single anchor (measured on CUTIE: 20% of
                            # a fill survived the next frame without clearing, 75% with).
                            with prop_prof.section('new_tissue_reanchor'):
                                self.processor.clear_non_permanent_memory()
                                self.processor.step(_pending_image_torch,
                                                    self.curr_prob[1:],
                                                    idx_mask=False,
                                                    frame_idx=_nt_ti)
                                curr_prob = self.processor.step(curr_image_torch,
                                                                frame_idx=curr_ti)
                                if self.crf_enabled and _crf_available():
                                    curr_prob = _apply_crf(curr_image_np, curr_prob)
                            _nt_filled.append(_nt_ti)
                        else:
                            # Pause for review; the dispatched frame is discarded.
                            _nt_review = (_nt_ti, _nt_mask)
                            _pending_prob = None
                            self.propagating = False
                            break

                # Stash current frame's results for next iteration
                _pending_prob = curr_prob
                _pending_ti = curr_ti
                _pending_image_np = curr_image_np
                _pending_image_torch = curr_image_torch

                if curr_ti == 0 or curr_ti == self.T - 1:
                    break

            # Process the last pending frame
            if _pending_prob is not None:
                _process_pending(force_preview=True)
                if _nt_event is not None:  # fired on the final frame: nothing left to redo
                    if self.new_tissue_mode == 'accept':
                        _nt_filled.append(_nt_event[0])
                    else:
                        _nt_review = _nt_event
                    _nt_event = None

            if self._propagation_preview_state is not None:
                with prop_prof.section('pending_display_frame'):
                    displayed = self._flush_propagation_preview()
                if displayed:
                    with prop_prof.section('pending_update_memory_gauges'):
                        self.update_memory_gauges()
            with prop_prof.section('pending_process_events'):
                self.gui.process_events()

            prop_prof.flush()

            _total = time.perf_counter() - _prop_t0
            _avg_fps = _prop_frames / _total if _total > 0 else 0
            _avg_ms = 1000 * _total / _prop_frames if _prop_frames > 0 else 0
            self.gui.text(
                f'Propagated {_prop_frames} frames in {_total:.1f}s '
                f'({_avg_fps:.1f} fps, {_avg_ms:.1f} ms/frame)')

            # Batch uncertainty computation from cached masks
            unc_scores: dict[int, float] = {}
            if len(_prop_tis) >= 2:
                prev_mask = self.res_man.get_mask(_prop_tis[0])
                if prev_mask is None:
                    prev_mask = np.zeros((self.h, self.w), dtype=np.uint8)
                for ti in _prop_tis[1:]:
                    curr = self.res_man.get_mask(ti)
                    if curr is None:
                        curr = np.zeros((self.h, self.w), dtype=np.uint8)
                    iou = self._compute_mask_iou(prev_mask, curr)
                    unc_scores[ti] = 1.0 - iou
                    prev_mask = curr
            self._uncertainty_scores = unc_scores
            self._update_uncertainty_markers()

            self.propagating = False
            self.curr_frame_dirty = False
            self.on_pause()
            self.on_slider_update()
            self.gui.process_events()
            if _nt_filled:
                self.history.log('new_tissue_accepted', frames=_nt_filled)
                self.gui.text(f'Labelled newly exposed tissue on frames {_nt_filled}.')
            if _nt_review is not None:
                self._show_new_tissue_suggestion(*_nt_review)
            if _auto_paused:
                from PySide6.QtWidgets import QApplication
                self.gui.text('Auto-paused propagation.')
                QApplication.beep()

        self._propagation_running = False

    def on_propagate_forward_one(self, steps=1):
        if self.propagating or self.curr_ti >= self.T - 1:
            return
        self._propagate_n_frames('forward', steps)

    def on_propagate_backward_one(self, steps=1):
        if self.propagating or self.curr_ti <= 0:
            return
        self._propagate_n_frames('backward', steps)

    @propagation_session
    def _propagate_n_frames(self, direction, n=1):
        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.convert_current_image_mask_torch()
            self.processor.clear_sensory_memory()
            if hasattr(self.processor, 'set_propagation_direction'):
                self.processor.set_propagation_direction(direction == 'backward')
            self.processor.step(self.curr_image_torch,
                                self.curr_prob[1:],
                                idx_mask=False,
                                frame_idx=self.curr_ti)

            prev_mask_unc = self.curr_mask.copy()
            unc_scores: dict[int, float] = {}

            for _ in range(n):
                at_boundary = (direction == 'forward' and self.curr_ti >= self.T - 1) or \
                              (direction == 'backward' and self.curr_ti <= 0)
                if at_boundary:
                    break

                if direction == 'forward':
                    self.on_next_frame()
                else:
                    self.on_prev_frame()

                self.curr_image_np = self.res_man.get_image(self.curr_ti)
                self.curr_image_torch = to_tensor(self.curr_image_np).to(self.device)

                self.curr_prob = self.processor.step(self.curr_image_torch,
                                                      frame_idx=self.curr_ti)
                if self.crf_enabled and _crf_available():
                    self.curr_prob = _apply_crf(self.curr_image_np, self.curr_prob)
                self.curr_mask = self._prob_to_mask(self.curr_prob)
                if self.fill_gaps:
                    self.curr_mask = self.fill_mask_gaps(self.curr_mask)

                iou = self._compute_mask_iou(prev_mask_unc, self.curr_mask)
                unc_scores[self.curr_ti] = 1.0 - iou
                prev_mask_unc = self.curr_mask.copy()

                self.save_current_mask()
                self.show_current_frame(fast=True)
                self.gui.process_events()

            self._uncertainty_scores.update(unc_scores)
            self._update_uncertainty_markers()

            self.curr_frame_dirty = False
            self.show_current_frame()
            self.update_memory_gauges()
            self.update_gpu_gauges()

    def pause_propagation(self):
        self.propagating = False

    def on_commit(self):
        self.history.log('on_commit', frame=self.curr_ti)
        if self.interacted_prob is None:
            # get mask from disk
            self.load_current_image_mask()
        else:
            # get mask from interaction
            self.complete_interaction()
            self.update_interacted_mask()

        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.convert_current_image_mask_torch()
            self.gui.text(f'Permanent memory saved at {self.curr_ti}.')
            self.curr_prob = self.processor.step(self.curr_image_torch,
                                                 self.curr_prob[1:],
                                                 idx_mask=False,
                                                 frame_idx=self.curr_ti,
                                                 force_permanent=True)
            self.permanent_memory_frames.add(self.curr_ti)
            self.gui.tl_slider.set_markers(self.permanent_memory_frames)
            self.update_memory_gauges()
            self.update_gpu_gauges()

    def on_batch_inject_permanent_memory(self):
        every_n = self.gui.perm_inject_every.value()
        frame_indices = list(range(0, self.T, every_n))
        if not frame_indices:
            self.gui.text('No frames to inject.')
            return

        self.gui.text(f'Injecting {len(frame_indices)} frames to permanent memory (every {every_n})...')
        self.gui.perm_inject_button.setEnabled(False)
        self.gui.process_events()

        injected = 0
        for ti in frame_indices:
            mask_np = self.res_man.get_mask(ti)
            if mask_np is None or mask_np.max() == 0:
                continue

            image_np = self.res_man.get_image(ti)
            image_torch = to_tensor(image_np).to(self.device)
            mask_torch = torch.from_numpy(mask_np.astype(np.int64)).to(self.device)
            objects = sorted(set(int(v) for v in np.unique(mask_np)) - {0})

            with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
                self.processor.inject_permanent_memory(image_torch, mask_torch, objects)

            self.permanent_memory_frames.add(ti)
            injected += 1

            if injected % 5 == 0:
                self.gui.text(f'  Injected {injected}/{len(frame_indices)} frames...')
                self.gui.process_events()

        self.gui.tl_slider.set_markers(self.permanent_memory_frames)
        self.update_memory_gauges()
        self.update_gpu_gauges()
        self.gui.perm_inject_button.setEnabled(True)
        self.gui.text(f'Done — injected {injected} frames to permanent memory.')

    def on_play_video_timer(self):
        self._advance_playback(1)

    def on_play_video_timer_x4(self):
        self._advance_playback(10)

    def _advance_playback(self, step: int):
        # Don't touch curr_ti here: on_slider_update saves the current (possibly dirty)
        # mask under curr_ti before switching, so it must still point at the old frame.
        next_ti = self.curr_ti + step
        if next_ti > self.T - 1:
            next_ti = 0
        self.gui.tl_slider.setValue(next_ti)

    def on_export_visualization(self):
        # NOTE: Save visualization at the end of propagation
        image_folder = path.join(self.cfg['workspace'], 'visualization', self.vis_mode)
        save_folder = self.cfg['workspace']
        if path.exists(image_folder):
            # Sorted so frames will be in order
            output_path = path.join(save_folder, f'visualization_{self.vis_mode}.mp4')
            self.gui.text(f'Exporting visualization -- please wait')
            self.gui.process_events()
            convert_frames_to_video(image_folder,
                                    output_path,
                                    fps=self.output_fps,
                                    bitrate=self.output_bitrate,
                                    progress_callback=self.gui.progressbar_update)
            self.gui.text(f'Visualization exported to {output_path}')
            self.gui.progressbar_update(0)
        else:
            self.gui.text(f'No visualization images found in {image_folder}')

    def on_export_binary(self):
        # export masks in binary format for other applications, e.g., ProPainter
        mask_folder = path.join(self.cfg['workspace'], 'masks')
        save_folder = path.join(self.cfg['workspace'], 'binary_masks')
        if path.exists(mask_folder):
            os.makedirs(save_folder, exist_ok=True)
            self.gui.text(f'Exporting binary masks -- please wait')
            self.gui.process_events()
            convert_mask_to_binary(mask_folder,
                                   save_folder,
                                   self.vis_target_objects,
                                   progress_callback=self.gui.progressbar_update)
            self.gui.text(f'Binary masks exported to {save_folder}')
            self.gui.progressbar_update(0)
        else:
            self.gui.text(f'No masks found in {mask_folder}')

    def on_object_dial_change(self):
        object_id = self.gui.object_dial.value()
        self.hit_number_key(object_id)

    def on_fps_dial_change(self):
        self.output_fps = self.gui.fps_dial.value()

    def on_bitrate_dial_change(self):
        self.output_bitrate = self.gui.bitrate_dial.value()

    @manual_edit()
    def update_interacted_mask(self):
        self._snapshot_mask()
        self.curr_prob = self.interacted_prob
        self.curr_mask = self._prob_to_mask(self.interacted_prob)
        self.save_current_mask()
        self.show_current_frame()
        self.curr_frame_dirty = False

    def reset_this_interaction(self):
        self.complete_interaction()
        self.interacted_prob = None
        if self.click_ctrl is not None:
            self.click_ctrl.unanchor()

    @manual_edit()
    def on_reset_mask(self):
        self._snapshot_mask()
        self.curr_mask.fill(0)
        if self.curr_prob is not None:
            self.curr_prob.fill_(0)
        self.curr_prob = index_numpy_to_one_hot_torch(
            self.curr_mask, self.num_objects + 1).to(self.device)
        self.curr_frame_dirty = True
        self.save_current_mask()
        self.reset_this_interaction()
        self.show_current_frame()

    @manual_edit(targeted=True)
    def on_reset_object(self):
        self._snapshot_mask()
        self.curr_mask[self.curr_mask == self.curr_object] = 0
        if self.curr_prob is not None:
            self.curr_prob[self.curr_object] = 0
        self.curr_prob = index_numpy_to_one_hot_torch(
            self.curr_mask, self.num_objects + 1).to(self.device)
        self.curr_frame_dirty = True
        self.save_current_mask()
        self.reset_this_interaction()
        self.show_current_frame()

    @manual_edit(targeted=True)
    def on_remove_object_all_frames(self):
        """Remove the current object's segmentation from current frame to end of video."""
        if self.propagating:
            return

        from PySide6.QtWidgets import QMessageBox
        remaining = self.T - self.curr_ti
        reply = QMessageBox.question(
            self.gui, 'Remove object from here to end',
            f'Remove object {self.curr_object} from frame {self.curr_ti} to end ({remaining} frames)?\n'
            'This cannot be undone.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.res_man.flush()
        obj_id = self.curr_object
        self.gui.text(f'Removing object {obj_id} from frame {self.curr_ti} to end...')
        self.gui.process_events()

        modified = 0
        for ti in range(self.curr_ti, self.T):
            mask = self.res_man.get_mask(ti)
            if mask is None:
                continue
            if not np.any(mask == obj_id):
                continue
            mask = mask.copy()
            mask[mask == obj_id] = 0
            self.res_man.save_mask(ti, mask)
            modified += 1

            if modified % 50 == 0:
                self.gui.progressbar_update((ti - self.curr_ti) / remaining)
                self.gui.process_events()

        self.gui.progressbar_update(0)

        # Reload current frame to reflect changes
        self.load_current_image_mask()
        self.curr_prob = None
        self.reset_this_interaction()
        self.show_current_frame()

        self.gui.text(f'Object {obj_id} removed from {modified} frame(s) (frame {self.curr_ti} to end).')

    def complete_interaction(self):
        if self.interaction is not None:
            self.interaction = None

    def on_prev_frame(self, step=1):
        new_ti = max(0, self.curr_ti - step)
        self.gui.tl_slider.setValue(new_ti)

    def on_next_frame(self, step=1):
        new_ti = min(self.curr_ti + step, self.length - 1)
        self.gui.tl_slider.setValue(new_ti)

    def on_next_marker(self):
        after = sorted(i for i in self.permanent_memory_frames if i > self.curr_ti)
        if after:
            self.gui.tl_slider.setValue(after[0])

    def on_prev_marker(self):
        before = sorted((i for i in self.permanent_memory_frames if i < self.curr_ti), reverse=True)
        if before:
            self.gui.tl_slider.setValue(before[0])

    # ── change point detection ──────────────────────────────────────────────

    def on_detect_changes(self):
        if self.propagating:
            return
        # toggle: if already detecting, cancel
        if self._detecting_changes:
            self._detecting_changes = False
            return

        subsample = self.cfg.get('change_detect_subsample', 1)
        sigma = self.cfg.get('change_detect_sigma', 2.0)
        input_size = self.cfg.get('change_detect_input_size', 256)
        sensitivity = self.gui.change_sensitivity.value()
        # log-scale: 0→1.0, 50→0.1, 100→0.01, 150→0.001, 200→0.0001
        prominence = 10.0 ** (-sensitivity / 50.0)
        distance = max(1, 10 // subsample)

        self._detecting_changes = True
        self.gui.detect_changes_button.setText('Cancel (H)')
        self.gui.text('Running change detection...')

        try:
            change_frames, spatial_maps = detect_change_points(
                res_man=self.res_man,
                total_frames=self.T,
                device=self.device,
                subsample=subsample,
                input_size=input_size,
                sigma=sigma,
                prominence=prominence,
                distance=distance,
                progress_callback=self._change_detect_progress,
                cancel_check=lambda: not self._detecting_changes,
            )
            self.change_markers = set(change_frames)
            self._change_heatmaps = spatial_maps
            self.gui.tl_slider.set_change_markers(self.change_markers)
            self.gui.text(f'Found {len(change_frames)} change points.')
        except Exception as e:
            self.gui.text(f'Change detection failed: {e}')
            log.exception("Change detection failed")
        finally:
            self._detecting_changes = False
            self.gui.detect_changes_button.setText('Detect Changes (H)')
            self.gui.progressbar_update(0)
            self.update_gpu_gauges()

    def _change_detect_progress(self, progress: float):
        self.gui.progressbar_update(progress)
        self.gui.process_events()

    def on_next_change_marker(self):
        after = sorted(i for i in self.change_markers if i > self.curr_ti)
        if after:
            self.gui.tl_slider.setValue(after[0])

    def on_prev_change_marker(self):
        before = sorted((i for i in self.change_markers if i < self.curr_ti), reverse=True)
        if before:
            self.gui.tl_slider.setValue(before[0])

    def on_clear_change_markers(self):
        self.change_markers.clear()
        self._change_heatmaps.clear()
        self._show_change_heatmap = False
        self.gui.tl_slider.set_change_markers(self.change_markers)
        self.show_current_frame()
        self.gui.text('Change markers cleared.')

    # ── Uncertainty markers ─────────────────────────────────────────────

    def _compute_mask_iou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        fg_a = mask_a > 0
        fg_b = mask_b > 0
        intersection = np.logical_and(fg_a, fg_b).sum()
        union = np.logical_or(fg_a, fg_b).sum()
        if union == 0:
            return 1.0
        return float(intersection / union)

    def _update_uncertainty_markers(self):
        if not self._uncertainty_scores:
            return
        scores = np.array(list(self._uncertainty_scores.values()))
        threshold = scores.mean() + 2 * scores.std()
        self.uncertainty_markers = {
            ti for ti, s in self._uncertainty_scores.items() if s > threshold
        }
        self.gui.tl_slider.set_uncertainty_markers(self.uncertainty_markers)
        n = len(self.uncertainty_markers)
        self.gui.text(f'{n} uncertain frame{"s" if n != 1 else ""} detected. Press N to navigate.')

    def on_next_uncertainty_marker(self):
        after = sorted(i for i in self.uncertainty_markers if i > self.curr_ti)
        if after:
            self.gui.tl_slider.setValue(after[0])

    def on_prev_uncertainty_marker(self):
        before = sorted((i for i in self.uncertainty_markers if i < self.curr_ti), reverse=True)
        if before:
            self.gui.tl_slider.setValue(before[0])

    def on_clear_uncertainty_markers(self):
        self.uncertainty_markers.clear()
        self._uncertainty_scores.clear()
        self.gui.tl_slider.clear_uncertainty_markers()
        self.gui.text('Uncertainty markers cleared.')

    def on_toggle_change_heatmap(self):
        self._show_change_heatmap = not self._show_change_heatmap
        self.show_current_frame()
        state = 'ON' if self._show_change_heatmap else 'OFF'
        self.gui.text(f'Change heatmap {state}')

    def on_toggle_mask_diff(self):
        self._show_mask_diff = not self._show_mask_diff
        self.show_current_frame()
        state = 'ON' if self._show_mask_diff else 'OFF'
        self.gui.text(f'Mask diff overlay {state} (green=added, red=removed, yellow=class changed)')

    def _apply_mask_diff(self, image: np.ndarray) -> np.ndarray:
        """Overlay mask diff between current frame and its neighbor."""
        # determine neighbor: previous frame for forward context, next for backward
        neighbor_ti = self.curr_ti - 1
        if neighbor_ti < 0:
            neighbor_ti = self.curr_ti + 1
        if neighbor_ti < 0 or neighbor_ti >= self.T:
            return image
        neighbor_mask = self.res_man.get_mask(neighbor_ti)
        if neighbor_mask is None:
            return image
        return overlay_mask_diff(image, neighbor_mask, self.curr_mask)

    def on_change_sensitivity_update(self):
        if not hasattr(self, 'initialized') or not self.initialized:
            return
        self.gui.text(f'Change sensitivity set to {self.gui.change_sensitivity.value()}%')

    def update_gpu_gauges(self):
        if 'cuda' in self.device:
            try:
                info = torch.cuda.mem_get_info()
                global_free, global_total = info
                global_free /= (2**30)
                global_total /= (2**30)
                global_used = global_total - global_free

                self.gui.gpu_mem_gauge.setFormat(f'{global_used:.1f} GB / {global_total:.1f} GB')
                self.gui.gpu_mem_gauge.setValue(round(global_used / global_total * 100))

                used_by_torch = torch.cuda.max_memory_allocated() / (2**30)
                self.gui.torch_mem_gauge.setFormat(f'{used_by_torch:.1f} GB / {global_total:.1f} GB')
                self.gui.torch_mem_gauge.setValue(round(used_by_torch / global_total * 100))
            except torch.cuda.CudaError:
                self.gui.gpu_mem_gauge.setFormat('OOM')
                self.gui.gpu_mem_gauge.setValue(100)
                self.gui.torch_mem_gauge.setFormat('OOM')
                self.gui.torch_mem_gauge.setValue(100)
        elif 'mps' in self.device:
            mem_used = mps.current_allocated_memory() / (2**30)
            self.gui.gpu_mem_gauge.setFormat(f'{mem_used:.1f} GB')
            self.gui.gpu_mem_gauge.setValue(0)
            self.gui.torch_mem_gauge.setFormat('N/A')
            self.gui.torch_mem_gauge.setValue(0)
        else:
            self.gui.gpu_mem_gauge.setFormat('N/A')
            self.gui.gpu_mem_gauge.setValue(0)
            self.gui.torch_mem_gauge.setFormat('N/A')
            self.gui.torch_mem_gauge.setValue(0)

    def on_gpu_timer(self):
        self.update_gpu_gauges()

    def update_memory_gauges(self):
        try:
            status = self.processor.get_memory_status()

            self.gui.perm_mem_gauge.setFormat(f'{status.perm_tokens} / {status.perm_tokens}')
            self.gui.perm_mem_gauge.setValue(100 if status.perm_tokens else 0)

            self.gui.work_mem_gauge.setFormat(f'{status.work_tokens} / {status.max_work_tokens}')
            self.gui.work_mem_gauge.setValue(
                round(status.work_tokens / max(status.max_work_tokens, 1) * 100))

            self.gui.long_mem_gauge.setFormat(f'{status.long_tokens} / {status.max_long_tokens}')
            self.gui.long_mem_gauge.setValue(
                round(status.long_tokens / max(status.max_long_tokens, 1) * 100))

        except AttributeError:
            self.gui.work_mem_gauge.setFormat('Unknown')
            self.gui.long_mem_gauge.setFormat('Unknown')
            self.gui.work_mem_gauge.setValue(0)
            self.gui.long_mem_gauge.setValue(0)

    def on_work_min_change(self):
        if self.initialized:
            self.gui.work_mem_min.setValue(
                min(self.gui.work_mem_min.value(),
                    self.gui.work_mem_max.value() - 1))
            self.update_config()

    def on_work_max_change(self):
        if self.initialized:
            self.gui.work_mem_max.setValue(
                max(self.gui.work_mem_max.value(),
                    self.gui.work_mem_min.value() + 1))
            self.update_config()

    def update_config(self):
        if self.initialized:
            with open_dict(self.cfg):
                self.cfg.long_term['min_mem_frames'] = self.gui.work_mem_min.value()
                self.cfg.long_term['max_mem_frames'] = self.gui.work_mem_max.value()
                self.cfg.long_term['max_num_tokens'] = self.gui.long_mem_max.value()
                self.cfg['mem_every'] = self.gui.mem_every_box.value()

            self.processor.update_config(self.cfg)

    def on_clear_memory(self):
        self.processor.clear_memory()
        self.permanent_memory_frames.clear()
        self.gui.tl_slider.set_markers(self.permanent_memory_frames)
        self.change_markers.clear()
        self._change_heatmaps.clear()
        self._show_change_heatmap = False
        self.gui.tl_slider.set_change_markers(self.change_markers)
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.processor.update_config(self.cfg)
        self.update_gpu_gauges()
        self.update_memory_gauges()

    def on_clear_non_permanent_memory(self):
        self.processor.clear_non_permanent_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.processor.update_config(self.cfg)
        self.update_gpu_gauges()
        self.update_memory_gauges()

    def on_clear_permanent_memory(self):
        if not hasattr(self.processor, 'clear_permanent_memory'):
            self.gui.text('Not supported by this backend.')
            return
        self.processor.clear_permanent_memory()
        self.permanent_memory_frames.clear()
        self.gui.tl_slider.set_markers(self.permanent_memory_frames)
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.update_gpu_gauges()
        self.update_memory_gauges()
        self.gui.text('Permanent memory cleared.')

    def on_clear_working_memory(self):
        if not hasattr(self.processor, 'clear_working_memory'):
            self.gui.text('Not supported by this backend.')
            return
        self.processor.clear_working_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.update_gpu_gauges()
        self.update_memory_gauges()
        self.gui.text('Working memory cleared.')

    def on_clear_long_term_memory(self):
        if not hasattr(self.processor, 'clear_long_term_memory'):
            self.gui.text('Not supported by this backend.')
            return
        self.processor.clear_long_term_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.update_gpu_gauges()
        self.update_memory_gauges()
        self.gui.text('Long-term memory cleared.')

    @manual_edit()
    def on_import_mask(self):
        file_name = self.gui.open_file('Mask')
        if len(file_name) == 0:
            return

        mask = self.res_man.import_mask(file_name, size=(self.h, self.w))

        shape_condition = ((len(mask.shape) == 2) and (mask.shape[-1] == self.w)
                           and (mask.shape[-2] == self.h))

        object_condition = (mask.max() <= self.num_objects)

        if not shape_condition:
            self.gui.text(f'Expected ({self.h}, {self.w}). Got {mask.shape} instead.')
        elif not object_condition:
            self.gui.text(f'Expected {self.num_objects} objects. Got {mask.max()} objects instead.')
        else:
            self.gui.text(f'Mask file {file_name} loaded.')
            self._snapshot_mask()
            self.curr_image_torch = self.curr_prob = None
            self.curr_mask = mask
            self.show_current_frame()
            self.save_current_mask()

    def on_import_layer(self):
        file_name = self.gui.open_file('Layer')
        if len(file_name) == 0:
            return

        self._try_load_layer(file_name)

    def _try_load_layer(self, file_name):
        try:
            layer = self.res_man.import_layer(file_name, size=(self.h, self.w))

            self.gui.text(f'Layer file {file_name} loaded.')
            self.overlay_layer = layer
            self.overlay_layer_torch = torch.from_numpy(layer).float().to(self.device) / 255
            self.show_current_frame()
        except FileNotFoundError:
            self.gui.text(f'{file_name} not found.')

    def on_autoseg_backend_changed(self, backend: str):
        """Switch the auto-label model; the old one is released, the new one lazy-loads."""
        if not backend or backend == self.autoseg_backend:
            return
        self.autoseg_backend = backend
        self._auto_seg = None
        # A text-prompt model already loaded for this key becomes the auto-label model.
        text_seg = getattr(self, '_text_seg', None)
        if text_seg is not None and text_seg[0] == backend:
            self._auto_seg = text_seg[1]
        self._text_seg = None
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        self.gui.text(f'Auto-label model: {backend} (loads on next Auto-segment).')

    def _new_tissue_model(self):
        """The selected auto-label model, loaded before propagation starts."""
        if self._auto_seg is None:
            self._auto_seg = self._load_auto_segmenter(self.autoseg_backend)
            if self._auto_seg is None:
                self.gui.text('New-tissue detection disabled for this run: '
                              'auto-label model unavailable.')
        return self._auto_seg

    def _show_new_tissue_suggestion(self, ti: int, merged: np.ndarray):
        """Stop at ``ti`` with the auto-labelled new tissue applied (undoable)."""
        if self.gui.tl_slider.value() != ti:
            self.gui.tl_slider.setValue(ti)  # loads frame ti
        self._snapshot_mask()
        self.curr_mask = merged
        self.curr_prob = index_numpy_to_one_hot_torch(merged, self.num_objects + 1).to(
            self.device)
        self.save_current_mask()
        self.show_current_frame()
        self.history.log('new_tissue_review', frame=ti)
        self._new_tissue_review_ti = ti
        self.gui.text(f'New tissue on frame {ti}: auto-labels added. Review/edit (Ctrl+Z to '
                      f'undo), then propagate again to continue from here.')
        from PySide6.QtWidgets import QApplication
        QApplication.beep()

    def on_new_tissue_toggle(self):
        self.new_tissue_enabled = self.gui.new_tissue_checkbox.isChecked()
        self.gui.new_tissue_mode_combo.setEnabled(self.new_tissue_enabled)
        self.gui.text(f'Detect new tissue: {"ON" if self.new_tissue_enabled else "OFF"} '
                      f'(auto-label model: {self.autoseg_backend})')

    def on_new_tissue_mode_changed(self, mode: str):
        self.new_tissue_mode = mode
        self.gui.text('New tissue: ' + ('auto-accept and keep propagating' if mode == 'accept'
                                        else 'pause for review'))

    def _load_auto_segmenter(self, backend: str):
        """Load an auto-seg model, reporting failures in the status bar. None on failure."""
        self.gui.text(f'Loading auto-label model ({backend})...')
        self.gui.process_events()
        try:
            model = create_auto_segmenter(self.cfg, self.device, backend)
        except Exception as exc:  # bad weights/config should not kill the session
            log.exception('Auto-seg model failed to load')
            self.gui.text(f'Auto-seg model failed to load: {exc}')
            return None
        if model is None:
            key = ('autoseg_weights' if backend == 'surgnet' else
                   f'autoseg_sam31_models.{backend}.weights')
            self.gui.text(f'Auto-seg not configured (set {key} in config).')
        return model

    def _text_segmenter(self):
        """SAM 3.1 text model for free-form prompts when the backend has none.

        Uses the selected auto-label model if it is a SAM 3.1 entry, otherwise the
        first configured one (cached separately so the selection is unchanged).
        """
        sam_keys = [key for key, _ in autoseg_options(self.cfg) if key != 'surgnet']
        if not sam_keys:
            return None
        if self.autoseg_backend in sam_keys:
            if self._auto_seg is None:
                self._auto_seg = self._load_auto_segmenter(self.autoseg_backend)
            return self._auto_seg
        text_seg = getattr(self, '_text_seg', None)
        if text_seg is None or text_seg[0] != sam_keys[0]:
            model = self._load_auto_segmenter(sam_keys[0])
            self._text_seg = (sam_keys[0], model) if model is not None else None
        return self._text_seg[1] if self._text_seg is not None else None

    @manual_edit()
    def on_auto_segment(self):
        """Auto-label the current frame with the selected auto-seg model."""
        if self.propagating:
            return

        # Lazy-load the auto-seg model on first use
        if self._auto_seg is None:
            self._auto_seg = self._load_auto_segmenter(self.autoseg_backend)
            if self._auto_seg is None:
                return

        self.gui.text(f'Auto-segmenting frame {self.curr_ti}...')
        self.gui.process_events()

        # Run inference on the current frame
        seg_mask = self._auto_seg.segment(self.curr_image_np)

        # Validate
        if seg_mask.max() > self.num_objects:
            self.gui.text(
                f'Auto-seg produced class {seg_mask.max()} but num_objects={self.num_objects}. '
                f'Check autoseg_class_map in config.'
            )
            return

        # Snapshot for undo, then apply
        self._snapshot_mask()
        self.curr_mask = seg_mask
        self.curr_prob = index_numpy_to_one_hot_torch(
            self.curr_mask, self.num_objects + 1
        ).to(self.device)

        self.save_current_mask()
        self.show_current_frame()
        self.gui.text(f'Auto-segmented frame {self.curr_ti} '
                      f'({getattr(self._auto_seg, "name", self.autoseg_backend)}).')

    @manual_edit(targeted=True)
    def on_text_prompt(self, text: str):
        """Segment the current frame using a text prompt.

        Uses the propagation backend's own grounding model when it has one
        (SAM 3); otherwise a SAM 3.1 text auto-label model.
        """
        if self.propagating:
            return
        text = text.strip()
        if not text:
            return

        if not getattr(self._propagation, 'supports_text_prompts', False):
            self._text_prompt_with_autoseg(text)
            return

        self.gui.text(f'Text prompt "{text}" on frame {self.curr_ti}, object {self.curr_object}...')
        self.gui.process_events()

        try:
            prob = self._propagation.add_text_prompt(
                frame_idx=self.curr_ti,
                obj_id=self.curr_object,
                text=text,
            )
        except Exception as e:
            self.gui.text(f'Text prompt failed: {e}')
            return

        self._snapshot_mask()
        self.curr_prob = prob
        self.curr_mask = self._prob_to_mask(prob)
        self.save_current_mask()
        self.show_current_frame()
        self.gui.text_prompt_input.clear()
        self.gui.text(f'Text prompt "{text}" applied to object {self.curr_object}.')

    def _text_prompt_with_autoseg(self, text: str):
        seg = self._text_segmenter()
        if seg is None:
            self.gui.text('Text prompts need a SAM 3.1 model: add one to autoseg_sam31_models '
                          'or use backend sam3.')
            return
        self.gui.text(f'Text prompt "{text}" on frame {self.curr_ti}, object {self.curr_object} '
                      f'({getattr(seg, "name", "SAM 3.1")})...')
        self.gui.process_events()
        try:
            hit = seg.segment_prompt(self.curr_image_np, text)
        except Exception as e:
            log.exception('Text prompt failed')
            self.gui.text(f'Text prompt failed: {e}')
            return
        if not hit.any():
            self.gui.text(f'No region matched "{text}" on frame {self.curr_ti}.')
            return

        self._snapshot_mask()
        mask = self.curr_mask.copy()
        mask[mask == self.curr_object] = 0  # the prompt replaces this object's region
        mask[hit] = self.curr_object
        self.curr_mask = mask
        self.curr_prob = index_numpy_to_one_hot_torch(mask, self.num_objects + 1).to(self.device)
        self.save_current_mask()
        self.show_current_frame()
        self.gui.text_prompt_input.clear()
        self.gui.text(f'Text prompt "{text}" applied to object {self.curr_object} '
                      f'({getattr(seg, "name", "SAM 3.1")}).')

    # -- Global memory (cross-video exemplars) ----------------------------------

    def on_save_to_global_memory(self):
        """Save the current frame's image + mask to the persistent global store."""
        if self.curr_mask.max() == 0:
            self.gui.text('Nothing to save — current mask is empty.')
            return

        video_name = os.path.basename(self.cfg['workspace'])
        frame_name = self.res_man.names[self.curr_ti]

        objects = sorted(set(int(v) for v in np.unique(self.curr_mask)) - {0})
        item = self.global_memory.add(
            name=frame_name,
            image=self.curr_image_np,
            mask=self.curr_mask,
            source_video=video_name,
            frame_idx=self.curr_ti,
            palette=self.res_man.palette,
        )
        self._refresh_global_memory_list()
        self.gui.text(
            f'Saved frame {self.curr_ti} to {video_name}/ — '
            f'objects {objects}, '
            f'{self.global_memory.total_count()} total items.'
        )

    def on_save_all_to_global_memory(self):
        """Save all permanent-memory frames to global memory, overwriting existing."""
        if not self.permanent_memory_frames:
            self.gui.text('No permanent memory frames to save.')
            return

        video_name = os.path.basename(self.cfg['workspace'])

        # remove existing folder for this video to avoid duplicates
        self.global_memory.remove_folder(video_name)

        saved = 0
        for ti in sorted(self.permanent_memory_frames):
            image_np = self.res_man.get_image(ti)
            mask_np = self.res_man.get_mask(ti)
            if mask_np is None or mask_np.max() == 0:
                self.gui.text(f'  Skipping frame {ti} — empty mask.')
                continue
            frame_name = self.res_man.names[ti]
            self.global_memory.add(
                name=frame_name,
                image=image_np,
                mask=mask_np,
                source_video=video_name,
                frame_idx=ti,
                palette=self.res_man.palette,
            )
            saved += 1

        self._refresh_global_memory_list()
        self.gui.text(
            f'Saved {saved} frame(s) to global memory ({video_name}/).'
        )

    def _load_markers_from_global_memory(self):
        """If global memory has a folder matching this workspace, restore timeline markers."""
        video_name = os.path.basename(self.cfg['workspace'])
        items = self.global_memory.folder_items(video_name)
        if not items:
            return
        for item in items:
            if 0 <= item.frame_idx < self.length:
                self.permanent_memory_frames.add(item.frame_idx)
        if self.permanent_memory_frames:
            self.gui.tl_slider.set_markers(self.permanent_memory_frames)
            self.gui.text(
                f'Loaded {len(self.permanent_memory_frames)} marker(s) from global memory ({video_name}/).'
            )

    # -- loading from global memory -------------------------------------------

    def _inject_items(self, items):
        """Inject a list of GlobalMemoryItems into permanent memory."""
        loaded = 0
        for item in items:
            self.gui.text(f'  Loading "{item.name}" from {item.source_video} (frame {item.frame_idx})...')
            self.gui.process_events()

            foreign_image_np = item.load_image()
            foreign_mask_np = item.load_mask()

            if foreign_mask_np.shape[:2] != (self.h, self.w):
                foreign_mask_np = cv2.resize(foreign_mask_np, (self.w, self.h),
                                             interpolation=cv2.INTER_NEAREST)
            if foreign_image_np.shape[:2] != (self.h, self.w):
                foreign_image_np = cv2.resize(foreign_image_np, (self.w, self.h),
                                              interpolation=cv2.INTER_LINEAR)

            if foreign_mask_np.max() > self.num_objects:
                self.gui.text(
                    f'  Skipped "{item.name}" — class {foreign_mask_np.max()} '
                    f'exceeds num_objects={self.num_objects}.'
                )
                continue

            foreign_image_torch = to_tensor(foreign_image_np).to(self.device)
            foreign_mask_torch = torch.from_numpy(
                foreign_mask_np.astype(np.int64)
            ).to(self.device)
            objects = sorted(set(int(v) for v in np.unique(foreign_mask_np)) - {0})

            with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
                self.processor.inject_permanent_memory(
                    foreign_image_torch, foreign_mask_torch, objects,
                )
            loaded += 1
            self.gui.text(f'  Done — objects {objects}, shape {foreign_image_np.shape[:2]}')

        self.update_memory_gauges()
        return loaded

    def _selected_folder_name(self):
        """Return the folder name selected in the global memory list, or None."""
        rows = [idx.row() for idx in self.gui.global_mem_list.selectedIndexes()]
        if not rows:
            return None
        folders = self.global_memory.folders()
        row = rows[0]
        if row >= len(folders):
            return None
        return folders[row][0]

    def on_load_folder_from_global_memory(self):
        """Inject all items from the selected folder."""
        folder_name = self._selected_folder_name()
        if folder_name is None:
            self.gui.text('Select a folder first.')
            return

        items = self.global_memory.folder_items(folder_name)
        n = self._inject_items(items)
        self._load_markers_from_global_memory()
        self.gui.text(f'Injected {n} item(s) from {folder_name}.')

    def on_load_all_from_global_memory(self):
        """Inject all items from all folders."""
        items = self.global_memory.all_items()
        if not items:
            self.gui.text('Global memory is empty.')
            return
        n = self._inject_items(items)
        self._load_markers_from_global_memory()
        self.gui.text(f'Injected {n} item(s) from global memory.')

    def on_remove_global_memory_folder(self):
        """Remove the selected folder from the global memory store."""
        folder_name = self._selected_folder_name()
        if folder_name is None:
            self.gui.text('Select a folder to remove.')
            return
        self.global_memory.remove_folder(folder_name)
        self._refresh_global_memory_list()
        self.gui.text(f'Removed folder {folder_name}.')

    def _refresh_global_memory_list(self):
        video_name = os.path.basename(self.cfg['workspace'])
        self.gui.update_global_memory_list(self.global_memory.folders(), video_name)

    def _open_in_explorer(self, path):
        import subprocess, sys
        if sys.platform == 'darwin':
            subprocess.Popen(['open', path])
        elif sys.platform == 'win32':
            subprocess.Popen(['explorer', path])
        else:
            subprocess.Popen(['xdg-open', path])

    def on_open_workspace(self):
        """Open the current workspace folder in the system file manager."""
        workspace = self.cfg['workspace']
        self._open_in_explorer(workspace)
        self.gui.text(f'Opening {workspace}')

    def on_open_global_memory_folder(self, item):
        """Open the double-clicked global memory folder in the file manager."""
        folder_name = item.text().rsplit('(', 1)[0].strip()
        folder_path = str(self.global_memory.store_dir / folder_name)
        self._open_in_explorer(folder_path)
        self.gui.text(f'Opening {folder_path}')

    # ── Mask slot management (snapshot / switch / clear-to-end) ──────

    def on_snapshot_masks(self):
        """Copy masks to a named slot for comparison."""
        if self.propagating:
            return
        from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout,
                                       QLabel, QLineEdit, QCheckBox,
                                       QDialogButtonBox)
        dlg = QDialog(self.gui)
        dlg.setWindowTitle('Save version')
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel('Version name (saved as masks_<name>):'))
        name_edit = QLineEdit(str(self.res_man.next_free_mask_slot()))
        layout.addWidget(name_edit)
        copy_all_cb = QCheckBox('Copy all masks (otherwise current frame only)')
        copy_all_cb.setChecked(False)
        layout.addWidget(copy_all_cb)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name = name_edit.text().strip()
        if not name:
            return
        copy_all = copy_all_cb.isChecked()
        self.gui.text(f'Saving version masks_{name}...')
        self.gui.process_events()
        self.res_man.snapshot_masks_named(name, copy_all=copy_all, ti=self.curr_ti)
        what = 'all masks' if copy_all else f'frame {self.curr_ti}'
        self.gui.text(f'Version masks_{name} saved ({what}).')
        self._update_mask_slot_buttons()

    def on_switch_to_slot(self, slot: str | None):
        """Switch to a specific mask slot (None = primary 'masks')."""
        if self.propagating or slot == self._current_mask_slot:
            return
        if self.curr_frame_dirty:
            self.save_current_mask()
        self.res_man.flush()
        self._undo_stack.clear()
        self.reset_this_interaction()
        self.history.log('mask_version', slot=slot, frame=self.curr_ti)
        self._previous_mask_slot = self._current_mask_slot
        self.res_man.switch_mask_dir(slot)
        self._current_mask_slot = slot
        self.load_current_image_mask()
        self.show_current_frame()
        label = 'masks' if slot is None else f'masks_{slot}'
        self.gui.text(f'Switched to {label}.')
        self._update_mask_slot_buttons()

    def on_switch_mask_slot(self):
        """W key: A/B toggle between current and previous mask slot."""
        if self.propagating:
            return
        prev = self._previous_mask_slot
        if prev == self._current_mask_slot:
            self.gui.text('No previous slot to toggle to.')
            return
        # Check the previous slot still exists
        if prev is not None and prev not in self.res_man.get_available_mask_slots():
            self.gui.text(f'Previous slot masks_{prev} no longer exists.')
            return
        self.on_switch_to_slot(prev)

    def on_clear_masks_to_end(self):
        """Remove all mask files from the current frame to the end of the video."""
        if self.propagating:
            return
        from PySide6.QtWidgets import QMessageBox
        remaining = self.T - self.curr_ti
        reply = QMessageBox.question(
            self.gui, 'Clear masks to end',
            f'Delete all masks from frame {self.curr_ti} to end ({remaining} frames)?\n'
            'This cannot be undone.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.gui.text(f'Clearing masks from frame {self.curr_ti} to end...')
        self.gui.process_events()
        self.res_man.flush()
        if self.locked_classes:
            deleted = 0
            for ti in range(self.curr_ti, self.T):
                previous = self.res_man.get_mask(ti)
                if previous is not None:
                    mask = protect_locked_pixels(previous, np.zeros_like(previous),
                                                 self.locked_classes)
                    self.res_man.save_mask(ti, mask)
                    deleted += 1
        else:
            deleted = self.res_man.delete_masks_from_frame(self.curr_ti)
        self.history.log('clear_masks_to_end', frame=self.curr_ti,
                         locked=sorted(self.locked_classes))
        # Reload current frame
        self.load_current_image_mask()
        self.show_current_frame()
        self.gui.text(f'Deleted {deleted} mask(s) from frame {self.curr_ti} to end.')

    def _update_mask_slot_buttons(self):
        slots = self.res_man.get_available_mask_slots()
        self.gui.update_mask_slot_buttons(slots, self._current_mask_slot)

    def on_save_soft_mask_toggle(self):
        self.save_soft_mask = self.gui.save_soft_mask_checkbox.isChecked()

    # ── Class Power callbacks ────────────────────────────────────────

    def _has_non_default_class_power(self) -> bool:
        """Return True if any class power weight or global power differs from 1.0."""
        if self.global_power_weight != 1.0:
            return True
        return not torch.allclose(self.class_power_weights,
                                  torch.ones_like(self.class_power_weights))

    def _effective_weights(self) -> torch.Tensor:
        """Return class power weights with global multiplier applied to foreground channels."""
        w = self.class_power_weights.clone()
        w[1:] *= self.global_power_weight
        return w

    def _prob_to_mask(self, prob: torch.Tensor) -> np.ndarray:
        """Central prob→mask conversion, applying class power when active."""
        if self._has_non_default_class_power():
            return torch_prob_to_numpy_mask_weighted(
                prob, self._effective_weights(), self.class_power_mode)
        return torch_mask_to_numpy_uint8(self.processor.output_prob_to_mask(prob))

    @manual_edit()
    def on_global_power_changed(self, value: float):
        """Called by GUI when the global soft mask power slider changes."""
        self.global_power_weight = value
        # live update: recompute mask from existing prob (only when soft masks are available)
        if self.curr_prob is not None:
            self.curr_mask = self._prob_to_mask(self.curr_prob)
            if self.fill_gaps:
                self.curr_mask = self.fill_mask_gaps(self.curr_mask)
            self.save_current_mask()
            self.show_current_frame()

    @manual_edit(targeted=True)
    def on_class_power_changed(self, obj_id: int, value: float):
        """Called by GUI when a per-class power slider changes."""
        self.class_power_weights[obj_id] = value
        # live update: recompute mask from existing prob (only when soft masks are available)
        if self.curr_prob is not None:
            self.curr_mask = self._prob_to_mask(self.curr_prob)
            if self.fill_gaps:
                self.curr_mask = self.fill_mask_gaps(self.curr_mask)
            self.save_current_mask()
            self.show_current_frame()

    @manual_edit()
    def on_class_power_mode_changed(self):
        """Called by GUI when multiply/exponent radio changes."""
        self.class_power_mode = self.gui.get_class_power_mode()
        if self._has_non_default_class_power() and self.curr_prob is not None:
            self.curr_mask = self._prob_to_mask(self.curr_prob)
            if self.fill_gaps:
                self.curr_mask = self.fill_mask_gaps(self.curr_mask)
            self.save_current_mask()
            self.show_current_frame()

    @manual_edit()
    def on_class_power_reset(self):
        """Reset all class power weights (including global) to 1.0."""
        self.class_power_weights.fill_(1.0)
        self.global_power_weight = 1.0
        self.gui.reset_class_power_sliders()
        if self.curr_prob is not None:
            self.curr_mask = self._prob_to_mask(self.curr_prob)
            if self.fill_gaps:
                self.curr_mask = self.fill_mask_gaps(self.curr_mask)
            self.save_current_mask()
            self.show_current_frame()

    def on_fill_gaps_toggle(self):
        self.fill_gaps = self.gui.fill_gaps_checkbox.isChecked()
        state = 'ON' if self.fill_gaps else 'OFF'
        self.gui.text(f'Fill gaps: {state}')

    def on_crf_toggle(self):
        self.crf_enabled = self.gui.crf_checkbox.isChecked()
        if self.crf_enabled and not _crf_available():
            self.gui.text('CRF unavailable — install pydensecrf2')
            self.crf_enabled = False
            self.gui.crf_checkbox.setChecked(False)
            return
        state = 'ON' if self.crf_enabled else 'OFF'
        self.gui.text(f'CRF refine: {state}')

    @manual_edit()
    def on_apply_crf_current_frame(self):
        if not _crf_available():
            self.gui.text('CRF unavailable — install pydensecrf2')
            return
        self._snapshot_mask()
        self.convert_current_image_mask_torch()
        self.curr_prob = _apply_crf(self.curr_image_np, self.curr_prob)
        self.curr_mask = self._prob_to_mask(self.curr_prob)
        self.curr_mask = self._prob_to_mask(self.curr_prob)
        self.save_current_mask()
        self.show_current_frame()
        self.gui.text(f'CRF applied to frame {self.curr_ti}.')

    def fill_mask_gaps(self, mask: np.ndarray, iterations: int = 3) -> np.ndarray:
        """Dilate each labeled segment into background pixels to close thin gaps."""
        bg_mask = (mask == 0)
        if not bg_mask.any():
            return mask
        mask = mask.copy()
        obj_ids = np.unique(mask)
        obj_ids = obj_ids[obj_ids > 0]
        for obj_id in obj_ids:
            obj_mask = (mask == obj_id)
            dilated = binary_dilation(obj_mask, iterations=iterations)
            fill = dilated & bg_mask
            mask[fill] = obj_id
            bg_mask[fill] = False
        return mask

    def on_toggle_vis_mode(self):
        if self.vis_mode == 'davis':
            self.vis_mode = 'light'
        elif self.vis_mode == 'light':
            self.vis_mode = 'image'
        elif self.vis_mode == 'image':
            self.vis_mode = 'davis'
        else:
            self.vis_mode = 'davis'
        print(f'Visualization mode changed to {self.vis_mode}')

        # Update the dropdown menu to show the current mode
        self.gui.combo.setCurrentText(self.vis_mode)
        self.show_current_frame()

    @property
    def h(self) -> int:
        return self.res_man.h

    @property
    def w(self) -> int:
        return self.res_man.w

    @property
    def T(self) -> int:
        return self.res_man.T
