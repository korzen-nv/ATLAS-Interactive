"""SurgSLOT-SAM3 tracking and clicks using the optional local SurgSLOT source tree."""
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from gui.backends.sam3_backend import Sam3PropagationBackend, Sam3ClickBackend


def load_surgslot_builder(repo):
    """Select the fork before importing sam3; never replace an installed package."""
    if not repo:
        raise ValueError('Set surgslot_repo or pass --surgslot-repo to the SurgSLOT checkout.')
    root = Path(repo).expanduser().resolve()
    source = root / 'surgslot-sam3' if (root / 'surgslot-sam3').is_dir() else root
    if not (source / 'sam3/model_builder.py').is_file():
        raise FileNotFoundError(f'No SurgSLOT SAM3 source found at {source}')
    loaded = sys.modules.get('sam3')
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(source):
        raise RuntimeError('Another SAM3 implementation is already imported. Restart the app '
                           'with --backend surgslot_sam3 to select SurgSLOT.')
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    importlib.invalidate_caches()
    builder = importlib.import_module('sam3.model_builder')
    if not Path(builder.__file__).resolve().is_relative_to(source):
        raise RuntimeError(f'SAM3 imported from {builder.__file__}, expected {source}')
    if not hasattr(builder, 'build_surgslot_sam3_predictor'):
        raise RuntimeError(f'{source} does not provide build_surgslot_sam3_predictor')
    return source, builder.build_surgslot_sam3_predictor


@contextmanager
def surgslot_precision(device):
    # The release inference path uses BF16, including when the desktop has an
    # outer FP16 context for other backends. Keep that setting scoped here.
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                        enabled=torch.device(device).type == 'cuda'):
        yield


class SurgslotPropagationBackend(Sam3PropagationBackend):
    supports_text_prompts = False  # Released checkpoint is the visual tracker, without VG.

    def __init__(self, cfg, device, image_dir):
        if torch.device(device).type != 'cuda':
            raise ValueError('SurgSLOT-SAM3 requires a CUDA device.')
        if not cfg.get('surgslot_repo'):
            raise ValueError('Set surgslot_repo or pass --surgslot-repo to the SurgSLOT checkout.')
        root = Path(cfg['surgslot_repo']).expanduser().resolve()
        source = root / 'surgslot-sam3' if (root / 'surgslot-sam3').is_dir() else root
        checkpoint = Path(cfg.get('surgslot_weights') or
                          source / 'checkpoints/surgslot-sam3_iSurg.pt').expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f'SurgSLOT checkpoint not found: {checkpoint}')
        size = int(cfg.get('surgslot_image_size', 672))
        if size <= 0 or size % 14:
            raise ValueError('surgslot_image_size must be a positive multiple of 14 (default 672).')
        _, builder = load_surgslot_builder(root)
        tracker = builder(checkpoint_path=str(checkpoint), image_size=size)
        # The fork enters a lifetime CUDA autocast context in its constructor.
        # Balance it here; all inference below uses an explicit scoped context.
        tracker.bf16_context.__exit__(None, None, None)
        tracker.eval().to(device)
        super().__init__(checkpoint=str(checkpoint), bpe_path=None, device=device,
                         image_dir=image_dir, num_objects=cfg['num_objects'],
                         shared_model=SimpleNamespace(tracker=tracker))

    @torch.inference_mode()
    def step(self, image, mask=None, objects=None, *, frame_idx=None, idx_mask=True,
             end=False, force_permanent=False):
        if mask is not None and objects is None:
            if idx_mask:
                objects = sorted({int(obj) for obj in mask.unique().tolist() if obj != 0}
                                 | self._object_ids)
            else:
                active = (mask.flatten(1).amax(1) > .5).nonzero().flatten().tolist()
                objects = sorted({i + 1 for i in active} | self._object_ids)
                indices = torch.tensor([obj - 1 for obj in objects], device=mask.device)
                mask = mask.index_select(0, indices.long())
        if not self._object_ids and not objects:
            self._curr_ti = frame_idx if frame_idx is not None else self._curr_ti + 1
            prob = image.new_zeros((self._num_objects + 1, *image.shape[-2:]))
            prob[0] = 1
            return prob
        with surgslot_precision(self._device):
            return super().step(image, mask, objects, frame_idx=frame_idx, idx_mask=idx_mask,
                                end=end, force_permanent=force_permanent)

    def _step_propagate(self):
        if self._propagation_gen is None:
            self._propagation_gen = self._tracker.propagate_in_video(
                self._state, start_frame_idx=self._curr_ti, max_frame_num_to_track=None,
                reverse=self._reverse, propagate_preflight=True)
        for frame_idx, obj_ids, _, logits, _ in self._propagation_gen:
            if frame_idx == self._curr_ti:
                return self._binary_dict_to_prob({
                    int(obj): logits[i].squeeze(0).float().sigmoid()
                    for i, obj in enumerate(obj_ids)
                })
        raise RuntimeError(f'SurgSLOT propagation ended before frame {self._curr_ti}.')

    def add_text_prompt(self, **kwargs):
        raise NotImplementedError('SurgSLOT-SAM3 supports visual clicks and masks, not text prompts.')

    @torch.inference_mode()
    def inject_permanent_memory(self, image, mask, objects):
        with surgslot_precision(self._device):
            return super().inject_permanent_memory(image, mask, objects)


class _ClickDecoderView:
    def __init__(self, decoder):
        self._decoder = decoder

    def __call__(self, *args, **kwargs):
        # The semantic decoder adds a fifth cls-token output. The generic
        # image predictor consumes the standard four outputs for click masks.
        return self._decoder(*args, **kwargs)[:4]

    def __getattr__(self, name):
        return getattr(self._decoder, name)


class _ClickTrackerView:
    def __init__(self, tracker):
        self._tracker = tracker

    def __getattr__(self, name):
        if name == 'sam_mask_decoder':
            return _ClickDecoderView(self._tracker.sam_mask_decoder)
        return getattr(self._tracker, name)


class SurgslotClickBackend(Sam3ClickBackend):
    def __init__(self, tracker_model, device):
        super().__init__(_ClickTrackerView(tracker_model), device)
        # The fork's image predictor hardcodes SAM3's 1008px feature shapes.
        # SurgSLOT's released 672px model has a 48px coarsest feature map.
        size = tracker_model.sam_image_embedding_size
        self._predictor._bb_feat_sizes = [(size * scale, size * scale) for scale in (4, 2, 1)]

    @torch.inference_mode()
    def interact(self, image, x, y, is_positive, prev_mask):
        with surgslot_precision(self._device):
            return super().interact(image, x, y, is_positive, prev_mask)

    @torch.inference_mode()
    def undo(self):
        with surgslot_precision(self._device):
            return super().undo()
