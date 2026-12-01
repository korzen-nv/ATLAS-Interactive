"""Auto-segmentation backend using the SAM 3.1 detector with text prompts.

Each ATLAS class is mapped to a text concept (e.g. ``2: liver``).  The frame is
encoded once, every concept is grounded against it, and overlapping instance
masks are resolved per pixel by ``detection score * mask probability``.

Works with any SAM 3.1 checkpoint that contains the detector — the HF
multiplex layout (``detector.*`` + ``tracker.model.*``, e.g. the Surgical SAM
3.1 ``joint_grouped_sam31_v2_best_multiplex.pt``) or a bare image-model layout
(``backbone.*``, ``transformer.*``, ...).
"""
from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import torch
from PIL import Image

log = logging.getLogger(__name__)

# ATLAS palette id → concept from the Surgical SAM 3.1 schema
# (/surgical-sam/surgical_sam31_v2/config.json ``schema_concepts``).
DEFAULT_PROMPTS: Dict[int, str] = {
    1: 'abdominal wall',
    2: 'liver',
    3: 'liver ligament',
    4: 'gastrointestinal tract',
    6: 'connective tissue',
    9: 'fat',
    12: 'gallbladder',
    14: 'cystic plate',
    15: 'cystic duct',
    16: 'cystic artery',
    20: 'surgical instrument',
    21: 'hook',
    22: 'grasper',
    23: 'scissors',
    25: 'clipper',
}
# Generic classes only fill pixels no specific class claimed, so a confident
# "surgical instrument" mask does not overwrite "grasper"/"hook".
DEFAULT_FALLBACK_IDS = (20,)

# Fraction of model parameters that may be absent from the checkpoint before we
# refuse to run (the tracker-only necks are legitimately absent in some files).
_MAX_MISSING_FRACTION = 0.05


def _build_sam31_image_model(device: str):
    """SAM 3.1 detector as a standalone image-grounding model.

    Mirrors ``build_sam31_image_model`` from the Surgical SAM 3.1 sam3 fork,
    built from helpers present in the stock ``sam3`` package.
    """
    import pkg_resources
    from sam3 import model_builder as mb

    needed = ('SAM3VLBackboneTri', '_create_multiplex_tri_backbone', '_create_text_encoder',
              '_create_sam3_transformer', '_create_dot_product_scoring',
              '_create_segmentation_head', '_create_geometry_encoder', '_create_sam3_model')
    absent = [n for n in needed if not hasattr(mb, n)]
    if absent:
        raise RuntimeError(f'The loaded sam3 package ({mb.__file__}) lacks SAM 3.1 image '
                           f'builder pieces: {absent}')

    class _SAM31ImageBackbone(mb.SAM3VLBackboneTri):
        """Detector branch only — skip the tracker necks."""

        def forward_image(self, samples, **kwargs):
            return super().forward_image(samples, need_sam3_out=True,
                                         need_interactive_out=False,
                                         need_propagation_out=False)

    bpe_path = pkg_resources.resource_filename('sam3', 'assets/bpe_simple_vocab_16e6.txt.gz')
    backbone = _SAM31ImageBackbone(visual=mb._create_multiplex_tri_backbone(),
                                   text=mb._create_text_encoder(bpe_path), scalp=0)
    model = mb._create_sam3_model(backbone, mb._create_sam3_transformer(),
                                  mb._create_geometry_encoder(),
                                  mb._create_segmentation_head(),
                                  mb._create_dot_product_scoring(),
                                  inst_interactive_predictor=None, eval_mode=True)
    return model


def detector_state_dict(ckpt: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Extract detector weights from a multiplex (``detector.*``) or bare checkpoint."""
    if 'model' in ckpt and isinstance(ckpt['model'], dict):
        ckpt = ckpt['model']
    prefix = 'detector.'
    if any(k.startswith(prefix) for k in ckpt):
        return {k[len(prefix):]: v for k, v in ckpt.items() if k.startswith(prefix)}
    return {k: v for k, v in ckpt.items()
            if not k.startswith(('tracker.', 'inst_interactive_predictor.'))}


def load_detector_weights(model: torch.nn.Module, ckpt: Mapping[str, torch.Tensor],
                          source: str = 'checkpoint') -> None:
    state = detector_state_dict(ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected = len(model.state_dict())
    if len(missing) > _MAX_MISSING_FRACTION * expected:
        raise ValueError(
            f'{source} is not a SAM 3.1 detector checkpoint: {len(missing)}/{expected} '
            f'detector weights missing (e.g. {missing[:3]}). Use a SAM 3.1 checkpoint that '
            f'includes the detector, e.g. joint_grouped_sam31_v2_best_multiplex.pt.')
    if missing:
        log.warning('SAM 3.1 text-seg: %d missing keys (%s…)', len(missing), missing[:3])
    if unexpected:
        log.warning('SAM 3.1 text-seg: %d unexpected keys (%s…)', len(unexpected), unexpected[:3])


def compose_label_map(detections: Iterable[tuple], shape: tuple,
                      fallback_ids: Iterable[int] = ()) -> np.ndarray:
    """Resolve per-class instance detections into one (H, W) uint8 label map.

    Args:
        detections: iterable of ``(obj_id, mask_probs (N, H, W), scores (N,))``
            tensors.  A pixel's confidence for an instance is
            ``score * prob`` where ``prob > 0.5``.
        shape: (H, W) of the output.
        fallback_ids: classes that only fill pixels left unlabeled by others.
    """
    fallback_ids = set(fallback_ids)
    labels = torch.zeros(shape, dtype=torch.uint8)
    best = torch.zeros(shape, dtype=torch.float32)
    deferred = []
    for obj_id, probs, scores in detections:
        if probs is None or probs.shape[0] == 0:
            continue
        probs = probs.float().cpu()
        conf = torch.where(probs > 0.5, probs, torch.zeros(()))
        conf = (conf * scores.float().cpu().view(-1, 1, 1)).amax(dim=0)
        if obj_id in fallback_ids:
            deferred.append((obj_id, conf))
            continue
        win = conf > best
        best[win] = conf[win]
        labels[win] = obj_id
    # fallbacks compete among themselves for still-unlabeled pixels only
    fb_best = torch.zeros(shape, dtype=torch.float32)
    for obj_id, conf in deferred:
        win = (labels == 0) & (conf > fb_best)
        fb_best[win] = conf[win]
        labels[win] = obj_id
    return labels.numpy()


class Sam31TextSegBackend:
    """Prompt-free auto-labelling via SAM 3.1 text grounding.

    ``segment(image_np)`` returns an (H, W) uint8 map of ATLAS object IDs, the
    same contract as :class:`gui.backends.surgnet_seg.SurgNetSegBackend`.
    """

    name = 'SAM 3.1 text'

    def __init__(self, checkpoint: str, device: str = 'cuda', *,
                 prompts: Optional[Mapping[int, str]] = None,
                 fallback_ids: Iterable[int] = DEFAULT_FALLBACK_IDS,
                 threshold: float = 0.5, model=None) -> None:
        from sam3.model.sam3_image_processor import Sam3Processor

        self._device = device
        self._prompts = {int(k): str(v) for k, v in (prompts or DEFAULT_PROMPTS).items()}
        self._fallback_ids = tuple(int(i) for i in fallback_ids)
        if model is None:
            model = _build_sam31_image_model(device)
            ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
            load_detector_weights(model, ckpt, checkpoint)
            del ckpt
            model = model.to(device).eval()
        self._model = model
        self._processor = Sam3Processor(model, device=device, confidence_threshold=threshold)
        log.info('SAM 3.1 text-seg loaded (%d prompts) on %s', len(self._prompts), device)

    def _autocast(self):
        if torch.device(self._device).type == 'cuda':
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return nullcontext()

    def segment_prompt(self, image_np: np.ndarray, prompt: str) -> np.ndarray:
        """(H, W) bool mask: union of all instances matching a free-form text prompt."""
        h, w = image_np.shape[:2]
        with torch.inference_mode(), self._autocast():
            state = self._processor.set_image(Image.fromarray(image_np))
            out = self._processor.set_text_prompt(state=state, prompt=prompt)
            probs = out['masks_logits']  # (N, 1, H, W), already sigmoid
            if probs.shape[0] == 0:
                return np.zeros((h, w), dtype=bool)
            return (probs[:, 0] > 0.5).any(dim=0).cpu().numpy()

    def segment(self, image_np: np.ndarray) -> np.ndarray:
        """Run text-prompted segmentation on an (H, W, 3) uint8 RGB image."""
        h, w = image_np.shape[:2]
        detections = []
        with torch.inference_mode(), self._autocast():
            state = self._processor.set_image(Image.fromarray(image_np))
            for obj_id, prompt in self._prompts.items():
                out = self._processor.set_text_prompt(state=state, prompt=prompt)
                probs = out['masks_logits']  # (N, 1, H, W), already sigmoid
                detections.append((obj_id, probs[:, 0], out['scores']))
        return compose_label_map(detections, (h, w), self._fallback_ids)
