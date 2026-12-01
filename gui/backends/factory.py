"""Factory for creating inference backends based on config."""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from gui.backends.base import ClickBackend, PropagationBackend

log = logging.getLogger(__name__)


def _apply_torch_compile(model: nn.Module, cfg: DictConfig,
                         submodules: Optional[list] = None) -> nn.Module:
    """Apply torch.compile to a model or its submodules.

    Args:
        model: The model to compile.
        cfg: Config with ``torch_compile`` and ``torch_compile_mode`` keys.
        submodules: If given, compile only these named submodules instead of
            the whole model.  Each name must be a direct attribute.

    Returns:
        The (possibly modified) model.
    """
    if not cfg.get('torch_compile', False):
        return model
    mode = cfg.get('torch_compile_mode', 'max-autotune-no-cudagraphs')
    if submodules:
        for name in submodules:
            sub = getattr(model, name, None)
            if sub is not None:
                log.info("torch.compile: compiling %s.%s (mode=%s)",
                         type(model).__name__, name, mode)
                setattr(model, name,
                        torch.compile(sub, mode=mode, dynamic=True))
    else:
        log.info("torch.compile: compiling %s (mode=%s)",
                 type(model).__name__, mode)
        model = torch.compile(model, mode=mode, dynamic=True)
    return model


def _apply_fp8(model: nn.Module, cfg: DictConfig) -> nn.Module:
    """Apply FP8 weight-only quantization via torchao.

    Replaces weight storage with FP8 (E4M3) + per-tensor scale.  Compute
    remains in FP16/FP32 (respects existing autocast).  Memory bandwidth for
    weight loads is halved.

    Args:
        model: The model to quantize.
        cfg: Config with ``fp8`` key.

    Returns:
        The (possibly modified) model.
    """
    if not cfg.get('fp8', False):
        return model
    try:
        from torchao.quantization import quantize_, Float8WeightOnlyConfig
    except ImportError:
        log.warning("fp8: torchao not installed — skipping FP8 quantization.  "
                     "Install with: pip install torchao")
        return model
    log.info("fp8: applying FP8 weight-only quantization to %s",
             type(model).__name__)
    quantize_(model, Float8WeightOnlyConfig())
    return model


def autoseg_options(cfg: DictConfig) -> list:
    """``[(key, label), ...]`` for every auto-label model, in config order.

    ``surgnet`` is always offered; each entry of ``autoseg_sam31_models`` adds a
    SAM 3.1 text-prompt labeller (``{key: {label, weights, prompts?}}``).
    """
    options = [('surgnet', 'SurgNetXL')]
    for key, spec in (cfg.get('autoseg_sam31_models') or {}).items():
        options.append((str(key), str((spec or {}).get('label') or key)))
    return options


def create_auto_segmenter(cfg: DictConfig, device: str, backend: Optional[str] = None):
    """Create the auto-segmentation (auto-label) backend.

    ``backend`` (default ``cfg.autoseg_backend``, else ``'surgnet'``):

    - ``'surgnet'``: SurgNetXL 8-class seg head (``autoseg_weights``).
    - any key of ``autoseg_sam31_models``: SAM 3.1 detector with that entry's
      checkpoint, grounded with one text prompt per ATLAS class.

    Returns ``None`` when the selected backend has no weights configured.
    """
    backend = backend or cfg.get('autoseg_backend') or 'surgnet'
    sam31_models = cfg.get('autoseg_sam31_models') or {}
    if backend in sam31_models:
        return _create_sam31_text_segmenter(cfg, device, sam31_models[backend] or {})
    if backend != 'surgnet':
        keys = ', '.join(key for key, _ in autoseg_options(cfg))
        raise ValueError(f"Unknown autoseg_backend '{backend}'. Expected one of: {keys}")

    weights = cfg.get('autoseg_weights')
    if not weights:
        return None

    from gui.backends.surgnet_seg import SurgNetSegBackend

    # Build class map from config (list of "src:dst" ints) if provided
    class_map = None
    raw_map = cfg.get('autoseg_class_map')
    if raw_map:
        class_map = {int(k): int(v) for k, v in raw_map.items()}

    return SurgNetSegBackend(
        checkpoint=weights,
        device=device,
        class_map=class_map,
        torch_compile=cfg.get('torch_compile', False),
        torch_compile_mode=cfg.get('torch_compile_mode', 'max-autotune-no-cudagraphs'),
        fp8=cfg.get('fp8', False),
    )


def _create_sam31_text_segmenter(cfg: DictConfig, device: str, spec):
    weights = spec.get('weights')
    if not weights:
        return None
    from gui.backends.sam31_text_seg import (DEFAULT_FALLBACK_IDS, DEFAULT_PROMPTS,
                                             Sam31TextSegBackend)
    prompts = spec.get('prompts') or cfg.get('autoseg_sam31_prompts') or DEFAULT_PROMPTS
    prompts = {int(k): str(v) for k, v in dict(prompts).items()}
    num_objects = cfg.get('num_objects')
    if num_objects is not None:
        bad = [k for k in prompts if not 1 <= k <= int(num_objects)]
        if bad:
            raise ValueError(f'autoseg_sam31_prompts ids {bad} are outside 1..{num_objects}')
    fallback = cfg.get('autoseg_sam31_fallback')
    seg = Sam31TextSegBackend(
        weights, device,
        prompts=prompts,
        fallback_ids=DEFAULT_FALLBACK_IDS if fallback is None else list(fallback),
        threshold=float(spec.get('threshold') or cfg.get('autoseg_sam31_threshold', 0.5)),
    )
    if spec.get('label'):
        seg.name = str(spec['label'])
    return seg


def create_backends(
    cfg: DictConfig,
    device: str,
    image_dir: Optional[str] = None,
    *,
    shared_model=None,
    torch_rt=None,
) -> Tuple[PropagationBackend, ClickBackend]:
    """Create propagation + click backends based on ``cfg.backend``.

    Args:
        cfg: Hydra config with ``backend`` key (default ``'cutie'``).
        device: ``'cuda'``, ``'mps'``, or ``'cpu'``.
        image_dir: Path to workspace JPEG frames directory (required for SAM).
        shared_model: Pre-loaded model object to avoid reloading weights
            (used by the web server where the model is loaded once at startup).
        torch_rt: Optional :class:`~gui.torch_rt.TorchRT` instance for
            compiled resize operations.

    Returns:
        ``(propagation_backend, click_backend)`` tuple.
    """
    backend_name = cfg.get('backend', 'cutie')
    log.info(f"Initialising backend: {backend_name}")

    if backend_name == 'cutie':
        return _create_cutie(cfg, device, shared_model, torch_rt=torch_rt)
    elif backend_name == 'sam2':
        return _create_sam2(cfg, device, image_dir, shared_model)
    elif backend_name == 'sam3':
        return _create_sam3(cfg, device, image_dir, shared_model)
    elif backend_name == 'surgslot_sam3':
        from gui.backends.surgslot_backend import (
            SurgslotPropagationBackend, SurgslotClickBackend)
        propagation = SurgslotPropagationBackend(cfg, device, image_dir)
        try:
            click = SurgslotClickBackend(propagation._tracker, device)
        except Exception:
            propagation.close()
            raise
        return propagation, click
    elif backend_name == 'sam31':
        return _create_sam31(cfg, device, image_dir, shared_model)
    else:
        raise ValueError(
            f"Unknown backend '{backend_name}'. "
            f"Expected one of: cutie, sam2, sam3, sam31, surgslot_sam3"
        )


# -- CUTIE + RITM -------------------------------------------------------------

def _create_cutie(cfg, device, shared_model, *, torch_rt=None):
    from gui.backends.cutie_backend import CutieBackend, RitmClickBackend
    from gui.cutie.utils.download_models import download_models_if_needed

    trt_encoder = None
    trt_mask_decoder = None
    trt_readout = None

    if shared_model is not None:
        cutie = shared_model
    else:
        from gui.cutie.model.cutie import CUTIE
        download_models_if_needed()
        cutie = CUTIE(cfg).eval().to(device)
        weights = torch.load(cfg.weights, map_location=device)
        cutie.load_weights(weights)

        # --- TRT engines (must happen BEFORE FP8 / torch.compile) ---
        if torch_rt is not None and cfg.get('tensorrt', True):
            trt_encoder, trt_mask_decoder, trt_readout = _try_build_trt(
                cutie, cfg, torch_rt, device)

        # GPU optimisation: FP8 weight quantize, then torch.compile
        cutie = _apply_fp8(cutie, cfg)
        if trt_encoder is None:
            _apply_torch_compile(cutie, cfg, submodules=[
                'pixel_encoder', 'key_proj',
            ])

    propagation = CutieBackend(cutie, cfg, torch_rt=torch_rt,
                               trt_encoder=trt_encoder,
                               trt_mask_decoder=trt_mask_decoder,
                               trt_readout=trt_readout)
    click = RitmClickBackend(cfg.ritm_weights, device=device)
    return propagation, click


def _get_padded_hw(cfg, torch_rt):
    """Compute the padded internal resolution that InferenceCore will use."""
    mis = cfg.get('max_internal_size', 0)
    if mis > 0 and torch_rt.needs_resize(mis):
        ih, iw = torch_rt.internal_hw(mis)
    else:
        ih, iw = torch_rt.canvas_h, torch_rt.canvas_w
    ph = ih + (16 - ih % 16) % 16
    pw = iw + (16 - iw % 16) % 16
    return ph, pw


def _try_build_trt(cutie, cfg, torch_rt, device):
    """Attempt to build TRT engines for encoder, mask decoder, and readout."""
    try:
        from gui.trt_engine import TRTEncoder, TRTMaskDecoderManager, TRTReadout
    except ImportError:
        return None, None, None

    ph, pw = _get_padded_hw(cfg, torch_rt)
    weights_path = cfg.get('weights', '')
    fp16 = cfg.get('amp', True)
    NO = cfg.num_objects

    trt_encoder = TRTEncoder.build(
        cutie, (ph, pw),
        weights_path=weights_path, fp16=fp16, device=device,
    )

    trt_mask_decoder = TRTMaskDecoderManager(
        cutie,
        (ph, pw),
        weights_path=weights_path,
        fp16=fp16,
        device=device,
        fallback_num_objects=NO,
    )

    # TRT readout disabled: ONNX→TRT produces incorrect output despite
    # wrapper being verified correct in PyTorch (diff<0.025). Root cause is
    # in TRT's handling of the exported graph, not cache or precision.
    # Encoder + mask decoder TRT already give 1.6x speedup (163→108ms).
    trt_readout = None

    return trt_encoder, trt_mask_decoder, trt_readout


# -- SAM 2 --------------------------------------------------------------------

def _create_sam2(cfg, device, image_dir, shared_model):
    from gui.backends.sam2_backend import Sam2ClickBackend, Sam2PropagationBackend

    checkpoint = cfg.get('sam2_weights')
    model_cfg = cfg.get('sam2_model_cfg')
    if not checkpoint:
        raise ValueError("sam2_weights must be set in config when using backend: sam2")

    propagation = Sam2PropagationBackend(
        checkpoint=checkpoint,
        model_cfg=model_cfg,
        device=device,
        image_dir=image_dir,
        num_objects=cfg.num_objects,
        shared_predictor=shared_model,
    )
    click = Sam2ClickBackend(
        checkpoint=checkpoint,
        model_cfg=model_cfg,
        device=device,
        shared_model=shared_model,
    )
    return propagation, click


# -- SAM 3 --------------------------------------------------------------------

def _create_sam3(cfg, device, image_dir, shared_model):
    from gui.backends.sam3_backend import Sam3ClickBackend, Sam3PropagationBackend

    checkpoint = cfg.get('sam3_weights')  # None → auto-download from HF
    bpe_path = cfg.get('sam3_bpe_path')

    propagation = Sam3PropagationBackend(
        checkpoint=checkpoint,
        bpe_path=bpe_path,
        device=device,
        image_dir=image_dir,
        num_objects=cfg.num_objects,
        shared_model=shared_model,
    )
    # The tracker is built without a vision backbone (it's on the detector).
    # SAM3InteractiveImagePredictor needs the backbone for forward_image(),
    # so share the detector's backbone with the tracker.
    tracker = propagation._model.tracker
    if tracker.backbone is None:
        tracker.backbone = propagation._model.detector.backbone
    click = Sam3ClickBackend(
        tracker_model=tracker,
        device=device,
    )
    return propagation, click


# -- SAM 3.1 (Multiplex) ------------------------------------------------------

def _create_sam31(cfg, device, image_dir, shared_model):
    from gui.backends.sam31_backend import Sam31ClickBackend, Sam31PropagationBackend

    checkpoint = cfg.get('sam31_weights')  # None → auto-download from HF
    lora_weights = cfg.get('sam31_lora_weights')  # None → no LoRA

    propagation = Sam31PropagationBackend(
        checkpoint=checkpoint,
        device=device,
        image_dir=image_dir,
        num_objects=cfg.num_objects,
        shared_model=shared_model,
        lora_weights=lora_weights,
        frame_cache_size=cfg.get('sam31_frame_cache_size'),
    )
    click = Sam31ClickBackend(
        multiplex_model=propagation._model,
        device=device,
    )
    return propagation, click
