"""CUTIE + RITM backend — thin wrapper over existing InferenceCore and ClickController."""
from __future__ import annotations

from typing import Any, List, Optional

import torch
from omegaconf import DictConfig

from gui.backends.base import MemoryStatus


class CutieBackend:
    """Wraps InferenceCore to satisfy the PropagationBackend protocol."""

    def __init__(self, cutie_model, cfg: DictConfig, *, torch_rt=None,
                 trt_encoder=None, trt_mask_decoder=None,
                 trt_readout=None) -> None:
        from gui.cutie.inference.inference_core import InferenceCore
        self._core = InferenceCore(cutie_model, cfg, torch_rt=torch_rt,
                                   trt_encoder=trt_encoder,
                                   trt_mask_decoder=trt_mask_decoder,
                                   trt_readout=trt_readout)
        self._cfg = cfg

    # -- PropagationBackend interface ------------------------------------------

    def step(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        objects: Optional[List[int]] = None,
        *,
        frame_idx: Optional[int] = None,
        idx_mask: bool = True,
        end: bool = False,
        force_permanent: bool = False,
    ) -> torch.Tensor:
        output_prob = self._core.step(
            image, mask, objects,
            idx_mask=idx_mask, end=end, force_permanent=force_permanent,
        )
        return self._to_canonical_prob(output_prob)

    def _to_canonical_prob(self, output_prob: torch.Tensor) -> torch.Tensor:
        num_classes = self._cfg['num_objects'] + 1
        if output_prob.shape[0] == num_classes and all(
                tmp_id == obj.id for tmp_id, obj in self._core.object_manager.tmp_id_to_obj.items()):
            return output_prob

        height, width = output_prob.shape[-2:]
        canonical = torch.zeros(num_classes,
                                height,
                                width,
                                device=output_prob.device,
                                dtype=output_prob.dtype)
        if output_prob.shape[0] > 0:
            canonical[0] = output_prob[0]
        for tmp_id, obj in self._core.object_manager.tmp_id_to_obj.items():
            if tmp_id < output_prob.shape[0] and 1 <= obj.id < num_classes:
                canonical[obj.id] = output_prob[tmp_id]
        return canonical

    def clear_memory(self) -> None:
        self._core.clear_memory()

    def clear_non_permanent_memory(self) -> None:
        self._core.clear_non_permanent_memory()

    def clear_sensory_memory(self) -> None:
        self._core.clear_sensory_memory()

    def clear_permanent_memory(self) -> None:
        self._core.clear_permanent_memory()

    def clear_working_memory(self) -> None:
        self._core.clear_working_memory()

    def clear_long_term_memory(self) -> None:
        self._core.clear_long_term_memory()

    def update_config(self, cfg: Any) -> None:
        self._core.update_config(cfg)

    def delete_objects(self, objects: List[int]) -> None:
        self._core.delete_objects(objects)

    def output_prob_to_mask(self, output_prob: torch.Tensor) -> torch.Tensor:
        if output_prob.shape[0] == self._cfg['num_objects'] + 1:
            return torch.argmax(output_prob, dim=0)
        return self._core.output_prob_to_mask(output_prob)

    def inject_permanent_memory(self, image, mask, objects):
        import torch
        # Build a one-hot mask with a channel for EVERY object (not just
        # those present) so CUTIE registers them all in canonical order —
        # avoids tmp_id ordering assertions when subsets differ across calls.
        num_objects = self._cfg['num_objects']
        prob_mask = torch.zeros(num_objects, *mask.shape[-2:],
                                device=mask.device, dtype=torch.float)
        for i in range(num_objects):
            prob_mask[i] = (mask == (i + 1)).float()

        saved_ti = self._core.curr_ti
        saved_last_mem_ti = self._core.last_mem_ti
        # Clear sensory memory to avoid spatial-size mismatches with
        # features cached from prior video frames.
        self._core.memory.clear_sensory_memory()
        self._core.step(image, prob_mask, idx_mask=False, force_permanent=True)
        self._core.curr_ti = saved_ti
        self._core.last_mem_ti = saved_last_mem_ti

    def get_memory_status(self) -> MemoryStatus:
        try:
            return MemoryStatus(
                perm_tokens=self._core.memory.work_mem.perm_size(0),
                work_tokens=self._core.memory.work_mem.non_perm_size(0),
                max_work_tokens=self._core.memory.max_work_tokens,
                long_tokens=self._core.memory.long_mem.non_perm_size(0),
                max_long_tokens=self._core.memory.max_long_tokens,
            )
        except AttributeError:
            return MemoryStatus()

    # -- Expose internals that controllers still read for spinbox defaults -----

    @property
    def memory(self):
        """Direct access for CUTIE-specific memory tuning UI."""
        return self._core.memory

    @property
    def mem_every(self):
        return self._core.mem_every


class RitmClickBackend:
    """Wraps ClickController to satisfy the ClickBackend protocol."""

    def __init__(self, checkpoint_path: str, device: str = 'cuda') -> None:
        from gui.click_controller import ClickController
        self._ctrl = ClickController(checkpoint_path, device=device)

    def interact(
        self,
        image: torch.Tensor,
        x: int,
        y: int,
        is_positive: bool,
        prev_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self._ctrl.interact(image, x, y, is_positive, prev_mask)

    def unanchor(self) -> None:
        self._ctrl.unanchor()

    def undo(self) -> Optional[torch.Tensor]:
        return self._ctrl.undo()
