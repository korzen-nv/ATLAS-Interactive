"""Bounded SAM 3.1 frame storage for persistent headless sessions.

Uses SAM's own preprocessing, without its uncancellable whole-video loader thread.
"""
from collections import OrderedDict
from pathlib import Path

import torch


class Sam31LazyFrames:

    def __init__(self, image_dir, image_size, capacity=8):
        from sam3.model.io_utils import _load_img_as_tensor
        self.load_image = _load_img_as_tensor
        self.paths = sorted(
            (p for p in Path(image_dir).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')),
            key=lambda p: int(p.stem))
        self.image_size = image_size
        self.capacity = capacity
        self.cache = OrderedDict()
        self.video_height = self.video_width = None
        self[0]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if not 0 <= index < len(self.paths):
            raise IndexError(index)
        if index not in self.cache:
            image, height, width = self.load_image(str(self.paths[index]), self.image_size)
            self.video_height, self.video_width = height, width
            image = image.to(torch.float16)
            image -= torch.tensor((.5, .5, .5), dtype=torch.float16)[:, None, None]
            image /= torch.tensor((.5, .5, .5), dtype=torch.float16)[:, None, None]
            self.cache[index] = image
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]
