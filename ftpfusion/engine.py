from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .io import FramePair, legacy_tensor_to_bgr_uint8, read_rgb_tensor, write_image
from .model import FTPFusion


class _FrameCache:
    """Small CPU cache; memory stays bounded independently of video length."""

    def __init__(self, frames: list[FramePair], max_items: int = 5):
        self.frames = frames
        self.max_items = max_items
        self._infrared: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._visible: OrderedDict[int, torch.Tensor] = OrderedDict()

    @staticmethod
    def _get(cache: OrderedDict[int, torch.Tensor], index: int, path: Path, max_items: int) -> torch.Tensor:
        if index in cache:
            value = cache.pop(index)
            cache[index] = value
            return value
        value = read_rgb_tensor(path)
        cache[index] = value
        while len(cache) > max_items:
            cache.popitem(last=False)
        return value

    def infrared(self, index: int) -> torch.Tensor:
        return self._get(self._infrared, index, self.frames[index].infrared, self.max_items)

    def visible(self, index: int) -> torch.Tensor:
        return self._get(self._visible, index, self.frames[index].visible, self.max_items)


class FTPFusionEngine:
    """Strict, bounded-memory inference for the released FTPFusion checkpoint."""

    def __init__(self, model_config: dict[str, Any], checkpoint: Path, device: str):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.model = FTPFusion(**model_config).to(self.device)
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint_data, dict) or "params" not in checkpoint_data:
            raise ValueError("Checkpoint must be a mapping containing the 'params' state dict")
        self.model.load_state_dict(checkpoint_data["params"], strict=True)
        self.model.eval()

    @staticmethod
    def window_indices(center: int, length: int, window_size: int) -> list[int]:
        radius = window_size // 2
        return [min(max(index, 0), length - 1) for index in range(center - radius, center + radius + 1)]

    @torch.inference_mode()
    def infer_center(self, infrared_clip: torch.Tensor, visible_clip: torch.Tensor) -> torch.Tensor:
        """Infer one center frame from two TCHW clips."""
        if infrared_clip.shape != visible_clip.shape:
            raise ValueError(
                f"Infrared/visible clip shapes differ: {tuple(infrared_clip.shape)} vs "
                f"{tuple(visible_clip.shape)}"
            )
        if infrared_clip.ndim != 4:
            raise ValueError(f"Expected TCHW clips, got {tuple(infrared_clip.shape)}")

        infrared_clip = infrared_clip.unsqueeze(0).to(self.device)
        visible_clip = visible_clip.unsqueeze(0).to(self.device)
        _, time, _, height, width = infrared_clip.shape

        pad_height = (4 - height % 4) % 4
        pad_width = (4 - width % 4) % 4
        if pad_height or pad_width:
            infrared_clip = F.pad(
                infrared_clip.reshape(-1, *infrared_clip.shape[2:]),
                (0, pad_width, 0, pad_height),
                mode="reflect",
            ).reshape(1, time, 3, height + pad_height, width + pad_width)
            visible_clip = F.pad(
                visible_clip.reshape(-1, *visible_clip.shape[2:]),
                (0, pad_width, 0, pad_height),
                mode="reflect",
            ).reshape(1, time, 3, height + pad_height, width + pad_width)

        output = self.model(infrared_clip, visible_clip)["fusion"]
        output = output[:, time // 2, :, :height, :width]
        return output[0]

    def run_sequence(
        self,
        frames: list[FramePair],
        output_dir: Path,
        window_size: int = 3,
        skip_existing: bool = False,
    ) -> int:
        if window_size != 3:
            raise ValueError("The released checkpoint protocol requires window_size=3")
        cache = _FrameCache(frames)
        written = 0
        expected_shape: tuple[int, ...] | None = None
        progress_step = max(1, len(frames) // 10)
        for center, frame in enumerate(frames):
            output_path = output_dir / frame.name
            if skip_existing and output_path.is_file() and output_path.stat().st_size > 0:
                continue

            indices = self.window_indices(center, len(frames), window_size)
            infrared_items = [cache.infrared(index) for index in indices]
            visible_items = [cache.visible(index) for index in indices]
            shapes = {tuple(item.shape) for item in infrared_items + visible_items}
            if len(shapes) != 1:
                raise ValueError(f"Frame shapes differ around frame '{frame.name}': {sorted(shapes)}")
            current_shape = next(iter(shapes))
            if expected_shape is None:
                expected_shape = current_shape
            elif current_shape != expected_shape:
                raise ValueError(
                    f"Sequence resolution changes at '{frame.name}': {current_shape} vs {expected_shape}"
                )

            fused = self.infer_center(torch.stack(infrared_items), torch.stack(visible_items))
            write_image(output_path, legacy_tensor_to_bgr_uint8(fused))
            written += 1
            if (center + 1) % progress_step == 0 or center + 1 == len(frames):
                print(f"  frames {center + 1}/{len(frames)}")
        return written
