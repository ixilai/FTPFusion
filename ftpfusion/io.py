from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def natural_key(value: str | Path) -> list[object]:
    """Return a case-insensitive natural-sort key."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(value))]


@dataclass(frozen=True)
class FramePair:
    name: str
    infrared: Path
    visible: Path


@dataclass(frozen=True)
class SequencePair:
    name: str
    infrared_dir: Path
    visible_dir: Path


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")

    files: list[Path] = []
    for entry in directory.iterdir():
        if entry.is_symlink():
            raise ValueError(f"Symlinks are not accepted in an input sequence: {entry}")
        if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES:
            files.append(entry)
    if not files:
        raise ValueError(f"No supported images found in: {directory}")
    return sorted(files, key=lambda path: natural_key(path.name))


def pair_frames(infrared_dir: Path, visible_dir: Path) -> list[FramePair]:
    """Pair two modalities by filename stem and reject all silent drops."""
    infrared_files = _image_files(infrared_dir)
    visible_files = _image_files(visible_dir)

    def by_stem(files: Iterable[Path], modality: str) -> dict[str, Path]:
        result: dict[str, Path] = {}
        for path in files:
            if path.stem in result:
                raise ValueError(
                    f"Duplicate {modality} frame stem '{path.stem}': "
                    f"{result[path.stem].name}, {path.name}"
                )
            result[path.stem] = path
        return result

    infrared_by_stem = by_stem(infrared_files, "infrared")
    visible_by_stem = by_stem(visible_files, "visible")
    infrared_stems = set(infrared_by_stem)
    visible_stems = set(visible_by_stem)
    if infrared_stems != visible_stems:
        missing_visible = sorted(infrared_stems - visible_stems, key=natural_key)
        missing_infrared = sorted(visible_stems - infrared_stems, key=natural_key)
        raise ValueError(
            "Infrared/visible frame IDs do not match. "
            f"Missing visible={missing_visible[:10]}, missing infrared={missing_infrared[:10]}"
        )

    stems = sorted(infrared_stems, key=natural_key)
    return [
        FramePair(
            name=infrared_by_stem[stem].name,
            infrared=infrared_by_stem[stem],
            visible=visible_by_stem[stem],
        )
        for stem in stems
    ]


def _subdirectories(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {root}")
    result: dict[str, Path] = {}
    for entry in root.iterdir():
        if entry.is_symlink():
            raise ValueError(f"Symlinked sequence directories are not accepted: {entry}")
        if entry.is_dir():
            result[entry.name] = entry
    return result


def discover_nested_sequences(
    root: Path,
    infrared_name: str = "infrared",
    visible_name: str = "visible",
) -> list[SequencePair]:
    """Discover either ROOT/{infrared,visible} or ROOT/SEQ/{infrared,visible}."""
    direct_infrared = root / infrared_name
    direct_visible = root / visible_name
    if direct_infrared.is_dir() or direct_visible.is_dir():
        if not (direct_infrared.is_dir() and direct_visible.is_dir()):
            raise ValueError(f"Both modality folders are required under {root}")
        return [SequencePair(root.name, direct_infrared, direct_visible)]

    sequences: list[SequencePair] = []
    for name, sequence_root in sorted(_subdirectories(root).items(), key=lambda item: natural_key(item[0])):
        infrared_dir = sequence_root / infrared_name
        visible_dir = sequence_root / visible_name
        if not infrared_dir.is_dir() or not visible_dir.is_dir():
            raise ValueError(
                f"Sequence '{name}' must contain both '{infrared_name}' and '{visible_name}' folders"
            )
        sequences.append(SequencePair(name, infrared_dir, visible_dir))
    if not sequences:
        raise ValueError(f"No sequences found under: {root}")
    return sequences


def discover_paired_roots(infrared_root: Path, visible_root: Path) -> list[SequencePair]:
    """Discover matching ROOT_IR/SEQ and ROOT_VI/SEQ directories."""
    infrared_sequences = _subdirectories(infrared_root)
    visible_sequences = _subdirectories(visible_root)
    if not infrared_sequences and not visible_sequences:
        return [SequencePair("sequence", infrared_root, visible_root)]
    if set(infrared_sequences) != set(visible_sequences):
        raise ValueError(
            "Infrared/visible sequence names do not match. "
            f"Only infrared={sorted(set(infrared_sequences) - set(visible_sequences), key=natural_key)}, "
            f"only visible={sorted(set(visible_sequences) - set(infrared_sequences), key=natural_key)}"
        )
    return [
        SequencePair(name, infrared_sequences[name], visible_sequences[name])
        for name in sorted(infrared_sequences, key=natural_key)
    ]


def read_rgb_tensor(path: Path) -> torch.Tensor:
    """Match the original BasicSR input conversion: BGR uint8 -> RGB float32 [0, 1]."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image: {path}")
    image = image.astype(np.float32) / 255.0
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()


def legacy_tensor_to_bgr_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Reproduce the final model's per-frame min-max conversion exactly."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(tensor.shape)}")
    minimum = float(tensor.min().item())
    maximum = float(tensor.max().item())
    if maximum <= minimum:
        raise ValueError("Cannot min-max normalize a constant fusion output")
    image = tensor.float().detach().cpu().clamp_(minimum, maximum)
    image = (image - minimum) / (maximum - minimum)
    image = image.numpy().transpose(1, 2, 0)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return (image * 255.0).round().astype(np.uint8)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write image: {path}")
