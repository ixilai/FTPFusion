"""Aligned input/reference clips for video fusion training."""
from bisect import bisect_right
import hashlib
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from .io import discover_paired_roots, pair_frames, read_rgb_tensor


class TrainingClips(Dataset):
    def __init__(self, data_root, frames, seed):
        root = Path(data_root)
        if (root / "input" / ".incomplete").exists():
            raise ValueError("Input generation did not finish")
        streams = []
        for split in ("input", "clean"):
            seqs = discover_paired_roots(root / split / "infrared", root / split / "visible")
            streams.append({s.name: pair_frames(s.infrared_dir, s.visible_dir) for s in seqs})
        inputs, refs = streams
        if not inputs or inputs.keys() != refs.keys():
            raise ValueError("Training inputs and references must have identical sequences")
        self.clips, self.ends = [], []
        digest = hashlib.sha256()
        total = 0
        for name, src in inputs.items():
            ref = refs[name]
            if [Path(x.name).stem for x in src] != [Path(x.name).stem for x in ref]:
                raise ValueError(f"Training input/reference frame IDs differ in {name}")
            self.clips.append((src, ref))
            digest.update(name.encode() + b"\0")
            for a, b in zip(src, ref):
                for f in (a.infrared, a.visible, b.infrared, b.visible):
                    digest.update(
                        f.name.encode() + b"\0" + str(f.stat().st_size).encode() + b"\0"
                    )
            total += len(src)
            self.ends.append(total)
        self.index_digest = digest.hexdigest()
        self.frames, self.seed = frames, seed
        if frames < 3 or not frames % 2:
            raise ValueError("Use an odd training window of at least three frames")

    def set_epoch(self, epoch, crop):
        if crop < 64 or crop % 4:
            raise ValueError("Training crops must be at least 64 pixels and divisible by four")
        self.epoch, self.crop = epoch, crop

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        s = bisect_right(self.ends, index)
        center = index - (self.ends[s - 1] if s else 0)
        src, ref = self.clips[s]
        ids = [
            max(0, min(len(src) - 1, center + d))
            for d in range(-(self.frames // 2), self.frames // 2 + 1)
        ]
        first = read_rgb_tensor(src[center].infrared)
        _, h, w = first.shape
        crop = self.crop
        if min(h, w) < crop:
            raise ValueError(f"Frame smaller than the requested {crop}-pixel crop")
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}")
        y, x = rng.randint(0, h - crop), rng.randint(0, w - crop)
        hflip, vflip, transpose = [rng.random() < 0.5 for _ in range(3)]

        def load(paths):
            seen = {}
            for path in dict.fromkeys(paths):
                img = first if path == src[center].infrared else read_rgb_tensor(path)
                if img.shape != first.shape:
                    raise ValueError(f"Misaligned training frames: {path.name}")
                patch = img[:, y : y + crop, x : x + crop]
                if hflip:
                    patch = patch.flip(-1)
                if vflip:
                    patch = patch.flip(-2)
                if transpose:
                    patch = patch.transpose(-1, -2)
                seen[path] = patch.contiguous()
            return torch.stack([seen[path] for path in paths])

        return tuple(
            load([getattr(pairs[i], mod) for i in ids])
            for pairs, mod in (
                (src, "infrared"),
                (src, "visible"),
                (ref, "infrared"),
                (ref, "visible"),
            )
        )
