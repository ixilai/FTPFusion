"""A small CPU train/resume/infer round trip using generated images."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch
import yaml

import train
from ftpfusion.engine import FTPFusionEngine
from ftpfusion.training_data import TrainingClips


def test_training_round_trip(tmp_path, monkeypatch):
    rng = np.random.default_rng(39)
    data = tmp_path / "data"
    for i in range(3):
        for modality in ("infrared", "visible"):
            im = rng.integers(30, 210, size=(68, 68, 3), dtype=np.uint8)
            for split, arr in (("input", im), ("clean", im + 3)):
                folder = data / split / modality / "scene"
                folder.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(folder / f"{i}.png"), arr)
    clips = TrainingClips(data, 7, 1)
    clips.set_epoch(0, 64)
    ir, vi, ref_ir, ref_vi = clips[0]
    assert ir.shape == (7, 3, 64, 64) and torch.equal(ir[0], ir[3])
    assert torch.allclose(ref_ir - ir, torch.full_like(ir, 3 / 255), atol=1e-7)
    cfg = yaml.safe_load((train.ROOT / "configs/train.yaml").read_text())
    cfg.update(epochs=2, warmup_steps=1)
    cfg["schedules"]["paper"] = [
        dict(start_epoch=1, crop=64, batch=1),
        dict(start_epoch=2, crop=68, batch=1),
    ]
    conf = tmp_path / "small.yaml"
    conf.write_text(yaml.safe_dump(cfg))

    def run(folder, limit, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train.py",
                "--data",
                str(data),
                "--device",
                "cpu",
                "--config",
                str(conf),
                "--output",
                str(folder),
                "--max-steps",
                str(limit),
                *extra,
            ],
        )
        train.main()

    def params(folder):
        return torch.load(folder / "model.pth", weights_only=True)["params"]

    resumed, straight = tmp_path / "resumed", tmp_path / "straight"
    run(resumed, 1)
    first = params(resumed)
    run(resumed, 4, "--resume")
    run(straight, 4)
    end = params(resumed)
    assert any(not torch.equal(first[k], end[k]) for k in end)
    assert all(torch.equal(x, end[k]) for k, x in params(straight).items())
    model_cfg = yaml.safe_load((train.ROOT / "configs/base.yaml").read_text())["model"]
    img = FTPFusionEngine(model_cfg, resumed / "model.pth", "cpu").infer_center(ir[:3], vi[:3])
    assert img.shape == (3, 64, 64) and torch.isfinite(img).all()
    (data / "clean/visible/scene/1.png").rename(data / "clean/visible/scene/missing.png")
    with pytest.raises(ValueError, match="frame IDs"):
        TrainingClips(data, 7, 1)
