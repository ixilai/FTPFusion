from pathlib import Path

import torch

from ftpfusion.engine import FTPFusionEngine
from ftpfusion.io import natural_key


def test_temporal_boundary_replication() -> None:
    assert FTPFusionEngine.window_indices(0, 5, 3) == [0, 0, 1]
    assert FTPFusionEngine.window_indices(2, 5, 3) == [1, 2, 3]
    assert FTPFusionEngine.window_indices(4, 5, 3) == [3, 4, 4]


def test_natural_sort() -> None:
    names = ["10.png", "2.png", "1.png"]
    assert sorted(names, key=natural_key) == ["1.png", "2.png", "10.png"]


def test_checkpoint_has_expected_container() -> None:
    checkpoint = torch.load(
        Path(__file__).resolve().parents[1] / "weights" / "FTPFusion_base.pth",
        map_location="cpu",
        weights_only=True,
    )
    assert set(checkpoint) == {"params"}
    assert len(checkpoint["params"]) == 434
