#!/usr/bin/env python3
"""Strict checkpoint-load check and optional bounded synthetic forward pass."""

from __future__ import annotations

import argparse
import hashlib
import resource
import sys
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftpfusion.engine import FTPFusionEngine  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--forward", action="store_true", help="Also run a 32x32, three-frame forward pass")
    args = parser.parse_args()

    config_path = ROOT / "configs" / "base.yaml"
    checkpoint_path = ROOT / "weights" / "FTPFusion_base.pth"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    engine = FTPFusionEngine(config["model"], checkpoint_path, args.device)
    parameter_count = sum(parameter.numel() for parameter in engine.model.parameters())
    print(f"strict_load=ok parameters={parameter_count:,}")
    print(f"checkpoint_sha256={sha256_file(checkpoint_path)}")

    if args.forward:
        torch.manual_seed(3047)
        infrared = torch.rand(3, 3, 32, 32)
        visible = torch.rand(3, 3, 32, 32)
        output = engine.infer_center(infrared, visible)
        print(
            f"forward=ok shape={tuple(output.shape)} "
            f"range=[{output.min().item():.8f}, {output.max().item():.8f}]"
        )

    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"peak_rss_gib={peak_rss_gib:.3f}")
    if peak_rss_gib > 8.0:
        raise RuntimeError(f"Peak RSS exceeds the 8 GiB release-check threshold: {peak_rss_gib:.3f} GiB")


if __name__ == "__main__":
    main()
