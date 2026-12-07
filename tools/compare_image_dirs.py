#!/usr/bin/env python3
"""Compare two flat image directories without silently dropping frames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftpfusion.io import pair_frames  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    pairs = pair_frames(args.reference, args.candidate)
    unequal_frames = 0
    unequal_pixels = 0
    maximum_difference = 0
    for pair in pairs:
        reference = cv2.imread(str(pair.infrared), cv2.IMREAD_UNCHANGED)
        candidate = cv2.imread(str(pair.visible), cv2.IMREAD_UNCHANGED)
        if reference is None or candidate is None:
            raise ValueError(f"Failed to decode pair: {pair.name}")
        if reference.shape != candidate.shape:
            raise ValueError(f"Shape mismatch for {pair.name}: {reference.shape} vs {candidate.shape}")
        difference = np.abs(reference.astype(np.int32) - candidate.astype(np.int32))
        frame_maximum = int(difference.max())
        maximum_difference = max(maximum_difference, frame_maximum)
        changed = int(np.count_nonzero(difference))
        if changed:
            unequal_frames += 1
            unequal_pixels += changed

    print(
        f"frames={len(pairs)} unequal_frames={unequal_frames} "
        f"unequal_values={unequal_pixels} max_abs_difference={maximum_difference}"
    )
    if unequal_frames:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
