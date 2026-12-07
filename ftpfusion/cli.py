from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import torch
import yaml

from . import __version__
from .engine import FTPFusionEngine
from .io import FramePair, SequencePair, discover_nested_sequences, discover_paired_roots, pair_frames


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "FTPFusion_base.pth"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_fingerprint(frames: list[FramePair]) -> str:
    """Fingerprint pairing metadata without storing or exposing input paths."""
    digest = hashlib.sha256()
    for frame in frames:
        infrared_stat = frame.infrared.stat()
        visible_stat = frame.visible.stat()
        record = (
            frame.name,
            infrared_stat.st_size,
            visible_stat.st_size,
        )
        digest.update(json.dumps(record, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse aligned infrared-visible video sequences with the final FTPFusion checkpoint."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-root", type=Path, help="ROOT/SEQ/{infrared,visible} layout")
    source.add_argument("--ir-dir", type=Path, help="Infrared folder for one sequence")
    source.add_argument("--ir-root", type=Path, help="Infrared ROOT/SEQ layout")
    parser.add_argument("--vi-dir", type=Path, help="Visible folder paired with --ir-dir")
    parser.add_argument("--vi-root", type=Path, help="Visible ROOT/SEQ layout paired with --ir-root")
    parser.add_argument("--sequence-name", default="sequence", help="Output name for --ir-dir/--vi-dir")
    parser.add_argument("--ir-name", default="infrared", help="Infrared subfolder for --input-root")
    parser.add_argument("--vi-name", default="visible", help="Visible subfolder for --input-root")
    parser.add_argument("--sequence", action="append", help="Run only this sequence; repeat as needed")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only a matching incomplete run; existing complete frames are retained",
    )
    return parser.parse_args()


def discover(args: argparse.Namespace) -> list[SequencePair]:
    if args.input_root is not None:
        if args.vi_dir is not None or args.vi_root is not None:
            raise ValueError("--input-root cannot be combined with --vi-dir or --vi-root")
        sequences = discover_nested_sequences(args.input_root, args.ir_name, args.vi_name)
    elif args.ir_dir is not None:
        if args.vi_dir is None:
            raise ValueError("--vi-dir is required with --ir-dir")
        if args.vi_root is not None:
            raise ValueError("--vi-root cannot be combined with --ir-dir")
        sequences = [SequencePair(args.sequence_name, args.ir_dir, args.vi_dir)]
    else:
        if args.vi_root is None:
            raise ValueError("--vi-root is required with --ir-root")
        if args.vi_dir is not None:
            raise ValueError("--vi-dir cannot be combined with --ir-root")
        sequences = discover_paired_roots(args.ir_root, args.vi_root)

    if args.sequence:
        requested = set(args.sequence)
        found = {sequence.name for sequence in sequences}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested sequences were not found: {missing}")
        sequences = [sequence for sequence in sequences if sequence.name in requested]
    return sequences


def main() -> None:
    args = parse_args()
    torch.manual_seed(3047)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(3047)
        torch.backends.cudnn.benchmark = True

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    protocol = config["protocol"]
    if protocol != {
        "window_size": 3,
        "temporal_padding": "replicate",
        "spatial_padding": "reflect_bottom_right_to_multiple_of_4",
        "output_frame": "center",
        "output_scaling": "per_frame_minmax",
        "precision": "float32",
    }:
        raise ValueError("Config protocol differs from the released final-weight protocol")

    sequences = discover(args)
    sequence_frames = {
        sequence.name: pair_frames(sequence.infrared_dir, sequence.visible_dir)
        for sequence in sequences
    }
    input_manifest = [
        {
            "name": sequence.name,
            "frames": len(sequence_frames[sequence.name]),
            "pairing_sha256": sequence_fingerprint(sequence_frames[sequence.name]),
        }
        for sequence in sequences
    ]

    weights_hash = sha256_file(args.weights)
    config_hash = sha256_file(args.config)
    signature_data = {
        "package_version": __version__,
        "weights_sha256": weights_hash,
        "config_sha256": config_hash,
        "protocol": protocol,
        "input_manifest": input_manifest,
    }
    run_signature = hashlib.sha256(
        json.dumps(signature_data, sort_keys=True).encode("utf-8")
    ).hexdigest()

    output_root = args.output_dir.resolve()
    partial_path = output_root / "run_manifest.partial.json"
    final_path = output_root / "run_manifest.json"
    incomplete_path = output_root / ".incomplete"

    completed: list[dict[str, Any]] = []
    if output_root.exists() and any(output_root.iterdir()):
        if not args.resume:
            raise FileExistsError(
                f"Output directory is not empty: {output_root}. Use a new directory or --resume."
            )
        if final_path.is_file():
            existing = json.loads(final_path.read_text(encoding="utf-8"))
            if existing.get("run_signature") == run_signature:
                print(f"Run is already complete: {output_root}")
                return
            raise ValueError("Existing completed output was produced by a different protocol or checkpoint")
        if not partial_path.is_file():
            raise ValueError("Cannot resume: matching run_manifest.partial.json is absent")
        existing = json.loads(partial_path.read_text(encoding="utf-8"))
        if existing.get("run_signature") != run_signature:
            raise ValueError("Cannot resume: protocol or checkpoint fingerprint differs")
        completed = list(existing.get("completed_sequences", []))
    else:
        output_root.mkdir(parents=True, exist_ok=True)

    incomplete_path.write_text(
        "This output is incomplete until run_manifest.json exists.\n", encoding="utf-8"
    )
    manifest: dict[str, Any] = {
        **signature_data,
        "run_signature": run_signature,
        "status": "incomplete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(args.device),
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "opencv": cv2.__version__,
        },
        "completed_sequences": completed,
    }
    atomic_json(partial_path, manifest)

    completed_names = {item["name"] for item in completed}
    engine = FTPFusionEngine(config["model"], args.weights, args.device)
    for sequence in sequences:
        frames = sequence_frames[sequence.name]
        output_dir = output_root / sequence.name
        expected_names = {frame.name for frame in frames}
        if output_dir.exists():
            existing_names = {
                entry.name for entry in output_dir.iterdir() if entry.is_file() and not entry.is_symlink()
            }
            unexpected = existing_names - expected_names
            if unexpected:
                raise ValueError(
                    f"Unexpected files in existing sequence output '{sequence.name}': "
                    f"{sorted(unexpected)[:10]}"
                )
        output_dir.mkdir(parents=True, exist_ok=True)

        if sequence.name in completed_names:
            missing = [frame.name for frame in frames if not (output_dir / frame.name).is_file()]
            if missing:
                raise ValueError(
                    f"Manifest marks '{sequence.name}' complete but outputs are missing: {missing[:10]}"
                )
            print(f"[skip] {sequence.name}: already complete ({len(frames)} frames)")
            continue

        print(f"[run] {sequence.name}: {len(frames)} frames")
        written = engine.run_sequence(
            frames,
            output_dir,
            window_size=protocol["window_size"],
            skip_existing=args.resume,
        )
        completed.append({"name": sequence.name, "frames": len(frames), "written_this_run": written})
        completed_names.add(sequence.name)
        manifest["completed_sequences"] = completed
        atomic_json(partial_path, manifest)

    manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 3)
    atomic_json(final_path, manifest)
    partial_path.unlink()
    incomplete_path.unlink()
    print(f"Complete: {sum(item['frames'] for item in completed)} frames -> {output_root}")


if __name__ == "__main__":
    main()
