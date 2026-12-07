import argparse
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_image_files(folder: Path) -> List[Path]:
    if any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError(f"Unexpected symbolic link in {folder.name}")
    files = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS]
    files.sort(key=lambda x: x.name)
    return files


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(img, 0.0, 1.0)
    img_u8 = (img * 255.0 + 0.5).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def gaussian_low_high(x: np.ndarray, ksize: int = 9, sigma: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    x: [T, H, W, C], float32 in [0,1]
    returns:
        low:  [T, H, W, C]
        high: [T, H, W, C]
    """
    low = []
    for t in range(x.shape[0]):
        frame = x[t]
        blur = cv2.GaussianBlur(frame, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
        low.append(blur)
    low = np.stack(low, axis=0)
    high = x - low
    return low, high


def temporal_shift_pad(x: np.ndarray, shift: int = 1, direction: str = "backward") -> np.ndarray:
    """
    x: [T, H, W, C]
    non-circular shift with boundary replication
    """
    t = x.shape[0]
    shift = min(max(0, shift), t - 1)
    if shift == 0:
        return x.copy()

    if direction == "backward":
        pad = np.repeat(x[:1], shift, axis=0)
        return np.concatenate([pad, x[:-shift]], axis=0)
    elif direction == "forward":
        pad = np.repeat(x[-1:], shift, axis=0)
        return np.concatenate([x[shift:], pad], axis=0)
    else:
        raise ValueError(f"Unsupported direction: {direction}")


def build_slow_drift(t: int, scale_range: float, bias_range: float, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """
    returns:
        scale: [T,1,1,1]
        bias:  [T,1,1,1]
    """
    s0 = 1.0 + rng.uniform(-scale_range, scale_range)
    s1 = 1.0 + rng.uniform(-scale_range, scale_range)
    b0 = rng.uniform(-bias_range, bias_range)
    b1 = rng.uniform(-bias_range, bias_range)

    scale = np.linspace(s0, s1, t, dtype=np.float32).reshape(t, 1, 1, 1)
    bias = np.linspace(b0, b1, t, dtype=np.float32).reshape(t, 1, 1, 1)
    return scale, bias


def build_flicker(t: int, scale_jitter: float, bias_jitter: float, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """
    returns:
        scale: [T,1,1,1]
        bias:  [T,1,1,1]
    """
    scale = np.array(
        [1.0 + rng.uniform(-scale_jitter, scale_jitter) for _ in range(t)],
        dtype=np.float32,
    ).reshape(t, 1, 1, 1)
    bias = np.array(
        [rng.uniform(-bias_jitter, bias_jitter) for _ in range(t)],
        dtype=np.float32,
    ).reshape(t, 1, 1, 1)
    return scale, bias


def apply_small_translation(video: np.ndarray, max_shift_px: int, rng: random.Random) -> np.ndarray:
    """
    video: [T,H,W,C]
    apply tiny frame-wise translation
    """
    if max_shift_px <= 0:
        return video

    t, h, w, c = video.shape
    out = np.empty_like(video)
    for i in range(t):
        dx = rng.randint(-max_shift_px, max_shift_px)
        dy = rng.randint(-max_shift_px, max_shift_px)
        mat = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        out[i] = cv2.warpAffine(
            video[i],
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def preserve_temporal_mean(x_ref: np.ndarray, x_deg: np.ndarray) -> np.ndarray:
    """
    keep temporal mean close to original low-frequency base
    x_ref, x_deg: [T,H,W,C]
    """
    mean_ref = x_ref.mean(axis=0, keepdims=True)
    mean_deg = x_deg.mean(axis=0, keepdims=True)
    return x_deg - mean_deg + mean_ref


def degrade_low_frequency_video(
    video: np.ndarray,
    rng: random.Random,
    lowpass_ksize: int = 9,
    lowpass_sigma: float = 2.0,
    shift_prob: float = 0.8,
    shift_weight: float = 0.20,
    symmetric_shift: bool = True,
    drift_prob: float = 0.7,
    drift_scale_range: float = 0.03,
    drift_bias_range: float = 0.02,
    flicker_prob: float = 0.5,
    flicker_scale_jitter: float = 0.015,
    flicker_bias_jitter: float = 0.008,
    spatial_jitter_prob: float = 0.3,
    spatial_jitter_px: int = 1,
    preserve_mean: bool = True,
) -> np.ndarray:
    """
    video: [T,H,W,C], float32 in [0,1]
    only degrade low-frequency component, then reconstruct
    """
    t = video.shape[0]
    if t <= 1:
        return video.copy()

    low, high = gaussian_low_high(video, ksize=lowpass_ksize, sigma=lowpass_sigma)
    low_ref = low.copy()

    # 1) non-circular temporal shift on low-frequency
    if rng.random() < shift_prob:
        shift = 1  # for short clips like T=3, keep it mild
        low_prev = temporal_shift_pad(low, shift=shift, direction="backward")
        if symmetric_shift:
            low_next = temporal_shift_pad(low, shift=shift, direction="forward")
            low_shift = 0.5 * (low_prev + low_next)
        else:
            low_shift = low_prev
        low = (1.0 - shift_weight) * low + shift_weight * low_shift

    # 2) slow drift
    if rng.random() < drift_prob:
        scale, bias = build_slow_drift(t, drift_scale_range, drift_bias_range, rng)
        low = low * scale + bias

    # 3) flicker
    if rng.random() < flicker_prob:
        scale, bias = build_flicker(t, flicker_scale_jitter, flicker_bias_jitter, rng)
        low = low * scale + bias

    # 4) tiny spatial jitter on low-frequency only
    if rng.random() < spatial_jitter_prob:
        low = apply_small_translation(low, spatial_jitter_px, rng)

    if preserve_mean:
        low = preserve_temporal_mean(low_ref, low)

    out = low + high
    return np.clip(out, 0.0, 1.0)


def match_sequences(ir_root: Path, vi_root: Path) -> List[Tuple[Path, Path]]:
    if any(p.is_symlink() for root in (ir_root, vi_root) for p in root.iterdir()):
        raise ValueError("Symbolic links are not accepted in the sequence list")
    ir_seqs = sorted([p for p in ir_root.iterdir() if p.is_dir()])
    vi_seqs = sorted([p for p in vi_root.iterdir() if p.is_dir()])

    vi_map = {p.name: p for p in vi_seqs}
    if {p.name for p in ir_seqs} != set(vi_map):
        raise ValueError("Infrared and visible sequence IDs differ")
    pairs = []
    for ir_seq in ir_seqs:
        if ir_seq.name in vi_map:
            pairs.append((ir_seq, vi_map[ir_seq.name]))
    return pairs


def paired_frames(ir_seq: Path, vi_seq: Path) -> List[Tuple[Path, Path]]:
    ir_files = list_image_files(ir_seq)
    vi_files = list_image_files(vi_seq)

    vi_map = {p.name: p for p in vi_files}
    if {p.name for p in ir_files} != set(vi_map):
        raise ValueError(f"Infrared and visible filenames differ in {ir_seq.name}")
    pairs = []
    for ir_f in ir_files:
        if ir_f.name in vi_map:
            pairs.append((ir_f, vi_map[ir_f.name]))

    if not pairs:
        raise RuntimeError(f"No matched frames between {ir_seq} and {vi_seq}")
    return pairs


def load_video_pair(ir_seq: Path, vi_seq: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    frame_pairs = paired_frames(ir_seq, vi_seq)
    ir_frames, vi_frames, names = [], [], []

    for ir_f, vi_f in frame_pairs:
        ir_img = read_image(ir_f)
        vi_img = read_image(vi_f)
        if ir_img.shape != vi_img.shape:
            raise RuntimeError(
                f"Shape mismatch in {ir_seq.name}: {ir_f.name} {ir_img.shape} vs {vi_f.name} {vi_img.shape}"
            )
        ir_frames.append(ir_img)
        vi_frames.append(vi_img)
        names.append(ir_f.name)

    ir_video = np.stack(ir_frames, axis=0)  # [T,H,W,C]
    vi_video = np.stack(vi_frames, axis=0)
    return ir_video, vi_video, names


def save_video(video: np.ndarray, out_dir: Path, frame_names: List[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(frame_names):
        write_image(out_dir / name, video[i])


def maybe_degrade_one_or_both(
    ir_video: np.ndarray,
    vi_video: np.ndarray,
    rng: random.Random,
    mode: str,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    mode:
        'infrared' : only degrade infrared
        'visible'  : only degrade visible
        'random1'  : randomly choose one modality
        'both'     : degrade both independently
    """
    ir_out = ir_video.copy()
    vi_out = vi_video.copy()

    if mode == "infrared":
        ir_out = degrade_low_frequency_video(ir_video, rng, **kwargs)
    elif mode == "visible":
        vi_out = degrade_low_frequency_video(vi_video, rng, **kwargs)
    elif mode == "random1":
        if rng.random() < 0.5:
            ir_out = degrade_low_frequency_video(ir_video, rng, **kwargs)
        else:
            vi_out = degrade_low_frequency_video(vi_video, rng, **kwargs)
    elif mode == "both":
        ir_out = degrade_low_frequency_video(ir_video, rng, **kwargs)
        vi_out = degrade_low_frequency_video(vi_video, rng, **kwargs)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return ir_out, vi_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=str, required=True, help="dataset root containing infrared/ and visible/")
    parser.add_argument("--output_root", type=str, required=True, help="output root")
    parser.add_argument("--mode", type=str, default="random1", choices=["infrared", "visible", "random1", "both"])

    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument("--lowpass_ksize", type=int, default=9)
    parser.add_argument("--lowpass_sigma", type=float, default=2.0)

    parser.add_argument("--shift_prob", type=float, default=0.7)
    parser.add_argument("--shift_weight", type=float, default=0.15)   # Big: 0.40; Med: 0.25; Small: 0.15
    parser.add_argument("--symmetric_shift", action="store_true")

    parser.add_argument("--drift_prob", type=float, default=1)
    parser.add_argument("--drift_scale_range", type=float, default=0.03)
    parser.add_argument("--drift_bias_range", type=float, default=0.02)

    parser.add_argument("--flicker_prob", type=float, default=1)
    parser.add_argument("--flicker_scale_jitter", type=float, default=0.015)
    parser.add_argument("--flicker_bias_jitter", type=float, default=0.008)

    parser.add_argument("--spatial_jitter_prob", type=float, default=0.3)
    parser.add_argument("--spatial_jitter_px", type=int, default=1)

    parser.add_argument("--no_preserve_mean", action="store_true")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    cv2.setNumThreads(1)
    ir_root = input_root / "infrared"
    vi_root = input_root / "visible"
    if output_root.resolve().is_relative_to(input_root.resolve()) or input_root.resolve().is_relative_to(output_root.resolve()):
        parser.error("Use separate, non-nested source and destination directories")
    if output_root.exists() and any(output_root.iterdir()):
        parser.error("Choose an empty output directory")

    out_ir_root = output_root / "infrared"
    out_vi_root = output_root / "visible"

    if not ir_root.exists() or not vi_root.exists():
        raise RuntimeError(f"Expected {ir_root} and {vi_root} to exist")

    seq_pairs = match_sequences(ir_root, vi_root)
    if not seq_pairs:
        raise RuntimeError("No matched sequences found")

    print(f"Found {len(seq_pairs)} matched sequences")

    output_root.mkdir(parents=True, exist_ok=True)
    marker = output_root / ".incomplete"
    marker.touch(exist_ok=False)

    for idx, (ir_seq, vi_seq) in enumerate(seq_pairs):
        seq_seed = args.seed + idx
        rng = random.Random(seq_seed)

        ir_video, vi_video, frame_names = load_video_pair(ir_seq, vi_seq)

        ir_deg, vi_deg = maybe_degrade_one_or_both(
            ir_video=ir_video,
            vi_video=vi_video,
            rng=rng,
            mode=args.mode,
            lowpass_ksize=args.lowpass_ksize,
            lowpass_sigma=args.lowpass_sigma,
            shift_prob=args.shift_prob,
            shift_weight=args.shift_weight,
            symmetric_shift=args.symmetric_shift,
            drift_prob=args.drift_prob,
            drift_scale_range=args.drift_scale_range,
            drift_bias_range=args.drift_bias_range,
            flicker_prob=args.flicker_prob,
            flicker_scale_jitter=args.flicker_scale_jitter,
            flicker_bias_jitter=args.flicker_bias_jitter,
            spatial_jitter_prob=args.spatial_jitter_prob,
            spatial_jitter_px=args.spatial_jitter_px,
            preserve_mean=not args.no_preserve_mean,
        )

        save_video(ir_deg, out_ir_root / ir_seq.name, frame_names)
        save_video(vi_deg, out_vi_root / vi_seq.name, frame_names)

        print(f"[{idx + 1}/{len(seq_pairs)}] processed {ir_seq.name}")

    marker.unlink()
    print("Done.")


if __name__ == "__main__":
    main()
