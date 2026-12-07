"""Train the released FTPFusion network on paired infrared and visible sequences."""
import argparse
import math
import os
from pathlib import Path
import random

import cv2
import torch
from torch.utils.data import DataLoader
import yaml

from ftpfusion.model import FTPFusion
from ftpfusion.training_data import TrainingClips
from ftpfusion.training_losses import Fusion_loss, TemporalConsistency_loss

ROOT = Path(__file__).resolve().parent


def step_lr(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * step / cfg["warmup_steps"]
    t = step - 1
    if t > cfg["cosine_period"]:
        raise ValueError("Training exceeds the configured single cosine period")
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (
        1 + math.cos(math.pi * t / cfg["cosine_period"])
    )


def atomic_save(obj, path):
    partial = path.with_suffix(path.suffix + ".partial")
    torch.save(obj, partial)
    os.replace(partial, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", type=Path, default=ROOT / "configs/train.yaml")
    p.add_argument("--schedule", choices=["paper", "fixed"], default="paper")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--data-parallel",
        action="store_true",
        help="Use the visible CUDA devices; batch sizes remain global",
    )
    start = p.add_mutually_exclusive_group()
    start.add_argument("--init-weights", type=Path, help="Initialize parameters only")
    start.add_argument(
        "--resume", action="store_true", help="Continue the training state in --output"
    )
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--max-steps", type=int, help="Stop after this many total optimizer steps")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    arch = yaml.safe_load((ROOT / "configs/base.yaml").read_text())["model"]
    stages = cfg["schedules"][args.schedule]
    if args.save_every <= 0 or (args.max_steps is not None and args.max_steps < 1):
        p.error("Step counts must be positive")
    if (
        not stages
        or stages[0]["start_epoch"] != 1
        or any(a["start_epoch"] >= b["start_epoch"] for a, b in zip(stages, stages[1:]))
        or any(s["batch"] <= 0 for s in stages)
        or cfg["epochs"] < 1
    ):
        p.error("Invalid training schedule")
    device = torch.device(args.device)
    if args.data_parallel and (device.type != "cuda" or device.index not in (None, 0)):
        p.error("--data-parallel uses --device cuda and the visible GPU list")
    if args.output.resolve().is_relative_to(args.data.resolve()):
        p.error("Keep training output outside the dataset")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        p.error("Output directory is not empty; choose a new one or use --resume")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    ds = TrainingClips(args.data, cfg["frames"], cfg["seed"])
    net = FTPFusion(**arch).to(device).train()
    if args.init_weights:
        net.load_state_dict(
            torch.load(args.init_weights, map_location="cpu", weights_only=True)["params"],
            strict=True,
        )
    model = torch.nn.DataParallel(net) if args.data_parallel else net
    fus = Fusion_loss().to(device)
    temporal = TemporalConsistency_loss(**cfg["temporal"]).to(device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
        weight_decay=cfg["weight_decay"],
    )
    signature = dict(
        config=cfg,
        architecture=arch,
        schedule=args.schedule,
        index=ds.index_digest,
        device_type=device.type,
        replicas=len(model.device_ids) if args.data_parallel else 1,
    )
    state_path = args.output / "training_state.pth"
    step, epoch, cursor = 0, 1, 0
    if args.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            p.error(
                "Training configuration, device layout or dataset index differs from the saved run"
            )
        net.load_state_dict(state["params"], strict=True)
        opt.load_state_dict(state["optimizer"])
        step, epoch, cursor = state["step"], state["epoch"], state["cursor"]
        torch.set_rng_state(state["cpu_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda":
            for dev, rng_state in zip(
                model.device_ids if args.data_parallel else [device], state["cuda_rng"]
            ):
                torch.cuda.set_rng_state(rng_state, dev)
        del state

    def save(next_epoch, next_cursor):
        weights = net.state_dict()
        atomic_save({"params": weights}, args.output / "model.pth")
        atomic_save(
            dict(
                params=weights,
                optimizer=opt.state_dict(),
                step=step,
                epoch=next_epoch,
                cursor=next_cursor,
                signature=signature,
                cpu_rng=torch.get_rng_state(),
                python_rng=random.getstate(),
                cuda_rng=[
                    torch.cuda.get_rng_state(d)
                    for d in (model.device_ids if args.data_parallel else [device])
                ]
                if device.type == "cuda"
                else [],
            ),
            state_path,
        )

    if args.max_steps is not None and step >= args.max_steps:
        return
    while epoch <= cfg["epochs"]:
        stage = next(s for s in reversed(stages) if s["start_epoch"] <= epoch)
        ds.set_epoch(epoch, stage["crop"])
        batch = stage["batch"]
        usable = (len(ds) // batch) * batch
        if not usable:
            p.error(
                "Not enough training centers for one complete batch; check the data or batch size"
            )
        g = torch.Generator().manual_seed(cfg["seed"] + epoch)
        order = torch.randperm(len(ds), generator=g).tolist()[cursor:usable]
        loader = DataLoader(
            ds,
            batch_size=batch,
            sampler=order,
            num_workers=0,
            drop_last=True,
            generator=torch.Generator().manual_seed(epoch),
        )
        for ir, vi, ir_ref, vi_ref in loader:
            ir, vi, ir_ref, vi_ref = (x.to(device) for x in (ir, vi, ir_ref, vi_ref))
            step += 1
            for group in opt.param_groups:
                group["lr"] = step_lr(step, cfg)
            opt.zero_grad(set_to_none=True)
            out = model(ir, vi)["fusion"]
            spatial = fus(out.flatten(0, 1), ir_ref.flatten(0, 1), vi_ref.flatten(0, 1))[
                "loss_fusion"
            ]
            time = temporal(out, vi_ref, ir_ref)
            loss = spatial + cfg["temporal_weight"] * time
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
            cursor += batch
            stop = args.max_steps is not None and step >= args.max_steps
            if step == 1 or step % 100 == 0 or stop:
                print(
                    f"epoch={epoch} step={step} spatial={spatial.item():.6f} temporal={time.item():.6f}",
                    flush=True,
                )
            if stop or cursor == usable or step % args.save_every == 0:
                save(epoch + 1 if cursor == usable else epoch, 0 if cursor == usable else cursor)
            if stop:
                return
        epoch += 1
        cursor = 0


if __name__ == "__main__":
    main()
