<h1 align="center">FTPFusion</h1>

<p align="center"><strong>Frequency-Aware Infrared and Visible Video Fusion with Temporal Perturbation</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.01900">📄 Paper</a> &nbsp;·&nbsp;
  <a href="#video-comparisons">🎬 Video comparisons</a> &nbsp;·&nbsp;
  <a href="#method">🧩 Method</a> &nbsp;·&nbsp;
  <a href="assets/figures/graphical-abstract.png">Graphical abstract</a> &nbsp;·&nbsp;
  <a href="#quick-start">🚀 Quick start</a> &nbsp;·&nbsp;
  <a href="weights/FTPFusion_base.pth">Weights</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## Video comparisons

### Fusion under degraded inputs

<table>
  <thead><tr><th width="33.33%">M3SVD</th><th width="33.33%">HDO</th><th width="33.33%">VTMOT</th></tr></thead>
  <tbody><tr>
    <td align="center"><a href="https://github.com/ixilai/FTPFusion/blob/media/assets/videos/m3svd-degraded.mp4"><img src="https://raw.githubusercontent.com/ixilai/FTPFusion/media/assets/previews/m3svd-degraded.webp" width="100%" alt="M3SVD: full infrared and visible frames above six close-ups of the tree above the steps."><br>▶ 0113_1720</a></td>
    <td align="center"><a href="https://github.com/ixilai/FTPFusion/blob/media/assets/videos/hdo-degraded.mp4"><img src="https://raw.githubusercontent.com/ixilai/FTPFusion/media/assets/previews/hdo-degraded.webp" width="100%" alt="HDO: full infrared and visible frames above six close-ups of the waterside lamp post."><br>▶ Sequence d</a></td>
    <td align="center"><a href="https://github.com/ixilai/FTPFusion/blob/media/assets/videos/vtmot-degraded.mp4"><img src="https://raw.githubusercontent.com/ixilai/FTPFusion/media/assets/previews/vtmot-degraded.webp" width="100%" alt="VTMOT: full infrared and visible frames above six close-ups of the marked plaza detail."><br>▶ photo-0310-36</a></td>
  </tr></tbody>
</table>

The top row shows the full infrared and visible input frames. The red boxes mark the region enlarged below for all six methods. Select a scene to see the full fusion results.

### Brightness changes on M3SVD

<table>
  <thead><tr><th width="50%">Alternating visible exposure · 0.8× / 1.2×</th><th width="50%">Low-frequency flicker · 10×</th></tr></thead>
  <tbody><tr>
    <td align="center"><a href="https://github.com/ixilai/FTPFusion/blob/media/assets/videos/m3svd-exposure-gallery.mp4"><img src="https://raw.githubusercontent.com/ixilai/FTPFusion/media/assets/previews/m3svd-exposure-gallery.webp" width="100%" alt="Alternating visible exposure on M3SVD: infrared and visible inputs and seven fusion methods, including SDMFusion, with frame brightness traces."><br>▶ Full video</a></td>
    <td align="center"><a href="https://github.com/ixilai/FTPFusion/blob/media/assets/videos/m3svd-low-frequency-gallery.mp4"><img src="https://raw.githubusercontent.com/ixilai/FTPFusion/media/assets/previews/m3svd-low-frequency-gallery.webp" width="100%" alt="Low-frequency flicker on M3SVD: infrared and visible inputs and seven fusion methods, including SDMFusion, with relative brightness traces."><br>▶ Full video</a></td>
  </tr></tbody>
</table>

Left: mean frame brightness. Right: brightness relative to each stream’s clip mean; the dashed line repeats the visible input. The dot marks the current frame.

[Browse all video files ↗](https://github.com/ixilai/FTPFusion/tree/media/assets/videos/)

## Method

A small displacement can move a sharp edge away from its previous pixels while leaving a broad region of intensity largely unchanged. FTPFusion therefore gives the two frequency bands different temporal roles:

- **Low frequency:** controlled temporal shifts during training and a shared infrared–visible context help stabilize coarse structure over time.
- **High frequency:** local 3D filters process every location. Bidirectional cross-modal attention operates **within each selected spatial block** across frames, concentrating the interaction on informative detail.

The decoder recombines both branches. During training, an offset-aware loss uses motion supported by the source frames to supervise temporal changes in the fused result.

<table>
  <thead><tr><th width="40%">Graphical abstract</th><th width="60%">Model architecture</th></tr></thead>
  <tbody><tr>
    <td width="40%" align="center" valign="middle"><a href="assets/figures/graphical-abstract.png"><img src="assets/figures/graphical-abstract.png" width="100%" alt="FTPFusion graphical abstract: temporal consistency, spatial contrast and frequency-selective temporal modeling."></a></td>
    <td width="60%" align="center" valign="middle"><a href="assets/figures/architecture.png"><img src="assets/figures/architecture.png" width="100%" alt="FTPFusion architecture: multiscale infrared and visible encoders, dual-branch frequency-aware fusion and temporal refinement."></a></td>
  </tr></tbody>
</table>

## Quick start

Run from the project root with Python 3.9+ and PyTorch. The [final checkpoint](weights/FTPFusion_base.pth) is included; no download or training is needed. For GPU inference, install a CUDA-enabled PyTorch build.

```bash
python -m pip install -r requirements.txt
python inference.py --ir-dir data/infrared --vi-dir data/visible --output-dir outputs/demo
```

Put aligned frames in the two input folders with matching filename stems. The runner sorts them in natural order, uses a three-frame window and writes one fused center frame per input pair to `outputs/demo/sequence/`. It selects CUDA when available; add `--device cpu` to use the CPU.

<details>
<summary><strong>Multiple sequences, resuming and checking results</strong></summary>

For `data/SEQUENCE/{infrared,visible}/`, run:

```bash
python inference.py --input-root data --output-dir outputs/nested
```

For separate modality roots containing matching sequence subfolders, run:

```bash
python inference.py --ir-root data/infrared --vi-root data/visible --output-dir outputs/paired
```

Use a new output directory for each run. To resume an interrupted run, repeat its command with `--resume`. The output manifest records the sequence names and frame counts, not absolute input paths.

To check the installation or compare the decoded pixels of two result folders:

```bash
python tools/check_install.py --forward --device cpu
python tools/compare_image_dirs.py outputs/reference/sequence outputs/demo/sequence
```

</details>

## Training

Each stream below contains matching `SEQUENCE/FRAME.png` files. The clean infrared and visible frames provide supervision; no fused ground truth is required.

```text
TRAIN_ROOT/
├── clean/                 # source references
│   ├── infrared/
│   └── visible/
└── input/                 # network inputs
    ├── infrared/
    └── visible/
```

If you already have paired training inputs, skip the preparation command. Otherwise, it perturbs one modality per sequence by default and writes into an empty destination.

```bash
python tools/prepare_training_inputs.py --input_root TRAIN_ROOT/clean --output_root TRAIN_ROOT/input
python train.py --data TRAIN_ROOT --output runs/base --device cuda
```

The [training configuration](configs/train.yaml) uses seven-frame clips. The paper schedule trains with 128 × 128 crops and global batch 8 for epochs 1–21, then 256 × 256 crops and global batch 2 for epochs 22–30. Use `--schedule fixed` for the archived fixed-128 recipe. `--data-parallel` splits the global batch across visible GPUs.

<details>
<summary><strong>Resume, fine-tune or evaluate your checkpoint</strong></summary>

- **Resume:** repeat the training command with `--resume` and the same configuration.
- **Fine-tune:** use a new output directory and add `--init-weights weights/FTPFusion_base.pth`.
- **Evaluate:** pass `--weights runs/base/model.pth` to `inference.py`. The separate `training_state.pth` is for resuming training.

</details>

## Citation

If you use FTPFusion in your research, please cite our [arXiv paper](https://arxiv.org/abs/2604.01900):

```bibtex
@misc{li2026ftpfusionfrequencyawareinfraredvisible,
  title         = {{FTPFusion}: Frequency-Aware Infrared and Visible Video Fusion with Temporal Perturbation},
  author        = {Xilai Li and Chusheng Fang and Xiaosong Li},
  year          = {2026},
  eprint        = {2604.01900},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2604.01900}
}
```
