# Lightweight Super-Resolution for Edge/Laptop Deployment

CSE 681 -- Advanced Digital Image and Video Processing (catalog entry C16), Milestone 3

Author: Abdelhakeem Osama Abdelrahman (2600322)

A small PyTorch pipeline that trains and benchmarks lightweight x2/x4 single-image super-resolution (SR) models, measuring PSNR/SSIM against parameters, GMACs and CPU latency.

## Models

| Name | Description |
|---|---|
| bicubic | Non-learning baseline |
| fsrcnn | FSRCNN baseline (d=56, s=12, m=4), RGB input |
| espcn | ESPCN baseline |
| efficient2 | **EfficientSR2 (ours, final)**: 40 channels, 5 depthwise-separable residual blocks, depthwise 5x5, PixelShuffle, global bicubic skip |
| efficient | EfficientSR from Milestone 2 (C48B6, depthwise 3x3), kept for reference |

## 1. Setup

Python 3.10+ is required.

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux/macOS use `source .venv/bin/activate`. A CUDA GPU is optional for training; the CPU benchmark always runs on the CPU.

## 2. Data

Datasets are not included. Create this layout next to the script:

```
sr_data/
  train/       DIV2K training HR images (800 images)
  val/         DIV2K validation HR images (first 50 used)
  test_sets/
    Set5/  Set14/  BSD100/  Urban100/  Manga109/
```

- DIV2K: https://data.vision.ee.ethz.ch/cvl/DIV2K/ (academic research use)
- Test sets: see the [BasicSR dataset guide](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md)
- Manga109 is for academic use only and must not be redistributed.

LR images are generated on the fly by PIL bicubic downscaling.

## 3. Usage

Train:

```
python initial.py train --model fsrcnn --scale 2 --epochs 70 --batch-size 8 --val-limit 50
python initial.py train --model espcn --scale 2 --epochs 70 --batch-size 8 --val-limit 50
python initial.py train --model efficient2 --scale 2 --channels 40 --blocks 5 --epochs 75 --batch-size 8 --val-limit 50
```

Use `--scale 4` for the x4 models, with 70 epochs for all of them.

Benchmark:

```
python initial.py benchmark --scale 2 --ckpts ckpt_fsrcnn_x2_bs8_e70.pth ckpt_espcn_x2_bs8_e70.pth ckpt_efficient2_c40b5_x2_bs8_e75.pth
python initial.py benchmark --scale 4 --ckpts ckpt_fsrcnn_x4.pth ckpt_espcn_x4_bs8_e70.pth ckpt_efficient2_c40b5_x4.pth
```

Enlarge an image:

```
python initial.py predict --ckpt ckpt_efficient2_c40b5_x2_bs8_e75.pth --image my_lr_image.png
```

## 4. Evaluation protocol

- PSNR/SSIM on the Y channel (ITU-R BT.601), 8-bit rounded, border of `scale` pixels shaved. Averages are unweighted means over the five test sets.
- GMACs: learned conv / transposed-conv layers for a 1280x720 output; the bicubic skip is not counted.
- CPU latency: median end-to-end time after warm-up, 4 threads.
- Training: L1 loss, Adam (lr 1e-3, halved every floor(E/3) epochs), 96x96 HR patches, flips and rotations, seed 0, batch size 8, 70 epochs (75 for EfficientSR2 x2).

## 5. Results (Milestone 3)

CPU timing: Lenovo Legion 5, Intel Core i5-11400H, 4 threads.

**x2**

| Method | Avg. PSNR | Avg. SSIM | Params | GMACs | CPU (ms) |
|---|---|---|---|---|---|
| Bicubic | 30.52 | 0.8883 | 0 | 0.000 | 14 |
| FSRCNN | 33.16 | 0.9231 | 24,683 | 5.607 | 170 |
| ESPCN | 33.12 | 0.9220 | 26,796 | 6.149 | 72 |
| **EfficientSR2** | **33.93** | **0.9293** | 27,252 | 6.083 | 337 |

**x4**

| Method | Avg. PSNR | Avg. SSIM | Params | GMACs | CPU (ms) |
|---|---|---|---|---|---|
| Bicubic | 25.84 | 0.7293 | 0 | 0.000 | 15 |
| FSRCNN | 27.19 | 0.7776 | 24,683 | 1.402 | 36 |
| ESPCN | 27.31 | 0.7803 | 37,200 | 2.134 | 20 |
| **EfficientSR2** | **27.91** | **0.7968** | 40,248 | 2.267 | 93 |

EfficientSR2 gives the best quality at both scales, but ESPCN is much faster on CPU. All models are within the project budget (<= 100,000 parameters, <= 10 GMACs). Compare results only within this protocol.

## 6. Repository contents

- `initial.py` -- data pipeline, models, metrics, train / benchmark / predict
- `requirements.txt` -- Python dependencies
- `ckpt_*.pth` -- final Milestone 3 checkpoints
- `results_x2.*`, `results_x4.*` -- benchmark outputs
- `comparison_x2.png`, `comparison_x4.png` -- qualitative comparisons
- `report/` -- LaTeX sources of the milestone reports

## 7. AI-use disclosure

AI assistance (ChatGPT and Claude) was used for report and README drafting, clarification of technical concepts, and code debugging. The experiments, results and final content were reviewed against the project outputs.