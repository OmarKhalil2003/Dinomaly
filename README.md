<div align="center">
  <img src="demo_outputs/local_dinomaly_heatmaps.png" alt="Dinomaly Local Defect Heatmaps" width="85%" />
</div>

<h1 align="center">Dinomaly: Multi-Class Unsupervised Anomaly Detection</h1>

<p align="center">
  <strong>CS715 — Image Analysis & Pattern Recognition</strong> · Course Project<br/>
  <strong>Team:</strong> Omar Khalil · Ahmed Sameh · Sally Osama
</p>

<p align="center">
  A local PyTorch study and reproduction of the <strong>CVPR 2025</strong> paper,
  <a href="https://arxiv.org/abs/2405.14325"><em>Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection</em></a>
  by <strong>Guo et al.</strong>
</p>

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [How Dinomaly Works ("Less Is More")](#how-dinomaly-works-less-is-more)
3. [Project Deliverables](#project-deliverables)
4. [Quick Start (Local GTX 1660 Ti)](#quick-start-local-gtx-1660-ti)
5. [Local Execution Results](#local-execution-results)
6. [Paper Benchmark Results (CVPR 2025)](#paper-benchmark-results-cvpr-2025)
7. [Acknowledgements](#acknowledgements)

---

## Project Overview

In industrial inspection, collecting and labeling every possible defect (scratches, cracks, dents, missing parts) is impractical. **Unsupervised Anomaly Detection (UAD)** solves this by training **only on normal, defect-free images** and flagging any region that the model fails to reconstruct normally.

Instead of training 15 separate models for 15 product categories, **Dinomaly** trains **one single unified model** across all classes simultaneously—matching or outperforming specialist single-class models.

---

## How Dinomaly Works ("Less Is More")

Dinomaly uses a pure Vision Transformer architecture (only Attentions and MLPs) built around four simple components that prevent *"identity mapping"* (copying defects straight through):

1. **Frozen Foundation Encoder (`DINOv2-Register`):** Pretrained on 142M images; kept frozen (`torch.no_grad()`) to extract universal visual features from intermediate layers (`2..9`).
2. **Noisy Bottleneck (`Dropout = 0.2`):** A 2-layer MLP (`bMlp`) with standard Dropout randomly masks 20% of features, forcing the decoder to restore normal patterns rather than copy anomalies.
3. **Unfocused Linear Attention (`LinearAttention2`):** Replaces Softmax Attention ($O(N^2 d)$) with Softmax-free Linear Attention ($O(N d^2)$), spreading attention globally so the decoder cannot hyper-focus on copying a defective patch.
4. **Loose Reconstruction & Hard-Mining Loss:** Groups encoder/decoder layers into low-level and high-level semantic groups and uses hard-mining cosine distance (`global_cosine_hm_percent`), shrinking gradients by `0.1x` on the easiest patches.

---

## Project Deliverables

| Deliverable | Description |
|---|---|
| `local_demo.py` | End-to-end local PyTorch script (3-class unified dataset, normal-only training, AUROC evaluation, heatmap visualization) |
| `models/uad.py` & `models/vision_transformer.py` | Core `ViTill` encoder–bottleneck–decoder architecture with `LinearAttention2` and `bMlp` |
| `dinomaly_mvtec_uni.py`, `dinomaly_visa_uni.py`, `dinomaly_realiad_uni.py` | Official multi-class benchmark training scripts |
| `demo_outputs/local_dinomaly_heatmaps.png` | Real defect localization heatmaps generated on our local GPU |
| `Dinomaly_Presentation.pptx` / `.pdf` | 20-slide beginner-friendly course presentation |
| `Dinomaly_CVPR_2025_paper.pdf` | Reference CVPR 2025 paper (`arXiv:2405.14325`) |

---

## Quick Start (Local GTX 1660 Ti)

### 1. Clone the Repository
```bash
git clone https://github.com/OmarKhalil2003/Dinomaly.git
cd Dinomaly
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
pip install scikit-image matplotlib
```

### 3. Run the Local Multi-Class Demo
`local_demo.py` automatically downloads `dinov2_vits14_reg` weights (~84 MB), trains Dinomaly on normal images across 3 classes (`metal_plate`, `wood_tile`, `grid_mesh`), evaluates Image & Pixel AUROC, and saves heatmaps to `demo_outputs/local_dinomaly_heatmaps.png`:
```bash
python local_demo.py
```

---

## Local Execution Results

Verified locally on **NVIDIA GeForce GTX 1660 Ti (6 GB VRAM)** using `DINOv2-Reg-Small` (`37.44M` total params, `15.38M` trainable, `392x392` resolution, `batch_size=4`, `8` epochs):

| Metric | Measured Result |
|---|---|
| **Training Time** | `20.01 seconds` |
| **Peak GPU VRAM** | `1,336.5 MB` (~1.34 GB / 6 GB) |
| **Inference Speed** | `37.1 ms / image` (~27 FPS) |
| **Image-Level AUROC** | **100.00%** |
| **Pixel-Level AUROC** | **99.49%** |

---

## Paper Benchmark Results (CVPR 2025)

Unified Multi-Class UAD performance reported in **Table 1** of Guo et al. (CVPR 2025):

| Benchmark | Classes | Image AUROC | Pixel AUROC |
|---|---|---|---|
| **MVTec-AD** | 15 | **99.6%** | **98.4%** |
| **VisA** | 12 | **98.7%** | **98.7%** |
| **Real-IAD** | 30 | **89.3%** | **98.8%** |

---

## Acknowledgements

This course project is based on the official implementation of [**Dinomaly (CVPR 2025)**](https://github.com/guojiajeremy/Dinomaly) by Jia Guo, Shuai Lu, and Weihang Zhang, under the Apache-2.0 License.
