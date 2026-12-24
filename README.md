<div align="center">
  <img src="demo_outputs/local_dinomaly_heatmaps.png" alt="Dinomaly Local Defect Heatmaps" width="85%" />
</div>

<h1 align="center">Dinomaly: Multi-Class Unsupervised Anomaly Detection</h1>

<p align="center">
  <strong>CS715 — Image Analysis & Pattern Recognition</strong> · Course Project<br/>
  <strong>Team:</strong> Omar Khalil · Ahmed Sameh · Sally Osama · <strong>Supervisor:</strong> Dr. Ahmed Emran
</p>

<p align="center">
  A clean, self-contained PyTorch implementation and walkthrough of the <strong>CVPR 2025</strong> paper,
  <a href="https://arxiv.org/abs/2405.14325"><em>Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection</em></a>
  by <strong>Guo et al.</strong>
</p>

---

## Table of Contents
1. [The Big Picture (What Does This Project Do?)](#1-the-big-picture-what-does-this-project-do)
2. [Clean Folder Structure (What Each File Does & Why It's Here)](#2-clean-folder-structure-what-each-file-does--why-its-here)
3. [Step-by-Step Code Walkthrough (`local_demo.py`)](#3-step-by-step-code-walkthrough-local_demopy)
   - [Part 1: Data Generation (`make_texture`, `add_defect`, `MiniMultiClassDataset`)](#part-1-data-generation-make_texture-add_defect-minimulticlassdataset)
   - [Part 2: The Dinomaly Model (`build_dinomaly_model` & `models/`)](#part-2-the-dinomaly-model-build_dinomalymodel--models)
   - [Part 3: Unsupervised Training (`train_dinomaly`)](#part-3-unsupervised-training-train_dinomaly)
   - [Part 4: Evaluation — All 7 Paper Metrics (`evaluate_dinomaly`)](#part-4-evaluation--all-7-paper-metrics-evaluate_dinomaly)
   - [Part 5: Visualization (`save_heatmaps`)](#part-5-visualization-save_heatmaps)
4. [Quick Start & Verified Local Results](#4-quick-start--verified-local-results)
5. [Summary of Every Design Decision ("How & Why")](#5-summary-of-every-design-decision-how--why)

---

## 1. The Big Picture (What Does This Project Do?)

Imagine a factory inspecting products (metal plates, wood tiles, wire meshes) for defects like scratches, burn holes, or missing parts.

- **Why Unsupervised?** You can easily take thousands of photos of **good (normal)** products, but you can never collect every possible type of scratch or crack in advance. So Dinomaly trains **only on normal images**, learns what "normal" looks like, and flags anything unusual at test time.
- **Why Multi-Class (Unified)?** Old methods needed **15 separate AI models for 15 products**. Dinomaly uses **one single model** for all product classes at once.
- **The Core Trap ("Identity Mapping"):** If a model gets lazy and just copies every input pixel straight to the output, it copies the defect too—so the defect is missed! Dinomaly prevents this using **4 simple ("Less Is More") choices** inside a standard Vision Transformer.

---

## 2. Clean Folder Structure (What Each File Does & Why It's Here)

We simplified the repository by removing the multi-gigabyte dataset loaders (`dataset.py`, `prepare_data/`), 10 separate benchmark scripts (`dinomaly_*.py`, `recontrast_*.py`), and profiling helpers (`flops_profiler/`, `.idea/`), keeping **only** what powers our live pipeline and presentation:

| File / Folder | Role | Why It Is Kept |
|---|---|---|
| `local_demo.py` | Main 5-part runner script | Runs the full train → evaluate → heatmap pipeline in ~20s locally |
| `models/uad.py` | `ViTill` model wrapper | Connects Encoder → Bottleneck → Decoder and handles loose layer grouping |
| `models/vision_transformer.py` | `bMlp`, `LinearAttention2`, `VitBlock` | Implements the Dropout bottleneck and unfocused Linear Attention |
| `models/vit_encoder.py` | Backbone loader | Loads pretrained `dinov2reg_vit_small_14` weights into `backbones/weights/` |
| `dinov2/`, `dinov1/`, `beit/` | Vision Transformer definitions | Required by `models/vit_encoder.py` when initializing backbones |
| `optimizers/StableAdamW.py` | Optimizer | Paper's AdamW variant for stable Transformer training |
| `utils.py` | Loss & heatmap math | Provides `global_cosine_hm_percent`, `cal_anomaly_maps`, `f1_score_max` |
| `demo_outputs/` | Generated visuals | Stores `local_dinomaly_heatmaps.png` |
| `Dinomaly_Final_V2.pptx` & `.pdf` | Deliverables | Course presentation slides and CVPR 2025 reference paper |

---

## 3. Step-by-Step Code Walkthrough (`local_demo.py`)

`local_demo.py` is organized into **5 clean parts** that mirror the exact flow of the paper:

---

### Part 1: Data Generation (`make_texture`, `add_defect`, `MiniMultiClassDataset`)

- **How it works:**
  - `make_texture(kind, size=392)` builds a `392×392` RGB image using simple NumPy math + tiny Gaussian sensor noise (`rng.normal(0, 4)`):
    - **`metal_plate`:** Cool silver gray (`175`) with a horizontal sine wave (`12 * sin(xx * 0.08)`) for brushed-metal sheen.
    - **`wood_tile`:** Warm tan (`[grain+25, grain, grain-30]`) with curved sine waves (`sin(yy * 0.14 + 3 * sin(xx * 0.03))`) for wood grain.
    - **`grid_mesh`:** Light background (`210`) with repeating `4px` dark grid lines every `28` pixels (`(xx % 28 < 4) | (yy % 28 < 4)`).
  - `add_defect()` draws a random defect on test images **and** draws the exact same shape in white (`255`) on a black (`0`) Ground Truth mask:
    - Metal → dark scratch line (`RGB 45,45,50`)
    - Wood → dark circular burn hole (`r = 22..33 px`)
    - Grid → flat gray square (`60×60 px`) erasing the mesh
  - `MiniMultiClassDataset`:
    - **Train (`36` images):** 12 normal images per class (`0` defects).
    - **Test (`24` images):** 4 normal + 4 defective images per class, generated with a fresh random `run_offset` every time you run the script.

- **Why this decision?**
  - **Why `392×392`?** It is Dinomaly's exact paper resolution (`28 × 28 = 784` patches of `14×14` pixels).
  - **Why procedural textures instead of downloading MVTec-AD?** Real MVTec-AD is ~5 GB and takes 10,000 iterations (~30+ min on a laptop GPU). Procedural textures let us train and test the **exact** Dinomaly architecture live in **20 seconds** with zero external data downloads.
  - **Why random `run_offset` on test?** So every live run generates brand-new defect positions and tests generalization rather than showing the same fixed image.

---

### Part 2: The Dinomaly Model (`build_dinomaly_model` & `models/`)

```python
encoder = vit_encoder.load("dinov2reg_vit_small_14")
bottleneck = nn.ModuleList([bMlp(384, 384 * 4, 384, drop=0.2)])
decoder = nn.ModuleList([VitBlock(dim=384, num_heads=6, attn=LinearAttention2) for _ in range(8)])
model = ViTill(
    encoder=encoder, bottleneck=bottleneck, decoder=decoder,
    target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
    fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
    fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
)
```

Every line here corresponds to one of Dinomaly's **4 "Less Is More" ingredients**:

1. **Frozen Foundation Encoder (`dinov2reg_vit_small_14`):**
   - *How:* Downloads `DINOv2-Register-Small` (384-dim) and runs inside `torch.no_grad()` in `models/uad.py`.
   - *Why Small & Frozen?* Freezing DINOv2 preserves universal visual knowledge (pretrained on 142M images) and cuts trainable parameters from `37.44M` down to `15.38M`, using only **1.34 GB VRAM** (easily fits on a 6 GB GTX 1660 Ti). **Register (`reg`)** tokens prevent background artifact spikes in feature maps.
2. **Noisy Bottleneck (`bMlp(..., drop=0.2)`):**
   - *How:* Standard Dropout randomly erases 20% of feature activations between encoder and decoder.
   - *Why?* Forces the decoder to reconstruct missing pieces from normal context—wiping out defect clues before they can be copied.
3. **Unfocused Linear Attention (`LinearAttention2`):**
   - *How:* Replaces $\text{Softmax}(QK^T)V$ ($O(N^2 d)$) with $\phi(Q)(\phi(K^T)V)$ ($O(Nd^2)$).
   - *Why?* Softmax attention hyper-focuses on the exact same patch (copying defects). Linear attention **cannot hyper-focus**, so it spreads attention across the whole image to rebuild normal structure—and runs faster too!
4. **Loose Reconstruction (`[[0,1,2,3], [4,5,6,7]]`):**
   - *How:* Averages layers `2–5` (low-level textures) and layers `6–9` (high-level structure) into 2 semantic groups instead of forcing `Decoder Layer i == Encoder Layer i`.
   - *Why?* Strict layer-to-layer matching makes the decoder mimic the encoder too closely even on defects; loose 2-group matching gives the decoder freedom to diverge on anomalies.

---

### Part 3: Unsupervised Training (`train_dinomaly`)

- **How it works:**
  - Passes only **normal** images through `model(imgs)` to get 2 encoder feature groups (`en`) and 2 decoder feature groups (`de`).
  - Computes `loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)` using `StableAdamW(lr=2e-3)` and gradient clipping (`max_norm=0.1`).
- **Why Cosine Distance?**
  - $D_{\cos}(a, b) = 1 - \frac{a^T b}{\|a\|\|b\|}$ compares feature **direction** (ignoring brightness scale), giving `0.0` for normal and `~1.0` for defects.
- **Why Hard-Mining (`p` ramps `0 → 0.9`, `factor=0.1`)?**
  - Shrinks gradients by `0.1×` on the easiest `k%` of patches that are already well reconstructed, so training focuses on the hardest regions.

---

### Part 4: Evaluation — All 7 Paper Metrics (`evaluate_dinomaly`)

- **How it works:**
  - `cal_anomaly_maps(en, de, 392)` computes pixel-wise cosine distance across both feature groups and upsamples to a `392×392` anomaly map (`amap`).
  - Image anomaly score = `np.percentile(amap, 99.5)` (top 0.5% hottest pixels).
  - Computes all **7 paper metrics** per class and unified overall:
    - **Image-Level:** `I-AUROC`, `I-AP`, `I-F1max`
    - **Pixel-Level:** `P-AUROC`, `P-AP`, `P-F1max`, `P-AUPRO`
- **Why `99.5th percentile` instead of `max()`?**
  - A single noisy pixel can spike `max()`, whereas `99.5th percentile` is robust to single-pixel noise while still catching small defects.
- **Why `P-AUPRO` in addition to `P-AUROC`?**
  - `P-AUROC` is dominated by large defects (many pixels). `compute_aupro()` gives **every connected defect region an equal vote**, so missing a tiny scratch lowers the score just as much as missing a big hole.

---

### Part 5: Visualization (`save_heatmaps`)

- **How it works:**
  - Picks one **random** defective test sample per class (`random.choice(vis_candidates[cls])`) and plots `[Defective Input | Ground Truth Mask | Dinomaly Anomaly Heatmap]` side-by-side in `demo_outputs/local_dinomaly_heatmaps.png`.
- **Why?**
  - Gives immediate visual proof that one unified model pinpoints scratches, holes, and missing mesh patches accurately.

---

## 4. Quick Start & Verified Local Results

```bash
pip install -r requirements.txt
pip install scikit-image matplotlib
python local_demo.py
```

**Verified on NVIDIA GeForce GTX 1660 Ti (6 GB VRAM):**
- **Training Time:** `19.85s` (8 epochs) | **Peak VRAM:** `1,336.5 MB` (~1.34 GB / 6 GB) | **Speed:** `24.6 FPS`

| Class | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | P-AUPRO |
|---|---|---|---|---|---|---|---|
| `metal_plate` | 100.00% | 100.00% | 100.00% | 99.88% | 72.41% | 77.75% | 99.54% |
| `wood_tile` | 100.00% | 100.00% | 100.00% | 99.87% | 77.70% | 82.02% | 99.55% |
| `grid_mesh` | 100.00% | 100.00% | 100.00% | 99.63% | 61.96% | 75.65% | 98.66% |
| **Unified (All)** | **100.00%** | **100.00%** | **100.00%** | **99.45%** | **57.79%** | **57.85%** | **98.53%** |

---

## 5. Summary of Every Design Decision ("How & Why")

| Decision | How We Did It | Why We Made It |
|---|---|---|
| **Backbone** | `dinov2reg_vit_small_14` (frozen) | Fits in 1.34 GB VRAM, 0 encoder gradients, Register tokens remove background artifacts |
| **Bottleneck** | `bMlp` with `Dropout(0.2)` | Corrupts defect clues so the decoder must restore normal patterns |
| **Decoder Attention** | `LinearAttention2` (8 blocks) | Unfocused global attention prevents pixel copying and runs in $O(Nd^2)$ |
| **Layer Matching** | 2 semantic groups (`0–3`, `4–7`) | Loose supervision lets the decoder diverge from encoder on anomalies |
| **Loss Function** | `global_cosine_hm_percent` (`0.1×`) | Compares feature direction and focuses gradients on hard patches |
| **Demo Data** | Procedural textures + random defects | Zero 5 GB download, 20s live run, fresh random test samples every execution |
| **Repo Cleanup** | Removed `dataset.py`, `dinomaly_*.py`, `recontrast_*.py` | Clean, presentation-ready folder containing only active code & deliverables |
