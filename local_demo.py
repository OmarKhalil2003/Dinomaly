"""Local End-to-End Demo of Dinomaly (CVPR 2025) — Structured for Presentation.

Organized into 5 clear steps:
  1. Data       -> Generate normal & defective images across 3 classes
  2. Model      -> Frozen DINOv2-Reg-Small + Dropout Bottleneck + Linear Attention Decoder
  3. Training   -> Train ONLY on normal images using Hard-Mining Cosine Loss
  4. Evaluation -> Compute all 7 paper metrics (I-AUROC/AP/F1max + P-AUROC/AP/F1max/AUPRO)
  5. Visuals    -> Save randomized defect heatmaps to ./demo_outputs/
"""

import os
import random
import time
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from skimage import measure
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dinov1.utils import trunc_normal_
from models import vit_encoder
from models.uad import ViTill
from models.vision_transformer import Block as VitBlock, LinearAttention2, bMlp
from optimizers import StableAdamW
from utils import cal_anomaly_maps, f1_score_max, global_cosine_hm_percent


CLASSES = ["metal_plate", "wood_tile", "grid_mesh"]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_outputs")


# ==============================================================================
# PART 1: DATA GENERATION & LOADING
# ==============================================================================
def make_texture(kind: str, size: int = 392, seed: int = 0) -> Image.Image:
    """Create a clean, defect-free (NORMAL) texture image for one of 3 classes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "metal_plate":
        base = 175 + 12 * np.sin(xx * 0.08) + rng.normal(0, 4, (size, size))
        img = np.stack([base, base + 3, base + 6], axis=-1)
    elif kind == "wood_tile":
        grain = 165 + 22 * np.sin(yy * 0.14 + 3 * np.sin(xx * 0.03)) + rng.normal(0, 4, (size, size))
        img = np.stack([grain + 25, grain, grain - 30], axis=-1)
    else:  # grid_mesh
        base = np.full((size, size), 210.0) + rng.normal(0, 3, (size, size))
        base[(xx % 28 < 4) | (yy % 28 < 4)] = 115.0
        img = np.stack([base, base - 5, base - 10], axis=-1)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def add_defect(img: Image.Image, kind: str, seed: int = 0):
    """Inject a synthetic defect (scratch, hole, or missing patch) + ground-truth mask."""
    rng = np.random.default_rng(seed + 999)
    out = img.copy()
    draw = ImageDraw.Draw(out)
    mask = Image.new("L", img.size, 0)
    mdraw = ImageDraw.Draw(mask)
    w, h = img.size

    if kind == "metal_plate":
        x1, y1 = int(rng.integers(70, 160)), int(rng.integers(80, 180))
        x2, y2 = x1 + int(rng.integers(90, 160)), y1 + int(rng.integers(40, 110))
        draw.line([(x1, y1), (x2, y2)], fill=(45, 45, 50), width=10)
        mdraw.line([(x1, y1), (x2, y2)], fill=255, width=12)
    elif kind == "wood_tile":
        cx, cy = int(rng.integers(100, w - 100)), int(rng.integers(100, h - 100))
        r = int(rng.integers(22, 34))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(40, 25, 20))
        mdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    else:  # grid_mesh
        cx, cy = int(rng.integers(100, w - 100)), int(rng.integers(100, h - 100))
        r = 30
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(220, 215, 210))
        mdraw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=255)
    return out, mask


class MiniMultiClassDataset(Dataset):
    """Unified 3-class dataset: Train = normal only; Test = normal + random defects."""

    def __init__(self, split: str = "train", img_size: int = 392):
        self.samples = []
        self.tfm = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.gt_tfm = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

        if split == "train":
            for c_idx, cls in enumerate(CLASSES):
                for s in range(12):
                    img = make_texture(cls, img_size, seed=c_idx * 100 + s)
                    self.samples.append((img, Image.new("L", (img_size, img_size), 0), 0, cls))
        else:
            run_offset = random.randint(1000, 999999)
            for c_idx, cls in enumerate(CLASSES):
                for s in range(4):
                    img = make_texture(cls, img_size, seed=run_offset + c_idx * 100 + s)
                    self.samples.append((img, Image.new("L", (img_size, img_size), 0), 0, cls))
                    d_img, mask = add_defect(img, cls, seed=run_offset + 500 + c_idx * 100 + s)
                    self.samples.append((d_img, mask, 1, cls))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, mask, label, cls = self.samples[idx]
        return self.tfm(img), self.gt_tfm(mask), label, cls


# ==============================================================================
# PART 2: DINOMALY MODEL ("Less Is More")
# ==============================================================================
def build_dinomaly_model(device: torch.device):
    """Assemble Frozen DINOv2-Reg-Small + Noisy Bottleneck + Linear Attention Decoder."""
    embed_dim, num_heads = 384, 6

    # 1. Frozen Foundation Encoder (downloads ~84 MB weights on first run)
    encoder = vit_encoder.load("dinov2reg_vit_small_14")

    # 2. Noisy Bottleneck (standard Dropout = 0.2 blocks defect copying)
    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])

    # 3. Unfocused Linear Attention Decoder (8 Transformer blocks)
    decoder = nn.ModuleList([
        VitBlock(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=4.0,
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
            attn=LinearAttention2,
        )
        for _ in range(8)
    ])

    # 4. Loose Reconstruction Wrapper (groups layers 0-3 and 4-7)
    model = ViTill(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
        fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        mask_neighbor_size=0,
    ).to(device)

    trainable = nn.ModuleList([bottleneck, decoder])
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    train_m = sum(p.numel() for p in trainable.parameters()) / 1e6
    print(f"Total Params: {total_m:.2f}M | Trainable (Bottleneck+Decoder): {train_m:.2f}M")
    return model, trainable


# ==============================================================================
# PART 3: UNSUPERVISED TRAINING (Normal Images Only)
# ==============================================================================
def train_dinomaly(model, trainable, train_loader, device, epochs: int = 8):
    """Train Bottleneck + Decoder on normal images using Hard-Mining Cosine Loss."""
    optimizer = StableAdamW([{"params": trainable.parameters()}], lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()
    t0 = time.time()
    it = 0
    for epoch in range(epochs):
        for imgs, _, _, _ in train_loader:
            imgs = imgs.to(device)
            en, de = model(imgs)
            p = min(0.9 * it / 40.0, 0.9)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            it += 1
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {loss.item():.4f}")

    train_time = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"Training done in {train_time:.2f}s | Peak Train VRAM: {peak_vram:.1f} MB")


# ==============================================================================
# PART 4: EVALUATION (All 7 Paper Metrics)
# ==============================================================================
def compute_aupro(masks: np.ndarray, amaps: np.ndarray, num_th: int = 200) -> float:
    """Compute Area Under the Per-Region-Overlap curve (0 to 0.3 FPR)."""
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = float(amaps.min()), float(amaps.max())
    delta = (max_th - min_th) / num_th
    if delta <= 0:
        return 0.0

    labeled_regions = [measure.regionprops(measure.label(m)) for m in masks]
    inverse_masks = 1 - masks
    inv_sum = inverse_masks.sum()

    pros_list, fprs_list = [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = False
        binary_amaps[amaps > th] = True

        pros = [
            b_amap[r.coords[:, 0], r.coords[:, 1]].sum() / r.area
            for b_amap, regions in zip(binary_amaps, labeled_regions)
            for r in regions
        ]
        fpr = float(np.logical_and(inverse_masks, binary_amaps).sum() / inv_sum) if inv_sum > 0 else 0.0
        if fpr < 0.3 and pros:
            pros_list.append(float(np.mean(pros)))
            fprs_list.append(fpr)

    if len(fprs_list) < 2:
        return 0.0
    fprs_arr, pros_arr = np.array(fprs_list), np.array(pros_list)
    order = np.argsort(fprs_arr)
    fprs_arr = fprs_arr[order] / fprs_arr[order].max()
    return float(np.trapezoid(pros_arr[order], fprs_arr) if hasattr(np, "trapezoid") else np.trapz(pros_arr[order], fprs_arr))


def unnormalize(tensor: torch.Tensor) -> np.ndarray:
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    return np.clip(tensor.permute(1, 2, 0).cpu().numpy() * std + mean, 0, 1)


def evaluate_dinomaly(model, test_loader, num_samples: int, device: torch.device):
    """Run inference, compute all 7 metrics per class + unified, and pick random visuals."""
    model.eval()
    img_scores, img_labels, pix_maps, pix_masks, cls_list = [], [], [], [], []
    vis_candidates = {cls: [] for cls in CLASSES}

    t_inf = time.time()
    with torch.no_grad():
        for imgs, masks, labels, clses in test_loader:
            imgs = imgs.to(device)
            en, de = model(imgs)
            amaps, _ = cal_anomaly_maps(en, de, imgs.shape[-1])
            for b in range(imgs.shape[0]):
                amap = amaps[b, 0].cpu().numpy()
                gt_mask = (masks[b, 0].numpy() > 0.5).astype(np.uint8)
                img_scores.append(float(np.percentile(amap, 99.5)))
                img_labels.append(int(labels[b].item()))
                pix_maps.append(amap)
                pix_masks.append(gt_mask)
                cls = clses[b]
                cls_list.append(cls)
                if int(labels[b].item()) == 1:
                    vis_candidates[cls].append((unnormalize(imgs[b]), masks[b, 0].numpy(), amap))

    inf_ms = ((time.time() - t_inf) / num_samples) * 1000.0
    vis_examples = {cls: random.choice(cands) for cls, cands in vis_candidates.items()}

    def calc_7_metrics(indices):
        y_i = np.array([img_labels[k] for k in indices])
        s_i = np.array([img_scores[k] for k in indices])
        m_p = np.stack([pix_masks[k] for k in indices], axis=0)
        s_p = np.stack([pix_maps[k] for k in indices], axis=0)
        m_flat, s_flat = m_p.flatten(), s_p.flatten()
        return (
            roc_auc_score(y_i, s_i) * 100.0,
            average_precision_score(y_i, s_i) * 100.0,
            f1_score_max(y_i, s_i) * 100.0,
            roc_auc_score(m_flat, s_flat) * 100.0,
            average_precision_score(m_flat, s_flat) * 100.0,
            f1_score_max(m_flat, s_flat) * 100.0,
            compute_aupro(m_p, s_p) * 100.0,
        )

    print("\n" + "=" * 88)
    print(f"Unified Multi-Class Evaluation ({inf_ms:.1f} ms/img | {1000.0 / inf_ms:.1f} FPS)")
    print("-" * 88)
    print(f"{'Class':<15} | {'I-AUROC':>7} {'I-AP':>7} {'I-F1max':>7} | {'P-AUROC':>7} {'P-AP':>7} {'P-F1max':>7} {'P-AUPRO':>7}")
    print("-" * 88)
    for cls in CLASSES:
        m = calc_7_metrics([k for k, c in enumerate(cls_list) if c == cls])
        print(f"{cls:<15} | {m[0]:6.2f}% {m[1]:6.2f}% {m[2]:6.2f}% | {m[3]:6.2f}% {m[4]:6.2f}% {m[5]:6.2f}% {m[6]:6.2f}%")
    print("-" * 88)
    all_m = calc_7_metrics(list(range(len(img_labels))))
    print(f"{'Unified (All)':<15} | {all_m[0]:6.2f}% {all_m[1]:6.2f}% {all_m[2]:6.2f}% | {all_m[3]:6.2f}% {all_m[4]:6.2f}% {all_m[5]:6.2f}% {all_m[6]:6.2f}%")
    print("=" * 88 + "\n")
    return vis_examples


# ==============================================================================
# PART 5: VISUALIZATION (Save Defect Heatmaps)
# ==============================================================================
def save_heatmaps(vis_examples: dict):
    """Save side-by-side Input, Ground Truth Mask, and Anomaly Heatmap."""
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8.2), dpi=250)
    fig.patch.set_facecolor("#FAF8F5")
    for j, t in enumerate(["Defective Input Image", "Ground Truth Mask", "Dinomaly Anomaly Heatmap"]):
        axes[0, j].set_title(t, fontsize=11, fontweight="bold", color="#2D2A26", pad=8)

    for i, cls in enumerate(CLASSES):
        rgb, gt, amap = vis_examples[cls]
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_ylabel(cls.replace("_", " ").title(), fontsize=10.5, fontweight="bold", color="#2D2A26")
        axes[i, 1].imshow(gt, cmap="gray")
        axes[i, 2].imshow(rgb)
        axes[i, 2].imshow(amap, cmap="YlOrRd", alpha=0.62)
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.tight_layout(pad=0.8)
    vis_path = os.path.join(OUT_DIR, "local_dinomaly_heatmaps.png")
    plt.savefig(vis_path, dpi=250, facecolor="#FAF8F5")
    plt.close()
    print(f"Saved visual heatmaps to: {vis_path}")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. Load Data
    train_ds = MiniMultiClassDataset("train", img_size=392)
    test_ds = MiniMultiClassDataset("test", img_size=392)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    # 2. Build Dinomaly Model
    model, trainable = build_dinomaly_model(device)

    # 3. Train on Normal Images Only
    train_dinomaly(model, trainable, train_loader, device, epochs=8)

    # 4. Evaluate All 7 Metrics
    vis_examples = evaluate_dinomaly(model, test_loader, len(test_ds), device)

    # 5. Save Heatmap Visuals
    save_heatmaps(vis_examples)


if __name__ == "__main__":
    main()
