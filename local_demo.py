"""Local end-to-end demo of Dinomaly (CVPR 2025) on GTX 1660 Ti (6 GB VRAM).

Generates a 3-class normal/defect benchmark (metal_plate, wood_tile, grid_mesh),
trains Dinomaly (DINOv2-Reg-Small + Noisy Bottleneck + Linear Attention + Loose
Reconstruction) on normal-only images, evaluates Image & Pixel AUROC, and saves
visual anomaly heatmaps to ./demo_outputs/.
"""

import os
import time
from functools import partial
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

from models.uad import ViTill
from models import vit_encoder
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from dinov1.utils import trunc_normal_
from optimizers import StableAdamW
from utils import global_cosine_hm_percent, cal_anomaly_maps


DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(DEMO_DIR, "demo_outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def make_texture(kind: str, size: int = 392, seed: int = 0) -> Image.Image:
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
    rng = np.random.default_rng(seed + 999)
    out = img.copy()
    draw = ImageDraw.Draw(out)
    mask = Image.new("L", img.size, 0)
    mdraw = ImageDraw.Draw(mask)
    w, h = img.size

    if kind == "metal_plate":
        # Dark scratch line
        x1, y1 = int(rng.integers(70, 160)), int(rng.integers(80, 180))
        x2, y2 = x1 + int(rng.integers(90, 160)), y1 + int(rng.integers(40, 110))
        draw.line([(x1, y1), (x2, y2)], fill=(45, 45, 50), width=10)
        mdraw.line([(x1, y1), (x2, y2)], fill=255, width=12)
    elif kind == "wood_tile":
        # Dark burn/hole spot
        cx, cy = int(rng.integers(100, w - 100)), int(rng.integers(100, h - 100))
        r = int(rng.integers(22, 34))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(40, 25, 20))
        mdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    else:  # grid_mesh
        # Broken/missing grid patch
        cx, cy = int(rng.integers(100, w - 100)), int(rng.integers(100, h - 100))
        r = 30
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(220, 215, 210))
        mdraw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=255)
    return out, mask


class MiniMultiClassDataset(Dataset):
    def __init__(self, split: str = "train", img_size: int = 392):
        self.samples = []
        classes = ["metal_plate", "wood_tile", "grid_mesh"]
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
            for c_idx, cls in enumerate(classes):
                for s in range(12):
                    img = make_texture(cls, img_size, seed=c_idx * 100 + s)
                    self.samples.append((img, Image.new("L", (img_size, img_size), 0), 0, cls))
        else:
            for c_idx, cls in enumerate(classes):
                for s in range(4):
                    img = make_texture(cls, img_size, seed=500 + c_idx * 100 + s)
                    self.samples.append((img, Image.new("L", (img_size, img_size), 0), 0, cls))
                    d_img, mask = add_defect(img, cls, seed=700 + c_idx * 100 + s)
                    self.samples.append((d_img, mask, 1, cls))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, mask, label, cls = self.samples[idx]
        return self.tfm(img), self.gt_tfm(mask), label, cls


def unnormalize(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = tensor.permute(1, 2, 0).cpu().numpy() * std + mean
    return np.clip(arr, 0, 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    img_size = 392
    train_ds = MiniMultiClassDataset("train", img_size=img_size)
    test_ds = MiniMultiClassDataset("test", img_size=img_size)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    # Official Dinomaly Architecture (ViT-Small for 6GB GPU)
    encoder_name = "dinov2reg_vit_small_14"
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    embed_dim, num_heads = 384, 6

    encoder = vit_encoder.load(encoder_name)
    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])
    decoder = nn.ModuleList([
        VitBlock(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=4.0,
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
            attn=LinearAttention2,
        )
        for _ in range(8)
    ])

    model = ViTill(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=target_layers,
        mask_neighbor_size=0,
        fuse_layer_encoder=fuse_layer_encoder,
        fuse_layer_decoder=fuse_layer_decoder,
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

    trainable_params = sum(p.numel() for p in trainable.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Params: {total_params/1e6:.2f}M | Trainable (Bottleneck+Decoder): {trainable_params/1e6:.2f}M")

    optimizer = StableAdamW([{"params": trainable.parameters()}], lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Train on NORMAL images only (Unsupervised!)
    model.train()
    t0 = time.time()
    it = 0
    for epoch in range(8):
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
        print(f"Epoch {epoch+1}/8 | Loss: {loss.item():.4f}")

    train_time = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"Training done in {train_time:.2f}s | Peak Train VRAM: {peak_vram:.1f} MB")

    # Evaluate on Test (Normal + Defective across all 3 classes in ONE unified model)
    model.eval()
    img_scores, img_labels = [], []
    pix_scores, pix_labels = [], []
    vis_examples = {}

    t_inf = time.time()
    with torch.no_grad():
        for imgs, masks, labels, clses in test_loader:
            imgs = imgs.to(device)
            en, de = model(imgs)
            amaps, _ = cal_anomaly_maps(en, de, imgs.shape[-1])
            for b in range(imgs.shape[0]):
                amap = amaps[b, 0].cpu().numpy()
                score = float(np.percentile(amap, 99.5))
                img_scores.append(score)
                img_labels.append(int(labels[b].item()))
                pix_scores.append(amap.flatten())
                pix_labels.append((masks[b, 0].numpy().flatten() > 0.5).astype(np.uint8))
                cls = clses[b]
                if int(labels[b].item()) == 1 and cls not in vis_examples:
                    vis_examples[cls] = (unnormalize(imgs[b]), masks[b, 0].numpy(), amap)

    inf_ms = ((time.time() - t_inf) / len(test_ds)) * 1000.0
    i_auroc = roc_auc_score(img_labels, img_scores) * 100.0
    p_auroc = roc_auc_score(np.concatenate(pix_labels), np.concatenate(pix_scores)) * 100.0
    print(f"Unified Multi-Class Results -> Image AUROC: {i_auroc:.2f}% | Pixel AUROC: {p_auroc:.2f}% | Inference: {inf_ms:.1f} ms/img")

    # Save visual heatmap figure (warm light background, no blue!)
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8.2), dpi=250)
    fig.patch.set_facecolor("#FAF8F5")
    col_titles = ["Defective Input Image", "Ground Truth Mask", "Dinomaly Anomaly Heatmap"]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=11, fontweight="bold", color="#2D2A26", pad=8)

    for i, cls in enumerate(["metal_plate", "wood_tile", "grid_mesh"]):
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


if __name__ == "__main__":
    main()
