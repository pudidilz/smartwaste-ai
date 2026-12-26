"""
SmartWaste AI - Training & Ekspor Model Deep Learning (CNN)
-----------------------------------------------------------
Arsitektur : MobileNetV3-Small (Transfer Learning + Fine-Tuning 2 Tahap)
Dataset    : TrashNet (2.527 citra) + Extra Real-World Diverse Waste (Hugging Face)
Output     :
  - model/best_model.pt       (bobot PyTorch)
  - model/classifier.onnx     (model ONNX single-file untuk inferensi ringan di Vercel)
  - model/metadata.json       (label, parameter preprocessing, & metrik evaluasi)
  - model/training_curves.png (grafik loss & akurasi)
  - model/confusion_matrix.png (confusion matrix test set)
"""

import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# =========================================================
# 1. Konfigurasi Hyperparameter & Path
# =========================================================
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS_STAGE1 = 3   # Freeze backbone, latih classification head
EPOCHS_STAGE2 = 6   # Fine-tune lebih dalam agar tekstur plastik non-botol dikenali baik
LR_STAGE1 = 1.5e-3
LR_STAGE2 = 2.5e-4
WEIGHT_DECAY = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "dataset-resized"
EXTRA_DIR = DATA_DIR / "extra-diverse"
ZIP_PATH = DATA_DIR / "dataset-resized.zip"
MODEL_DIR = BASE_DIR / "model"

DATASET_URL = (
    "https://huggingface.co/datasets/garythung/trashnet/"
    "resolve/main/dataset-resized.zip"
)

CLASS_ORDER = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

CLASS_INFO_ID = {
    "cardboard": {
        "label": "Kardus",
        "category": "Anorganik - Dapat Didaur Ulang",
        "bin_color": "#2563eb",
        "bin_name": "Tong Biru (Kertas & Kardus)",
        "recyclable": True,
        "eco_tip": "Lipat atau pipihkan kardus hingga rata dan pastikan tetap kering sebelum diserahkan ke bank sampah atau pengepul.",
        "decomposition": "2 bulan",
    },
    "glass": {
        "label": "Kaca",
        "category": "Anorganik - Dapat Didaur Ulang",
        "bin_color": "#059669",
        "bin_name": "Tong Hijau (Kaca)",
        "recyclable": True,
        "eco_tip": "Bilas botol atau wadah kaca terlebih dahulu. Pisahkan tutup logam/plastik dan bungkus pecahan kaca agar aman.",
        "decomposition": "1.000.000+ tahun",
    },
    "metal": {
        "label": "Logam",
        "category": "Anorganik - Dapat Didaur Ulang",
        "bin_color": "#d97706",
        "bin_name": "Tong Kuning (Logam & Kaleng)",
        "recyclable": True,
        "eco_tip": "Kosongkan, bilas, dan remukkan kaleng minuman untuk menghemat ruang penyimpanan sebelum didaur ulang.",
        "decomposition": "50 - 500 tahun",
    },
    "paper": {
        "label": "Kertas",
        "category": "Anorganik - Dapat Didaur Ulang",
        "bin_color": "#2563eb",
        "bin_name": "Tong Biru (Kertas & Kardus)",
        "recyclable": True,
        "eco_tip": "Pisahkan kertas bersih dari kertas berminyak atau basah. Kertas bekas yang kering bernilai tinggi untuk daur ulang pulp.",
        "decomposition": "2 - 6 minggu",
    },
    "plastic": {
        "label": "Plastik",
        "category": "Anorganik - Dapat Didaur Ulang",
        "bin_color": "#ea580c",
        "bin_name": "Tong Kuning/Oranye (Plastik)",
        "recyclable": True,
        "eco_tip": "Cek kode resin daur ulang (PET/HDPE), bilas sisa makanan/minuman, lalu remukkan botol sebelum dibuang ke tong daur ulang.",
        "decomposition": "450 - 1.000 tahun",
    },
    "trash": {
        "label": "Residu / Umum",
        "category": "Residu - Sulit Didaur Ulang",
        "bin_color": "#64748b",
        "bin_name": "Tong Abu-abu (Residu)",
        "recyclable": False,
        "eco_tip": "Sampah residu umumnya tercampur atau terkontaminasi sehingga sulit didaur ulang. Kurangi penggunaannya atau buang ke tempat sampah umum.",
        "decomposition": "Bervariasi (puluhan tahun)",
    },
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download_and_extract_dataset() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DIR.exists() and all((RAW_DIR / c).exists() for c in CLASS_ORDER):
        print(f"[INFO] Dataset sudah tersedia di: {RAW_DIR}")
        return RAW_DIR

    if not ZIP_PATH.exists():
        print(f"[INFO] Mengunduh TrashNet dari {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print(f"[INFO] Selesai unduh: {ZIP_PATH.stat().st_size / (1024*1024):.1f} MB")

    print("[INFO] Mengekstrak dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for member in zf.namelist():
            if "__MACOSX" in member or member.endswith(".DS_Store"):
                continue
            zf.extract(member, DATA_DIR)

    # Normalisasi jika ada folder bertingkat
    if not (RAW_DIR / "cardboard").exists():
        found = list(DATA_DIR.rglob("cardboard"))
        if found:
            candidate = found[0].parent
            if candidate != RAW_DIR:
                if RAW_DIR.exists():
                    shutil.rmtree(RAW_DIR)
                shutil.move(str(candidate), str(RAW_DIR))

    print(f"[INFO] Ekstraksi selesai di: {RAW_DIR}")
    return RAW_DIR


def collect_samples(dataset_dir: Path, extra_dir: Path | None = None):
    paths, labels = [], []
    source_counts = {"trashnet": 0, "extra_diverse": 0}
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for idx, cls_name in enumerate(CLASS_ORDER):
        cls_dir = dataset_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {cls_dir}")
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() in valid_exts:
                paths.append(str(img_path))
                labels.append(idx)
                source_counts["trashnet"] += 1

        if extra_dir and (extra_dir / cls_name).exists():
            for img_path in sorted((extra_dir / cls_name).iterdir()):
                if img_path.suffix.lower() in valid_exts:
                    paths.append(str(img_path))
                    labels.append(idx)
                    source_counts["extra_diverse"] += 1
    return paths, labels, source_counts


class WasteDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def build_transforms():
    # Augmentasi kuat agar model fokus pada tekstur material (plastik mengilap vs kertas matte),
    # bukan sekadar menghafal siluet botol di latar putih.
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.15),
        transforms.RandomRotation(degrees=22),
        transforms.RandomPerspective(distortion_scale=0.18, p=0.25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.28, hue=0.06),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.14)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_model(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(targets.cpu().numpy().tolist())
    return running_loss / total, correct / total, all_targets, all_preds


def save_training_curves(history: dict, output_path: Path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    fig.patch.set_facecolor("#ffffff")

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#0f766e", linewidth=2)
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="#ea580c", linewidth=2)
    ax1.axvline(EPOCHS_STAGE1 + 0.5, color="#64748b", linestyle="--", alpha=0.7, label="Mulai Fine-Tuning")
    ax1.set_title("Loss per Epoch", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Acc", color="#0f766e", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Val Acc", color="#2563eb", linewidth=2)
    ax2.axvline(EPOCHS_STAGE1 + 0.5, color="#64748b", linestyle="--", alpha=0.7, label="Mulai Fine-Tuning")
    ax2.set_title("Akurasi per Epoch", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Akurasi (%)")
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, class_labels: list[str], output_path: Path):
    fig, ax = plt.subplots(figsize=(7, 5.8), dpi=130)
    im = ax.imshow(cm, interpolation="nearest", cmap="Teal" if "Teal" in plt.colormaps() else "Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_labels)),
        yticks=np.arange(len(class_labels)),
        xticklabels=class_labels,
        yticklabels=class_labels,
        title="Confusion Matrix - Test Set (TrashNet + Diverse Waste)",
        ylabel="Label Aktual",
        xlabel="Label Prediksi",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontweight="bold" if i == j else "normal",
            )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def export_and_verify_onnx(model: nn.Module, onnx_path: Path) -> float:
    model.eval()
    model_cpu = model.to("cpu")
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    # Gunakan dynamo=False agar hasil berupa 1 file ONNX utuh tanpa external .data file
    torch.onnx.export(
        model_cpu,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    with torch.no_grad():
        torch_out = model_cpu(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"[INFO] Verifikasi ONNX selesai | Max diff PyTorch vs ONNX Runtime = {max_diff:.6f}")
    assert max_diff < 1e-3, f"Selisih output PyTorch vs ONNX terlalu besar: {max_diff}"
    return max_diff


def main():
    t_start = time.time()
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device training: {device}")

    dataset_dir = download_and_extract_dataset()
    paths, labels, source_counts = collect_samples(dataset_dir, EXTRA_DIR if EXTRA_DIR.exists() else None)
    print(f"[INFO] Total citra ditemukan: {len(paths)} across {len(CLASS_ORDER)} kelas | sources={source_counts}")

    # Split stratified: 80% Train, 10% Val, 10% Test
    train_p, temp_p, train_y, temp_y = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=SEED
    )
    val_p, test_p, val_y, test_y = train_test_split(
        temp_p, temp_y, test_size=0.50, stratify=temp_y, random_state=SEED
    )
    print(f"[INFO] Split -> Train: {len(train_p)} | Val: {len(val_p)} | Test: {len(test_p)}")

    train_tf, eval_tf = build_transforms()
    train_loader = DataLoader(WasteDataset(train_p, train_y, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(WasteDataset(val_p, val_y, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(WasteDataset(test_p, test_y, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model(len(CLASS_ORDER)).to(device)

    # Pembobotan kelas ringan (inverse sqrt frequency) agar kelas minoritas 'trash' tidak tertinggal
    class_counts = np.bincount(train_y, minlength=len(CLASS_ORDER)).astype(np.float32)
    class_weights = np.sqrt(class_counts.mean() / np.maximum(class_counts, 1.0))
    class_weights = class_weights / class_weights.mean()
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f"[INFO] Class weights: {dict(zip(CLASS_ORDER, np.round(class_weights, 3).tolist()))}")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None

    # ---- Tahap 1: Freeze backbone, latih classification head ----
    print("\n=== TAHAP 1: Training Classification Head (Backbone Frozen) ===")
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=LR_STAGE1, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STAGE1)

    for epoch in range(1, EPOCHS_STAGE1 + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(va_acc, 4))
        print(f"Epoch {epoch:02d}/{EPOCHS_STAGE1} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | Val Loss: {va_loss:.4f} Acc: {va_acc*100:.2f}%")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ---- Tahap 2: Fine-tune lebih dalam backbone + classification head ----
    print("\n=== TAHAP 2: Fine-Tuning Blok Akhir MobileNetV3-Small ===")
    for i, block in enumerate(model.features):
        unfreeze = i >= 4  # unfreeze lebih dalam untuk adaptasi tekstur plastik dunia nyata
        for p in block.parameters():
            p.requires_grad = unfreeze

    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": LR_STAGE2 * 0.5},
        {"params": model.classifier.parameters(), "lr": LR_STAGE2},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STAGE2)

    for epoch in range(1, EPOCHS_STAGE2 + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(va_acc, 4))
        print(f"Epoch {EPOCHS_STAGE1 + epoch:02d}/{EPOCHS_STAGE1 + EPOCHS_STAGE2} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | Val Loss: {va_loss:.4f} Acc: {va_acc*100:.2f}%")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Muat bobot terbaik & evaluasi di Test Set
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    print(f"\n[HASIL] Best Val Acc: {best_val_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}% | Test Loss: {test_loss:.4f}")

    id_labels = [CLASS_INFO_ID[c]["label"] for c in CLASS_ORDER]
    report = classification_report(y_true, y_pred, target_names=CLASS_ORDER, output_dict=True, zero_division=0)
    print("\n" + classification_report(y_true, y_pred, target_names=id_labels, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)

    # Simpan PyTorch checkpoint (.pt)
    pt_path = MODEL_DIR / "best_model.pt"
    torch.save({
        "architecture": "mobilenet_v3_small",
        "model_state_dict": best_state,
        "class_names": CLASS_ORDER,
        "img_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
    }, pt_path)

    # Ekspor & verifikasi ONNX (.onnx)
    onnx_path = MODEL_DIR / "classifier.onnx"
    max_diff = export_and_verify_onnx(model, onnx_path)

    # Simpan grafik evaluasi
    save_training_curves(history, MODEL_DIR / "training_curves.png")
    save_confusion_matrix(cm, id_labels, MODEL_DIR / "confusion_matrix.png")

    # Simpan sampel uji kecil ke public/samples (1 per kelas) untuk fitur "Coba Gambar Contoh" di web
    samples_dir = BASE_DIR / "public" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for cls_idx, cls_name in enumerate(CLASS_ORDER):
        matching = [p for p, y in zip(test_p, test_y) if y == cls_idx]
        if matching:
            sample_img = Image.open(matching[0]).convert("RGB")
            sample_img.thumbnail((320, 320))
            sample_img.save(samples_dir / f"{cls_name}.jpg", quality=85)

    # Simpan metadata JSON untuk dipakai langsung oleh backend API & UI
    train_seconds = round(time.time() - t_start, 1)
    metadata = {
        "model_name": "SmartWaste AI v2 (MobileNetV3-Small Fine-Tuned)",
        "architecture": "mobilenet_v3_small",
        "dataset": "TrashNet + Diverse Real-World Waste (omasteam/waste-garbage-management-dataset)",
        "source_counts": source_counts,
        "total_images": len(paths),
        "split_counts": {"train": len(train_p), "val": len(val_p), "test": len(test_p)},
        "epochs": {"stage1_frozen": EPOCHS_STAGE1, "stage2_finetune": EPOCHS_STAGE2},
        "img_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "class_names": CLASS_ORDER,
        "classes": CLASS_INFO_ID,
        "metrics": {
            "best_val_accuracy": round(best_val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_loss": round(test_loss, 4),
            "macro_f1": round(report["macro avg"]["f1-score"], 4),
            "weighted_f1": round(report["weighted avg"]["f1-score"], 4),
            "per_class": {
                c: {
                    "precision": round(report[c]["precision"], 4),
                    "recall": round(report[c]["recall"], 4),
                    "f1_score": round(report[c]["f1-score"], 4),
                    "support": int(report[c]["support"]),
                }
                for c in CLASS_ORDER
            },
            "confusion_matrix": cm.tolist(),
            "onnx_max_diff": round(max_diff, 6),
        },
        "history": history,
        "model_sizes_mb": {
            "pt": round(pt_path.stat().st_size / (1024 * 1024), 2),
            "onnx": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        },
        "train_duration_seconds": train_seconds,
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[SELESAI] Semua artefak tersimpan di {MODEL_DIR}")
    print(f"  - best_model.pt   : {metadata['model_sizes_mb']['pt']} MB")
    print(f"  - classifier.onnx : {metadata['model_sizes_mb']['onnx']} MB")
    print(f"  - Total waktu     : {train_seconds} detik")


if __name__ == "__main__":
    main()
