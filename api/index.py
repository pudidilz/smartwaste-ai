"""
SmartWaste AI - Backend REST API (FastAPI + ONNX Runtime)
---------------------------------------------------------
Berjalan identik di:
  1. Lokal   : uvicorn api.index:app --host 0.0.0.0 --port 8000 --reload
  2. Vercel  : Serverless Function (otomatis terdeteksi dari api/index.py)
"""

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

# =========================================================
# 1. Path & Konfigurasi
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "classifier.onnx"
METADATA_PATH = MODEL_DIR / "metadata.json"
PUBLIC_DIR = BASE_DIR / "public"

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# =========================================================
# 2. Inisialisasi FastAPI & CORS
# =========================================================
app = FastAPI(
    title="SmartWaste AI API",
    description="REST API klasifikasi citra sampah berbasis Deep Learning (MobileNetV3-Small + ONNX Runtime).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Cache global (singleton) agar tidak reload model di setiap request (penting untuk cold-start serverless)
_session: ort.InferenceSession | None = None
_metadata: dict[str, Any] | None = None


def load_metadata() -> dict[str, Any]:
    global _metadata
    if _metadata is None:
        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Metadata model tidak ditemukan di {METADATA_PATH}. Jalankan train.py terlebih dahulu."
            )
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)
    return _metadata


def get_onnx_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model ONNX tidak ditemukan di {MODEL_PATH}. Jalankan train.py terlebih dahulu."
            )
        _session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )
    return _session


# =========================================================
# 3. Preprocessing Citra & Softmax (Identik dengan Evaluasi Training)
# =========================================================
def preprocess_image(image: Image.Image, img_size: int, mean: list[float], std: list[float]) -> np.ndarray:
    """
    Replikasi pipeline torchvision eval transform tanpa dependency torch/torchvision:
      1. Koreksi orientasi EXIF & konversi ke RGB
      2. Resize sisi terpendek menjadi 256 px (bilinear)
      3. CenterCrop menjadi img_size x img_size (224x224)
      4. Normalisasi piksel [0, 1] lalu (x - mean) / std
      5. Transpose HWC -> CHW & tambah dimensi batch -> (1, 3, 224, 224) float32
    """
    img = ImageOps.exif_transpose(image).convert("RGB")

    # Resize sisi terpendek ke 256
    target_short = 256
    w, h = img.size
    if w < h:
        new_w = target_short
        new_h = int(round(h * (target_short / w)))
    else:
        new_h = target_short
        new_w = int(round(w * (target_short / h)))
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # CenterCrop img_size x img_size
    left = (new_w - img_size) // 2
    top = (new_h - img_size) // 2
    img = img.crop((left, top, left + img_size, top + img_size))

    # Konversi ke array float32 [0, 1] & normalisasi ImageNet
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr

    # HWC -> NCHW
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :]
    return np.ascontiguousarray(tensor, dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


# =========================================================
# 4. Endpoints REST API
# =========================================================
@app.get("/api/health")
def health_check():
    model_exists = MODEL_PATH.exists()
    meta_exists = METADATA_PATH.exists()
    return {
        "status": "ok" if (model_exists and meta_exists) else "model_missing",
        "model_loaded": _session is not None,
        "model_file": str(MODEL_PATH.name),
        "model_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 2) if model_exists else None,
        "runtime": "onnxruntime",
        "environment": "vercel" if os.getenv("VERCEL") else "local",
    }


@app.get("/api/model-info")
def get_model_info():
    try:
        meta = load_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(content=meta)


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    total_start = time.perf_counter()

    # Validasi ekstensi & content-type
    filename = (file.filename or "upload.jpg").lower()
    ext = Path(filename).suffix
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format file '{ext}' tidak didukung. Gunakan JPG, JPEG, PNG, WEBP, atau BMP.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar melebihi batas maksimum 10 MB.")

    try:
        pil_image = Image.open(io.BytesIO(raw_bytes))
        orig_width, orig_height = pil_image.size
        orig_format = pil_image.format or ext.lstrip(".").upper() or "IMAGE"
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="File yang diunggah bukan gambar yang valid atau rusak.",
        ) from exc

    # Muat metadata & model ONNX
    try:
        meta = load_metadata()
        session = get_onnx_session()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Preprocessing
    prep_start = time.perf_counter()
    input_tensor = preprocess_image(
        pil_image,
        img_size=meta["img_size"],
        mean=meta["mean"],
        std=meta["std"],
    )
    prep_ms = (time.perf_counter() - prep_start) * 1000.0

    # Inferensi ONNX Runtime
    inf_start = time.perf_counter()
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    logits = outputs[0][0]
    probs = softmax(logits)
    inf_ms = (time.perf_counter() - inf_start) * 1000.0

    # Susun respons terstruktur
    class_names = meta["class_names"]
    classes_info = meta["classes"]
    prob_list = []
    for idx, cls_name in enumerate(class_names):
        info = classes_info[cls_name]
        prob_list.append({
            "class_name": cls_name,
            "label": info["label"],
            "probability": round(float(probs[idx]), 4),
            "percentage": round(float(probs[idx]) * 100, 2),
            "bin_color": info["bin_color"],
            "recyclable": info["recyclable"],
        })

    prob_list.sort(key=lambda item: item["probability"], reverse=True)
    top = prob_list[0]
    top_info = classes_info[top["class_name"]]

    total_ms = (time.perf_counter() - total_start) * 1000.0

    return {
        "prediction": {
            "class_name": top["class_name"],
            "label": top_info["label"],
            "confidence": top["probability"],
            "confidence_percent": top["percentage"],
            "category": top_info["category"],
            "bin_name": top_info["bin_name"],
            "bin_color": top_info["bin_color"],
            "recyclable": top_info["recyclable"],
            "eco_tip": top_info["eco_tip"],
            "decomposition": top_info["decomposition"],
        },
        "probabilities": prob_list,
        "timing_ms": {
            "preprocessing": round(prep_ms, 2),
            "inference": round(inf_ms, 2),
            "total": round(total_ms, 2),
        },
        "image_info": {
            "filename": file.filename or "upload.jpg",
            "format": orig_format,
            "width": orig_width,
            "height": orig_height,
            "size_kb": round(len(raw_bytes) / 1024, 1),
        },
    }


# =========================================================
# 5. Serving File Statis (untuk mode lokal / non-Vercel)
# =========================================================
if PUBLIC_DIR.exists() and not os.getenv("VERCEL"):
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api.index:app", host="0.0.0.0", port=port, reload=True)
