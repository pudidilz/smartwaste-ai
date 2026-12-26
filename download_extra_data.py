"""
Mengunduh tambahan citra sampah dunia nyata (berbagai jenis plastik: kantong kresek,
kemasan, cup, wadah warna, dll.) dari Hugging Face dataset:
  omasteam/waste-garbage-management-dataset

Setiap citra otomatis di-resize (maks 320 px) & dideduplikasi terhadap TrashNet
menggunakan hash MD5 piksel thumbnail 32x32 agar bebas kebocoran data train/test.
"""

import concurrent.futures
import hashlib
import io
import json
import random
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRASHNET_DIR = DATA_DIR / "dataset-resized"
EXTRA_DIR = DATA_DIR / "extra-diverse"

HF_API_URL = "https://huggingface.co/api/datasets/omasteam/waste-garbage-management-dataset"
HF_RAW_BASE = "https://huggingface.co/datasets/omasteam/waste-garbage-management-dataset/resolve/main/"

# Target jumlah foto BARU (unik, di luar TrashNet) per kelas
# Plastik diberi porsi paling besar agar mengenali plastik non-botol dengan baik
TARGETS = {
    "cardboard": 650,
    "glass": 650,
    "metal": 650,
    "paper": 650,
    "plastic": 950,
    "trash": 700,
}

MAX_WORKERS = 16


def image_fingerprint(img: Image.Image) -> str:
    thumb = img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    return hashlib.md5(thumb.tobytes()).hexdigest()


def load_existing_hashes() -> set[str]:
    hashes = set()
    for root in (TRASHNET_DIR, EXTRA_DIR):
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                try:
                    with Image.open(p) as im:
                        hashes.add(image_fingerprint(im))
                except Exception:
                    pass
    return hashes


def download_and_process(args):
    rfilename, out_path = args
    url = HF_RAW_BASE + rfilename
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            fp = image_fingerprint(im)
            im.thumbnail((320, 320), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=88)
            return rfilename, fp, buf.getvalue(), out_path
    except Exception:
        return rfilename, None, None, out_path


def main():
    t0 = time.time()
    random.seed(SEED)
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] Menghitung fingerprint gambar yang sudah ada (TrashNet + Extra)...")
    seen_hashes = load_existing_hashes()
    print(f"[INFO] Fingerprint awal: {len(seen_hashes)}")

    print("[INFO] Mengambil daftar file dari Hugging Face Hub...")
    meta = json.loads(urllib.request.urlopen(HF_API_URL, timeout=30).read().decode())
    by_class: dict[str, list[str]] = {c: [] for c in TARGETS}
    for s in meta["siblings"]:
        rf = s["rfilename"]
        if "/" not in rf:
            continue
        cls_name = rf.split("/")[0].lower()
        if cls_name in by_class and rf.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            by_class[cls_name].append(rf)

    total_saved = 0
    for cls_name, target_new in TARGETS.items():
        cls_dir = EXTRA_DIR / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing_in_cls = len(list(cls_dir.glob("*.jpg")))
        need = max(0, target_new - existing_in_cls)
        if need == 0:
            print(f"[SKIP] {cls_name}: sudah ada {existing_in_cls} gambar baru")
            continue

        candidates = by_class[cls_name][:]
        random.shuffle(candidates)
        # Ambil lebih banyak kandidat untuk antisipasi duplikat/rusak
        batch = [(rf, cls_dir / f"hf_{Path(rf).stem}.jpg") for rf in candidates[: int(need * 1.45)]]

        saved = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for rf, fp, jpeg_bytes, out_path in ex.map(download_and_process, batch):
                if saved >= need:
                    break
                if not jpeg_bytes or not fp or fp in seen_hashes:
                    continue
                seen_hashes.add(fp)
                out_path.write_bytes(jpeg_bytes)
                saved += 1

        total_saved += saved
        print(f"[DONE] {cls_name:10s}: +{saved} gambar baru (total ekstra: {existing_in_cls + saved})")

    print(f"\n[SELESAI] Total gambar baru unik tersimpan: {total_saved} dalam {time.time() - t0:.1f} detik")


if __name__ == "__main__":
    main()
