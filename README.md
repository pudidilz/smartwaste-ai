# SmartWaste AI — Klasifikasi Jenis Sampah Berbasis Deep Learning (CNN + ONNX + FastAPI)

Aplikasi web publik berbasis **Deep Learning (Computer Vision)** untuk mengklasifikasikan foto sampah ke dalam **6 kategori** secara *real-time*, lengkap dengan rekomendasi tempat sampah dan estimasi waktu urai.

Model **MobileNetV3-Small (v2)** dilatih sendiri menggunakan **PyTorch** pada **6.549 citra dunia nyata** (gabungan **TrashNet** 2.527 citra + **Diverse Real-World Waste** 4.022 citra unik dari Hugging Face), disimpan sebagai bobot `.pt` sekaligus diekspor ke format **`.onnx`** (4,11 MB) agar inferensi di backend **FastAPI + ONNX Runtime** berjalan sangat cepat dan ringan di **Vercel Serverless Functions**.

---

## Live Demo & Repository
- **Website Publik (Vercel HTTPS):** https://smartwaste-ai-zeta.vercel.app
- **Repository GitHub:** https://github.com/pudidilz/smartwaste-ai

---

## 1. Performa & Evaluasi Model (v2)

Model dilatih dengan strategi **Transfer Learning + Fine-Tuning 2 Tahap** (stratified split **80% Train / 10% Val / 10% Test**, `seed=42`, *class weighting*, *label smoothing* `0.05`, `AdamW` + `CosineAnnealingLR`, serta augmentasi dunia nyata: `RandomPerspective`, `RandomErasing`, `ColorJitter`, dan `RandomResizedCrop`).

| Metrik | Nilai |
|---|---|
| Arsitektur | MobileNetV3-Small v2 (Custom Classification Head, unfreeze `features[4:]`) |
| Dataset | TrashNet (2.527) + `omasteam/waste-garbage-management-dataset` (4.022 unik) — **6.549 citra** |
| Pembagian Data | 5.239 Train · 655 Validasi · 655 Test |
| **Best Validation Accuracy** | **85,19%** |
| **Test Accuracy** | **86,72%** *(655 citra uji dunia nyata)* |
| **Macro F1-Score** | **86,35%** |
| **Weighted F1-Score** | **86,72%** |
| Selisih PyTorch vs ONNX Runtime | `0.000002` (terverifikasi identik) |
| Ukuran Bobot Model | `best_model.pt`: **4,22 MB** · `classifier.onnx`: **4,11 MB** |
| Durasi Training (CPU) | 2.250 detik (~37,5 menit) |

### Metrik per Kelas (Test Set — 655 Citra)

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Kardus (`cardboard`) | 91,5% | 92,4% | **91,9%** | 105 |
| Kaca (`glass`) | 88,9% | 90,4% | **89,7%** | 115 |
| Logam (`metal`) | 78,6% | 90,7% | **84,2%** | 97 |
| Kertas (`paper`) | 86,2% | 89,1% | **87,6%** | 119 |
| Plastik (`plastic`) | **94,1%** | 78,3% | **85,5%** | 143 |
| Residu / Umum (`trash`) | 78,2% | 80,3% | **79,2%** | 76 |

### Peningkatan Iterasi Model (v1 → v2)
Pada versi v1 (TrashNet saja, 2.527 citra latar putih), plastik non-botol sering terdeteksi sebagai `paper` karena bias dataset. Setelah menambahkan **4.022 foto dunia nyata unik** (termasuk **+950 foto plastik beragam**) dan deduplikasi MD5:
- **Residu / Umum (`trash`) F1-Score** naik dari **74,1% → 79,2%** (data uji naik 5,8× dari 13 → 76 citra).
- **Plastik Precision** naik dari **90,9% → 94,1%**; dari **143 citra uji plastik**, hanya **1 citra (0,7%)** yang salah diklasifikasikan sebagai **Kertas**.
- Generalisasi pada foto dengan latar belakang ramai jauh lebih baik dibandingkan TrashNet saja.

### Visualisasi Training & Confusion Matrix

![Kurva Loss dan Akurasi Training](model/training_curves.png)

![Confusion Matrix Test Set](model/confusion_matrix.png)

---

## 2. Arsitektur Sistem & Alur Jaringan

Aplikasi memisahkan **Frontend statis** (`public/`) yang dilayani lewat CDN global dan **Backend REST API** (`api/index.py`) berbasis FastAPI + ONNX Runtime.

```mermaid
flowchart LR
    U["User Browser\n(HTML/CSS/JS)"] -->|"1. HTTPS POST /api/predict\n(multipart/form-data)"| E["Vercel Edge CDN\n(Port 443 TLS)"]
    E -->|"2. Static files (/)"| S["public/\nindex.html, styles.css, app.js"]
    E -->|"3. Serverless route (/api/*)"| F["FastAPI\napi/index.py"]
    F -->|"4. Validasi & Preprocessing\n(Pillow + NumPy)"| P["Tensor Float32\n(1, 3, 224, 224)"]
    P -->|"5. InferenceSession.run()"| O["ONNX Runtime\nmodel/classifier.onnx"]
    O -->|"6. Logits -> Softmax"| R["JSON Response\n(label, confidence, timing, eco_tip)"]
    R -->|"7. Render UI Real-Time"| U
```

### Konsep Jaringan yang Diterapkan
- **HTTP `GET` vs `POST`:**
  - `GET /` → Mengambil halaman web statis (`index.html`, `styles.css`, `app.js`).
  - `GET /api/health` → Mengecek status server, ukuran file `.onnx`, dan status pemuatan model.
  - `GET /api/model-info` → Mengambil `metadata.json` (metrik akurasi, F1-score per kelas, daftar kategori).
  - `POST /api/predict` → Mengirim file citra menggunakan `multipart/form-data` untuk dianalisis oleh model CNN.
- **Port Binding Server:**
  - Saat berjalan lokal, Uvicorn melakukan *binding* ke `0.0.0.0:8000` (atau port dari environment variable `PORT`), sehingga menerima koneksi TCP pada port tersebut.
  - Saat di-deploy ke **Vercel**, Vercel menangani terminasi TLS/HTTPS (port `443`) di *Edge Network* dan meneruskan request `/api/*` secara otomatis ke *Python Serverless Function* (`api/index.py`).
- **Optimasi Deployment Serverless:**
  - Training dilakukan dengan PyTorch (`requirements-train.txt`), namun inferensi produksi cukup memakai `fastapi`, `python-multipart`, `onnxruntime`, `numpy`, dan `pillow` (`requirements.txt`).
  - `vercel.json` menggunakan `excludeFiles` untuk tidak menyertakan `data/`, `train.py`, dan `best_model.pt` ke dalam *bundle* serverless sehingga ukuran fungsi jauh di bawah batas 500 MB Vercel.

---

## 3. Fitur Utama Website

1. **Upload Gambar (Drag & Drop / File Picker):** Mendukung JPG, JPEG, PNG, WEBP, dan BMP (maks. 10 MB) dengan validasi di sisi klien maupun server.
2. **Capture Kamera Langsung:** Mengambil foto sampah langsung melalui webcam/kamera HP menggunakan WebRTC (`navigator.mediaDevices.getUserMedia`).
3. **6 Gambar Sampel Instan:** Thumbnail sampel asli dari *test set* untuk pengujian 1-klik saat demo/review.
4. **Hasil Prediksi Real-Time Lengkap:**
   - Label kelas, kategori daur ulang, dan rekomendasi warna tong sampah.
   - *Confidence ring* animasi beserta bar distribusi probabilitas Softmax untuk semua 6 kelas.
   - Panduan pengelolaan (*eco-tip*), estimasi waktu urai, resolusi gambar, serta latensi *preprocessing* & inferensi ONNX (`ms`).
5. **Riwayat Prediksi Sesi:** Tersimpan di `localStorage` browser (maks. 6 prediksi terakhir).
6. **Dashboard Transparansi Model:** Menampilkan akurasi, F1-score, dan tabel metrik per kelas secara dinamis dari `GET /api/model-info`.
7. **Mode Gelap & Terang (Dark / Light Theme):** Mengikuti preferensi OS dan tersimpan di `localStorage`.

---

## 4. Bedah Kode Inti

### A. Preprocessing Citra (`api/index.py` — `preprocess_image`)
Replikasi akurat dari `torchvision.transforms` evaluasi training **tanpa** membutuhkan PyTorch di server produksi:

```python
def preprocess_image(image: Image.Image, img_size: int, mean: list[float], std: list[float]) -> np.ndarray:
    img = ImageOps.exif_transpose(image).convert("RGB")
    target_short = 256
    w, h = img.size
    if w < h:
        new_w, new_h = target_short, int(round(h * (target_short / w)))
    else:
        new_h, new_w = target_short, int(round(w * (target_short / h)))
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    left, top = (new_w - img_size) // 2, (new_h - img_size) // 2
    img = img.crop((left, top, left + img_size, top + img_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, np.float32).reshape(1, 1, 3)) / np.asarray(std, np.float32).reshape(1, 1, 3)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :], dtype=np.float32)
```

### B. Pemuatan & Inferensi Model ONNX (`api/index.py`)
Model dimuat **satu kali** ke memori global (*singleton pattern*) agar request berikutnya di *warm container* berjalan sangat cepat:

```python
def get_onnx_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session

# Di dalam endpoint POST /api/predict:
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: input_tensor})
probs = softmax(outputs[0][0])
```

### C. Routing REST API (`api/index.py`) & Deployment Vercel (`vercel.json`)
- `@app.get("/api/health")` — Health check API & model.
- `@app.get("/api/model-info")` — Mengirim metadata dan metrik evaluasi model.
- `@app.post("/api/predict")` — Validasi file, *preprocessing*, inferensi ONNX, dan format respons JSON.
- Pada mode lokal, `app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True))` melayani folder `public/`.
- Pada Vercel, preset FastAPI *zero-config* otomatis meneruskan seluruh rute `/api/*` (dengan path asli utuh) ke `api/index.py`, sementara file di `public/` disajikan langsung oleh Edge CDN.

---

## 5. Struktur Proyek

```text
smartwaste-ai/
├── api/
│   └── index.py              # Backend REST API (FastAPI + ONNX Runtime)
├── model/
│   ├── best_model.pt         # Bobot model hasil training PyTorch (4,22 MB)
│   ├── classifier.onnx       # Model ekspor ONNX untuk produksi (4,11 MB)
│   ├── metadata.json         # Label kelas, parameter preprocessing, & metrik
│   ├── training_curves.png   # Grafik loss & akurasi per epoch
│   └── confusion_matrix.png  # Confusion matrix pada test set
├── public/
│   ├── index.html            # Antarmuka web utama
│   ├── styles.css            # Design system responsif + dark/light mode
│   ├── app.js                # Logika upload, kamera, fetch API, & visualisasi
│   └── samples/              # 6 foto sampel asli dari test set
├── download_extra_data.py    # Skrip unduh & deduplikasi data dunia nyata (Hugging Face)
├── train.py                  # Skrip unduh dataset, training CNN, evaluasi, & ekspor ONNX
├── requirements.txt          # Dependensi produksi ringan (untuk Vercel)
├── requirements-train.txt    # Dependensi training lengkap (PyTorch, sklearn, dll.)
├── vercel.json               # Konfigurasi routing & bundle Vercel
└── README.md                 # Dokumentasi proyek
```

---

## 6. Cara Menjalankan di Lokal

```bash
# 1. Masuk ke folder proyek & buat virtual environment
cd smartwaste-ai
python -m venv .venv
.\.venv\Scripts\activate   # Windows (Linux/macOS: source .venv/bin/activate)

# 2. Instal dependensi server ringan
pip install -r requirements.txt

# 3. Jalankan server FastAPI
uvicorn api.index:app --host 0.0.0.0 --port 8000 --reload
```

Buka `http://127.0.0.1:8000` di browser (dokumentasi Swagger tersedia di `http://127.0.0.1:8000/docs`).

*(Opsional — melatih ulang model dari awal:)*
```bash
pip install -r requirements-train.txt
python train.py
```

---

## 7. Panduan Deployment ke Vercel (HTTPS Publik)

1. Push folder `smartwaste-ai/` ke repository GitHub baru:
   ```bash
   git init
   git add .
   git commit -m "Initial commit SmartWaste AI"
   git branch -M main
   git remote add origin https://github.com/<username>/smartwaste-ai.git
   git push -u origin main
   ```
2. Buka [vercel.com](https://vercel.com), pilih **Add New Project**, hubungkan akun GitHub, dan pilih repository `smartwaste-ai`.
3. Biarkan pengaturan default lalu klik **Deploy**.
4. Setelah selesai, Vercel memberikan URL publik HTTPS seperti `https://smartwaste-ai.vercel.app`. Verifikasi `/api/health` dan uji prediksi gambar secara langsung.

---

## Lisensi & Sumber Data
- Dataset 1: **TrashNet** oleh Gary Thung & Mindy Yang ([huggingface.co/datasets/garythung/trashnet](https://huggingface.co/datasets/garythung/trashnet)).
- Dataset 2: **Waste / Garbage Management Dataset** ([huggingface.co/datasets/omasteam/waste-garbage-management-dataset](https://huggingface.co/datasets/omasteam/waste-garbage-management-dataset)).
- Backbone Pra-latih: `MobileNetV3-Small` dari `torchvision`.
