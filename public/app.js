(() => {
  const HISTORY_KEY = "smartwaste_history_v1";
  const THEME_KEY = "smartwaste_theme";
  const RING_CIRCUMFERENCE = 2 * Math.PI * 42; // r=42

  // DOM References
  const htmlEl = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");
  const apiStatus = document.getElementById("apiStatus");
  const apiStatusText = apiStatus.querySelector(".status-text");

  const tabUpload = document.getElementById("tabUpload");
  const tabCamera = document.getElementById("tabCamera");
  const uploadPane = document.getElementById("uploadPane");
  const cameraPane = document.getElementById("cameraPane");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const previewWrapper = document.getElementById("previewWrapper");
  const previewImage = document.getElementById("previewImage");
  const clearImageBtn = document.getElementById("clearImageBtn");

  const cameraVideo = document.getElementById("cameraVideo");
  const cameraCanvas = document.getElementById("cameraCanvas");
  const cameraPlaceholder = document.getElementById("cameraPlaceholder");
  const startCameraBtn = document.getElementById("startCameraBtn");
  const captureBtn = document.getElementById("captureBtn");
  const stopCameraBtn = document.getElementById("stopCameraBtn");

  const predictBtn = document.getElementById("predictBtn");
  const predictSpinner = document.getElementById("predictSpinner");
  const predictBtnText = document.getElementById("predictBtnText");
  const errorBox = document.getElementById("errorBox");

  const resultEmpty = document.getElementById("resultEmpty");
  const resultContent = document.getElementById("resultContent");
  const timingBadge = document.getElementById("timingBadge");
  const verdictCard = document.getElementById("verdictCard");
  const verdictCategory = document.getElementById("verdictCategory");
  const verdictLabel = document.getElementById("verdictLabel");
  const verdictBin = document.getElementById("verdictBin");
  const verdictConfidence = document.getElementById("verdictConfidence");
  const ringFg = document.getElementById("ringFg");
  const verdictTip = document.getElementById("verdictTip");
  const verdictDecomp = document.getElementById("verdictDecomp");
  const verdictImageMeta = document.getElementById("verdictImageMeta");
  const probBars = document.getElementById("probBars");

  const historySection = document.getElementById("historySection");
  const historyList = document.getElementById("historyList");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  let selectedFile = null;
  let previewDataUrl = null;
  let cameraStream = null;

  // =========================================================
  // 1. Theme Management
  // =========================================================
  const savedTheme = localStorage.getItem(THEME_KEY);
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  htmlEl.dataset.theme = savedTheme || (prefersDark ? "dark" : "light");

  themeToggle.addEventListener("click", () => {
    const next = htmlEl.dataset.theme === "dark" ? "light" : "dark";
    htmlEl.dataset.theme = next;
    localStorage.setItem(THEME_KEY, next);
  });

  // =========================================================
  // 2. Helper UI
  // =========================================================
  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function setLoading(isLoading) {
    predictBtn.disabled = isLoading || !selectedFile;
    predictSpinner.classList.toggle("hidden", !isLoading);
    predictBtnText.textContent = isLoading ? "Menganalisis citra…" : "Klasifikasi Sekarang";
  }

  function setSelectedImage(file, dataUrl) {
    clearError();
    selectedFile = file;
    previewDataUrl = dataUrl;
    previewImage.src = dataUrl;
    dropzoneEmpty.classList.add("hidden");
    previewWrapper.classList.remove("hidden");
    predictBtn.disabled = false;
  }

  function clearSelectedImage() {
    selectedFile = null;
    previewDataUrl = null;
    fileInput.value = "";
    previewImage.removeAttribute("src");
    previewWrapper.classList.add("hidden");
    dropzoneEmpty.classList.remove("hidden");
    predictBtn.disabled = true;
    clearError();
  }

  function switchTab(mode) {
    const isUpload = mode === "upload";
    tabUpload.classList.toggle("active", isUpload);
    tabUpload.setAttribute("aria-selected", String(isUpload));
    tabCamera.classList.toggle("active", !isUpload);
    tabCamera.setAttribute("aria-selected", String(!isUpload));
    uploadPane.classList.toggle("hidden", !isUpload);
    cameraPane.classList.toggle("hidden", isUpload);
    if (isUpload) stopCamera();
  }

  // =========================================================
  // 3. Input Events (Upload, Drag & Drop, Samples, Camera)
  // =========================================================
  tabUpload.addEventListener("click", () => switchTab("upload"));
  tabCamera.addEventListener("click", () => switchTab("camera"));

  function handleFileObject(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("File harus berupa gambar (JPG, PNG, WEBP, atau BMP).");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError("Ukuran file melebihi batas maksimum 10 MB.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => setSelectedImage(file, reader.result);
    reader.readAsDataURL(file);
  }

  fileInput.addEventListener("change", (e) => handleFileObject(e.target.files[0]));

  clearImageBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    clearSelectedImage();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileObject(file);
  });

  // Sampel cepat
  document.querySelectorAll(".sample-card").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const url = btn.dataset.sample;
      const name = btn.dataset.name || "sample.jpg";
      try {
        switchTab("upload");
        clearError();
        const res = await fetch(url);
        if (!res.ok) throw new Error("Gambar sampel tidak ditemukan.");
        const blob = await res.blob();
        const file = new File([blob], name, { type: blob.type || "image/jpeg" });
        const reader = new FileReader();
        reader.onload = () => {
          setSelectedImage(file, reader.result);
          runPrediction();
        };
        reader.readAsDataURL(blob);
      } catch (err) {
        showError(err.message || "Gagal memuat gambar sampel.");
      }
    });
  });

  // Kamera
  async function startCamera() {
    clearError();
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      cameraVideo.srcObject = cameraStream;
      cameraPlaceholder.classList.add("hidden");
      startCameraBtn.classList.add("hidden");
      captureBtn.classList.remove("hidden");
      stopCameraBtn.classList.remove("hidden");
    } catch {
      showError("Tidak dapat mengakses kamera. Pastikan izin kamera sudah diaktifkan di browser.");
    }
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((t) => t.stop());
      cameraStream = null;
    }
    cameraVideo.srcObject = null;
    cameraPlaceholder.classList.remove("hidden");
    startCameraBtn.classList.remove("hidden");
    captureBtn.classList.add("hidden");
    stopCameraBtn.classList.add("hidden");
  }

  startCameraBtn.addEventListener("click", startCamera);
  stopCameraBtn.addEventListener("click", stopCamera);

  captureBtn.addEventListener("click", () => {
    if (!cameraStream) return;
    const w = cameraVideo.videoWidth || 640;
    const h = cameraVideo.videoHeight || 480;
    cameraCanvas.width = w;
    cameraCanvas.height = h;
    cameraCanvas.getContext("2d").drawImage(cameraVideo, 0, 0, w, h);
    const dataUrl = cameraCanvas.toDataURL("image/jpeg", 0.92);
    cameraCanvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `kamera-${Date.now()}.jpg`, { type: "image/jpeg" });
        switchTab("upload");
        setSelectedImage(file, dataUrl);
        runPrediction();
      },
      "image/jpeg",
      0.92
    );
  });

  // =========================================================
  // 4. Inferensi ke Backend FastAPI (/api/predict)
  // =========================================================
  async function runPrediction() {
    if (!selectedFile) return;
    clearError();
    setLoading(true);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || `Server mengembalikan error HTTP ${response.status}.`);
      }

      renderResult(data);
      saveHistoryItem(data);
    } catch (err) {
      showError(err.message || "Gagal terhubung ke server prediksi. Pastikan backend API sedang aktif.");
    } finally {
      setLoading(false);
    }
  }

  predictBtn.addEventListener("click", runPrediction);

  function renderResult(data) {
    const pred = data.prediction;
    const probs = data.probabilities || [];
    const timing = data.timing_ms || {};
    const imgInfo = data.image_info || {};

    resultEmpty.classList.add("hidden");
    resultContent.classList.remove("hidden");

    verdictCard.style.borderLeftColor = pred.bin_color;
    verdictCategory.textContent = pred.category;
    verdictCategory.style.color = pred.bin_color;
    verdictCategory.style.background = `${pred.bin_color}1a`;
    verdictLabel.textContent = pred.label;
    verdictBin.textContent = `Buang ke: ${pred.bin_name}`;
    verdictConfidence.textContent = `${pred.confidence_percent.toFixed(1)}%`;
    verdictTip.textContent = pred.eco_tip;
    verdictDecomp.textContent = pred.decomposition;
    verdictImageMeta.textContent = `${imgInfo.width}×${imgInfo.height} · ${imgInfo.size_kb} KB`;

    timingBadge.textContent = `ONNX ${timing.inference} ms · Total ${timing.total} ms`;
    timingBadge.classList.remove("hidden");

    // Animate confidence ring
    const offset = RING_CIRCUMFERENCE * (1 - pred.confidence);
    ringFg.style.stroke = pred.bin_color;
    ringFg.style.strokeDasharray = String(RING_CIRCUMFERENCE);
    requestAnimationFrame(() => {
      ringFg.style.strokeDashoffset = String(offset);
    });

    // Render probability bars
    probBars.innerHTML = "";
    probs.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <div class="prob-row-top">
          <span>${item.label}</span>
          <span>${item.percentage.toFixed(2)}%</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="background:${idx === 0 ? item.bin_color : "var(--text-soft)"}; opacity:${idx === 0 ? "1" : "0.45"}"></div>
        </div>
      `;
      probBars.appendChild(row);
      const fill = row.querySelector(".prob-fill");
      requestAnimationFrame(() => {
        fill.style.width = `${Math.max(item.percentage, 1)}%`;
      });
    });
  }

  // =========================================================
  // 5. Riwayat Prediksi Lokal (localStorage)
  // =========================================================
  function createThumbnail(dataUrl) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = 96;
        c.height = 96;
        const ctx = c.getContext("2d");
        const side = Math.min(img.width, img.height);
        ctx.drawImage(img, (img.width - side) / 2, (img.height - side) / 2, side, side, 0, 0, 96, 96);
        resolve(c.toDataURL("image/jpeg", 0.7));
      };
      img.onerror = () => resolve("");
      img.src = dataUrl;
    });
  }

  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function renderHistory() {
    const items = loadHistory();
    if (!items.length) {
      historySection.classList.add("hidden");
      return;
    }
    historySection.classList.remove("hidden");
    historyList.innerHTML = items
      .map(
        (it) => `
        <div class="history-item">
          <img src="${it.thumb}" alt="${it.label}" />
          <div class="history-meta">
            <strong>${it.label}</strong>
            <span>${it.confidence}% · ${it.time}</span>
          </div>
        </div>`
      )
      .join("");
  }

  async function saveHistoryItem(data) {
    if (!previewDataUrl) return;
    const thumb = await createThumbnail(previewDataUrl);
    const items = loadHistory();
    items.unshift({
      label: data.prediction.label,
      confidence: data.prediction.confidence_percent.toFixed(1),
      time: new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit" }),
      thumb,
    });
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 6)));
    renderHistory();
  }

  clearHistoryBtn.addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  });

  // =========================================================
  // 6. Cek Status API & Muat Metrik Evaluasi Model
  // =========================================================
  async function initBackendInfo() {
    try {
      const healthRes = await fetch("/api/health");
      const health = await healthRes.json();
      if (healthRes.ok && health.status === "ok") {
        apiStatus.classList.add("online");
        apiStatusText.textContent = "API Online";
        if (health.model_size_mb != null) {
          document.getElementById("statSize").textContent = `${health.model_size_mb} MB`;
        }
      } else {
        apiStatus.classList.add("offline");
        apiStatusText.textContent = "Model Belum Siap";
      }
    } catch {
      apiStatus.classList.add("offline");
      apiStatusText.textContent = "API Offline";
    }

    try {
      const infoRes = await fetch("/api/model-info");
      if (!infoRes.ok) return;
      const meta = await infoRes.json();
      const metrics = meta.metrics || {};

      const testAcc = `${(metrics.test_accuracy * 100).toFixed(1)}%`;
      const valAcc = `${(metrics.best_val_accuracy * 100).toFixed(1)}%`;
      const macroF1 = `${(metrics.macro_f1 * 100).toFixed(1)}%`;

      document.getElementById("statAcc").textContent = testAcc;
      document.getElementById("statClasses").textContent = String(meta.class_names.length);
      document.getElementById("statSize").textContent = `${meta.model_sizes_mb.onnx} MB`;

      document.getElementById("mTestAcc").textContent = testAcc;
      document.getElementById("mValAcc").textContent = valAcc;
      document.getElementById("mMacroF1").textContent = macroF1;
      document.getElementById("mDataset").textContent = `${meta.total_images.toLocaleString("id-ID")} foto`;

      const tbody = document.getElementById("perClassTableBody");
      tbody.innerHTML = meta.class_names
        .map((clsName) => {
          const info = meta.classes[clsName];
          const m = metrics.per_class[clsName];
          return `
            <tr>
              <td><span class="color-dot" style="background:${info.bin_color}"></span><strong>${info.label}</strong></td>
              <td>${info.bin_name}</td>
              <td>${(m.precision * 100).toFixed(1)}%</td>
              <td>${(m.recall * 100).toFixed(1)}%</td>
              <td><strong>${(m.f1_score * 100).toFixed(1)}%</strong></td>
              <td>${m.support}</td>
            </tr>
          `;
        })
        .join("");
    } catch {
      document.getElementById("perClassTableBody").innerHTML =
        '<tr><td colspan="6" class="table-loading">Metrik belum tersedia. Jalankan train.py untuk menghasilkan model & metadata.</td></tr>';
    }
  }

  renderHistory();
  initBackendInfo();
})();
