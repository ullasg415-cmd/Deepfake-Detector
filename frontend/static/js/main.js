const form = document.querySelector("#analyze-form");
const fileInput = document.querySelector("#image-file");
const fileName = document.querySelector("#file-name");
const filePicker = document.querySelector("#file-picker");
const uploadWorkspace = document.querySelector("#upload-workspace");
const previewPanel = document.querySelector("#image-preview-panel");
const selectedFileName = document.querySelector("#selected-file-name");
const selectedFileFormat = document.querySelector("#selected-file-format");
const selectedFileSize = document.querySelector("#selected-file-size");
const analysisStatus = document.querySelector("#analysis-status");
const changeImageButton = document.querySelector("#change-image-button");
const analyzeButton = document.querySelector("#analyze-button");
const removeImageButton = document.querySelector("#remove-image-button");
const loadingMessage = document.querySelector("#loading-message");
const errorMessage = document.querySelector("#error-message");
const results = document.querySelector("#results");
const predictionLabel = document.querySelector("#prediction-label");
const confidenceValue = document.querySelector("#confidence-value");
const gaugeProgress = document.querySelector("#gauge-progress");
const verdictCard = document.querySelector("#verdict-card");
const verdictSummary = document.querySelector("#verdict-summary");
const resultFileFormat = document.querySelector("#result-file-format");
const resultFileName = document.querySelector("#result-file-name");
const resultFileSize = document.querySelector("#result-file-size");
const analyseAnotherButton = document.querySelector("#analyse-another-button");
const previewOriginalImage = document.querySelector("#preview-original-image");
const originalImage = document.querySelector("#original-image");
const heatmapImage = document.querySelector("#heatmap-image");
const forensicHeatmapImage = document.querySelector("#forensic-heatmap-image");
const spatialOriginalImage = document.querySelector("#spatial-original-image");
const forensicOriginalImage = document.querySelector("#forensic-original-image");
const themeToggle = document.querySelector("#theme-toggle");
let originalObjectUrl = null;
const latestHeatmapUrls = { spatial: null, forensic: null };

const storedTheme = localStorage.getItem("deepfake-detector-theme");
const preferredTheme = window.matchMedia("(prefers-color-scheme: light)").matches
  ? "light"
  : "dark";
applyTheme(storedTheme || preferredTheme);

themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(nextTheme);
  localStorage.setItem("deepfake-detector-theme", nextTheme);
});

function applyTheme(theme) {
  const resolvedTheme = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = resolvedTheme;
  themeToggle.setAttribute(
    "aria-label",
    resolvedTheme === "dark" ? "Switch to light theme" : "Switch to dark theme",
  );
  document.querySelector('meta[name="theme-color"]')?.setAttribute(
    "content",
    resolvedTheme === "dark" ? "#07111f" : "#f3f7fb",
  );
}

fileInput.addEventListener("change", () => {
  const selectedFile = fileInput.files[0];
  updateSelectedFile(selectedFile);
});

["dragenter", "dragover"].forEach((eventName) => {
  filePicker.addEventListener(eventName, (event) => {
    event.preventDefault();
  });
});

filePicker.addEventListener("dragenter", (event) => {
  event.preventDefault();
  filePicker.classList.add("is-dragging");
});

filePicker.addEventListener("dragover", (event) => {
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});

filePicker.addEventListener("dragleave", (event) => {
  if (!filePicker.contains(event.relatedTarget)) {
    filePicker.classList.remove("is-dragging");
  }
});

filePicker.addEventListener("drop", (event) => {
  event.preventDefault();
  filePicker.classList.remove("is-dragging");
  const droppedFile = event.dataTransfer.files[0];
  if (!droppedFile) return;

  const transfer = new DataTransfer();
  transfer.items.add(droppedFile);
  fileInput.files = transfer.files;
  updateSelectedFile(droppedFile);
});

removeImageButton.addEventListener("click", resetImage);
changeImageButton.addEventListener("click", () => fileInput.click());
analyseAnotherButton.addEventListener("click", () => {
  resetImage();
  document.querySelector("#upload-heading")?.scrollIntoView({ behavior: "smooth", block: "start" });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    showError("Please choose an image file first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  setLoading(true);
  hideError();
  results.hidden = true;

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.error || `Request failed (${response.status}).`);
    }
    renderResult(payload);
  } catch (error) {
    showError(error.message || "The analysis could not be completed.");
  } finally {
    setLoading(false);
  }
});

function updateSelectedFile(selectedFile) {
  fileName.textContent = selectedFile?.name
    || "Supported formats: JPG, JPEG, PNG or WEBP";

  if (originalObjectUrl) {
    URL.revokeObjectURL(originalObjectUrl);
    originalObjectUrl = null;
  }

  if (selectedFile) {
    originalObjectUrl = URL.createObjectURL(selectedFile);
    previewOriginalImage.src = originalObjectUrl;
    originalImage.src = originalObjectUrl;
    spatialOriginalImage.src = originalObjectUrl;
    forensicOriginalImage.src = originalObjectUrl;
    selectedFileName.textContent = selectedFile.name;
    selectedFileFormat.textContent = getFileFormat(selectedFile);
    selectedFileSize.textContent = formatFileSize(selectedFile.size);
    filePicker.hidden = true;
    previewPanel.hidden = false;
    uploadWorkspace.classList.add("has-preview");
    previewPanel.classList.remove("preview-enter");
    void previewPanel.offsetWidth;
    previewPanel.classList.add("preview-enter");
  } else {
    previewOriginalImage.removeAttribute("src");
    originalImage.removeAttribute("src");
    spatialOriginalImage.removeAttribute("src");
    forensicOriginalImage.removeAttribute("src");
    filePicker.hidden = false;
    previewPanel.hidden = true;
    uploadWorkspace.classList.remove("has-preview");
    selectedFileName.textContent = "—";
    selectedFileFormat.textContent = "—";
    selectedFileSize.textContent = "—";
  }

  analyzeButton.disabled = !selectedFile;
}

function getFileFormat(file) {
  const extension = file.name.includes(".")
    ? file.name.split(".").pop().toUpperCase()
    : "";
  if (extension) return extension;

  const mimeSubtype = file.type.split("/")[1] || "";
  return mimeSubtype ? mimeSubtype.toUpperCase() : "Unknown";
}

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function resetImage() {
  fileInput.value = "";
  updateSelectedFile(null);
  hideError();
  results.hidden = true;
}

function setLoading(isLoading) {
  loadingMessage.hidden = !isLoading;
  analysisStatus.hidden = !isLoading;
  analyzeButton.disabled = isLoading || !fileInput.files[0];
  changeImageButton.disabled = isLoading;
  removeImageButton.disabled = isLoading;
  fileInput.disabled = isLoading;
  analyzeButton.querySelector("span").textContent = isLoading
    ? "Processing image"
    : "Analyse Image";
  uploadWorkspace.classList.toggle("is-analyzing", isLoading);
  previewPanel.classList.toggle("is-analyzing", isLoading);
  previewPanel.setAttribute("aria-busy", String(isLoading));
}

function renderResult(payload) {
  const label = String(payload.label || "").toUpperCase();
  const rawConfidence = Number(payload.confidence);
  const confidence = Number.isFinite(rawConfidence)
    ? Math.min(1, Math.max(0, rawConfidence))
    : 0;
  const confidencePercent = `${(confidence * 100).toFixed(1)}%`;

  predictionLabel.textContent = label;
  predictionLabel.className = `prediction-badge ${label.toLowerCase()}`;
  verdictCard.className = `verdict-card verdict-${label.toLowerCase()}`;
  verdictSummary.textContent = label === "FAKE"
    ? "The existing model classified this image as fake using the current prediction threshold."
    : "The existing model classified this image as real using the current prediction threshold.";

  confidenceValue.textContent = confidencePercent;
  gaugeProgress.style.setProperty("--gauge-progress", String(confidence * 458.6));
  gaugeProgress.classList.remove("gauge-animate");
  void gaugeProgress.getBoundingClientRect();
  gaugeProgress.classList.add("gauge-animate");

  if (fileInput.files[0]) {
    const selectedFile = fileInput.files[0];
    resultFileName.textContent = selectedFile.name;
    resultFileFormat.textContent = getFileFormat(selectedFile);
    resultFileSize.textContent = formatFileSize(selectedFile.size);
  }

  setHeatmapSource(heatmapImage, payload.heatmap_url);
  setHeatmapSource(forensicHeatmapImage, payload.forensic_heatmap_url);
  latestHeatmapUrls.spatial = payload.heatmap_url;
  latestHeatmapUrls.forensic = payload.forensic_heatmap_url;
  results.hidden = false;
  results.classList.remove("results-enter");
  void results.offsetWidth;
  results.classList.add("results-enter");
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

const visualisationGrid = document.querySelector("#visualisation-grid");
const comparisonModeButtons = document.querySelectorAll("[data-compare-mode]");
const inspectionButtons = document.querySelectorAll("[data-inspect]");
const inspectionDialog = document.querySelector("#inspection-dialog");
const inspectionClose = document.querySelector("#inspection-close");
const inspectionStage = document.querySelector("#inspection-stage");
const inspectionOriginal = document.querySelector("#inspection-original");
const inspectionEvidence = document.querySelector("#inspection-evidence");
const inspectionTitle = document.querySelector("#inspection-title");
const inspectionLabel = document.querySelector("#inspection-label");
const zoomValue = document.querySelector("#zoom-value");
const zoomInButton = document.querySelector("#zoom-in-button");
const zoomOutButton = document.querySelector("#zoom-out-button");
const inspectionResetButton = document.querySelector("#inspection-reset-button");
let inspectionZoom = 1;

comparisonModeButtons.forEach((button) => {
  button.addEventListener("click", () => {
    const mode = button.dataset.compareMode;
    comparisonModeButtons.forEach((item) => {
      const isActive = item === button;
      item.classList.toggle("active", isActive);
      item.setAttribute("aria-pressed", String(isActive));
    });
    visualisationGrid.dataset.view = mode;
  });
});

inspectionButtons.forEach((button) => {
  button.addEventListener("click", () => {
    const branch = button.dataset.inspect;
    openInspection(branch);
  });
});

function openInspection(branch) {
  const isSpatial = branch === "spatial";
  inspectionOriginal.src = originalObjectUrl || "";
  inspectionEvidence.src = isSpatial
    ? latestHeatmapUrls.spatial || ""
    : latestHeatmapUrls.forensic || "";
  inspectionTitle.textContent = isSpatial ? "Spatial heatmap inspection" : "Forensic heatmap inspection";
  inspectionLabel.textContent = isSpatial ? "Original / Spatial heatmap" : "Original / Forensic heatmap";
  resetInspection();
  if (typeof inspectionDialog.showModal === "function") {
    inspectionDialog.showModal();
  } else {
    inspectionDialog.setAttribute("open", "");
  }
}

function resetInspection() {
  inspectionZoom = 1;
  inspectionStage.style.setProperty("--inspection-zoom", "1");
  zoomValue.textContent = "100%";
}

function setInspectionZoom(nextZoom) {
  inspectionZoom = Math.min(2.5, Math.max(0.75, nextZoom));
  inspectionStage.style.setProperty("--inspection-zoom", String(inspectionZoom));
  zoomValue.textContent = `${Math.round(inspectionZoom * 100)}%`;
}

zoomInButton.addEventListener("click", () => setInspectionZoom(inspectionZoom + 0.25));
zoomOutButton.addEventListener("click", () => setInspectionZoom(inspectionZoom - 0.25));
inspectionResetButton.addEventListener("click", resetInspection);
function closeInspection() {
  resetInspection();
  if (typeof inspectionDialog.close === "function") {
    inspectionDialog.close();
  } else {
    inspectionDialog.removeAttribute("open");
  }
}

inspectionClose.addEventListener("click", closeInspection);
inspectionDialog.addEventListener("click", (event) => {
  if (event.target === inspectionDialog) closeInspection();
});
inspectionDialog.addEventListener("cancel", () => {
  resetInspection();
});

function setHeatmapSource(imageElement, url) {
  imageElement.removeAttribute("src");
  imageElement.hidden = false;
  if (typeof url === "string" && url.trim()) {
    imageElement.src = url;
  } else {
    imageElement.hidden = true;
  }
}

const historyStatus = document.querySelector("#history-status");
const historyList = document.querySelector("#history-list");
const historyLoadMore = document.querySelector("#history-load-more");
const historyRefreshButton = document.querySelector("#history-refresh-button");
const historyDialog = document.querySelector("#history-dialog");
const historyDialogClose = document.querySelector("#history-dialog-close");
const historyDetail = document.querySelector("#history-detail");
let historyOffset = 0;
let historyHasMore = false;

async function loadHistory(reset = false) {
  if (reset) {
    historyOffset = 0;
    historyList.replaceChildren();
  }
  historyStatus.textContent = "Loading history...";
  try {
    const response = await fetch(`/api/history?limit=20&offset=${historyOffset}`);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.error || "History could not be loaded.");
    const items = Array.isArray(payload.items) ? payload.items : [];
    historyStatus.textContent = items.length
      ? `${payload.total} saved analysis record${payload.total === 1 ? "" : "s"}`
      : "No saved analysis records yet.";
    items.forEach(renderHistoryItem);
    historyOffset += items.length;
    historyHasMore = historyOffset < Number(payload.total || 0);
    historyLoadMore.hidden = !historyHasMore;
  } catch (error) {
    historyStatus.textContent = error.message || "History could not be loaded.";
  }
}

function formatAuditTimestamp(timestamp) {
  const date = new Date(timestamp);
  return Number.isNaN(date.getTime())
    ? String(timestamp)
    : date.toLocaleString();
}

function renderHistoryItem(item) {
  const article = document.createElement("article");
  article.className = "history-item";
  const label = String(item.predicted_label || "").toUpperCase();
  const fakeProbability = Number(item.confidence);
  const displayConfidence = Number.isFinite(fakeProbability)
    ? `${(fakeProbability * 100).toFixed(1)}%`
    : "—";

  article.innerHTML = `
    <div class="history-item-main">
      <span class="history-label ${label.toLowerCase()}">${label || "UNKNOWN"}</span>
      <div>
        <strong>${displayConfidence}</strong>
        <span>${formatAuditTimestamp(item.timestamp)}</span>
      </div>
    </div>
  `;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "history-open-button";
  button.textContent = "View record";
  button.addEventListener("click", () => openHistoryDetail(item.id));
  article.appendChild(button);
  historyList.appendChild(article);
}

async function openHistoryDetail(predictionId) {
  historyDetail.textContent = "Loading audit record...";
  if (typeof historyDialog.showModal === "function") historyDialog.showModal();
  else historyDialog.setAttribute("open", "");
  try {
    const response = await fetch(`/api/history/${predictionId}`);
    const item = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(item.error || "Audit record could not be loaded.");
    const label = String(item.predicted_label || "").toUpperCase();
    const confidence = Number(item.confidence);
    const confidenceText = Number.isFinite(confidence)
      ? `${(confidence * 100).toFixed(1)}%`
      : "—";
    const original = item.image_path
      ? `<img src="${item.image_path}" alt="Original uploaded image">`
      : "";
    const heatmap = item.heatmap_path
      ? `<img src="${item.heatmap_path}" alt="Spatial heatmap">`
      : "";
    const forensic = item.forensic_heatmap_path
      ? `<img src="${item.forensic_heatmap_path}" alt="Forensic heatmap">`
      : "";
    historyDetail.innerHTML = `
      <div class="history-detail-summary">
        <span class="history-label ${label.toLowerCase()}">${label}</span>
        <strong>${confidenceText}</strong>
        <span>${formatAuditTimestamp(item.timestamp)}</span>
      </div>
      <dl class="history-detail-fields">
        <div><dt>Prediction ID</dt><dd>${item.id}</dd></div>
        <div><dt>Image SHA-256</dt><dd>${item.image_hash}</dd></div>
      </dl>
      ${(original || heatmap || forensic) ? `<div class="history-detail-images history-detail-images-triple">${original}${heatmap}${forensic}</div>` : ""}
    `;
  } catch (error) {
    historyDetail.textContent = error.message || "Audit record could not be loaded.";
  }
}

historyRefreshButton.addEventListener("click", () => loadHistory(true));
historyLoadMore.addEventListener("click", () => loadHistory(false));
historyDialogClose.addEventListener("click", () => {
  if (typeof historyDialog.close === "function") historyDialog.close();
  else historyDialog.removeAttribute("open");
});
historyDialog.addEventListener("click", (event) => {
  if (event.target === historyDialog) {
    if (typeof historyDialog.close === "function") historyDialog.close();
    else historyDialog.removeAttribute("open");
  }
});
loadHistory(true);

function showError(message) {
  const displayMessage = message === "no_face_detected"
    ? "No face was detected. Try a clearer image containing a visible face."
    : message;
  errorMessage.textContent = displayMessage;
  errorMessage.hidden = false;
}

function hideError() {
  errorMessage.textContent = "";
  errorMessage.hidden = true;
}
