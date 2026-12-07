const isLocalFrontend = location.protocol === "file:" ||
  ((location.hostname === "localhost" || location.hostname === "127.0.0.1") && location.port !== "8000");
const API_BASE_URL = isLocalFrontend ? "http://127.0.0.1:8000" : location.origin;
const PREDICT_ENDPOINT = `${API_BASE_URL}/api/predict`;
const GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"];

const imageInput = document.querySelector("#image-input");
const dropzone = document.querySelector("#dropzone"); 
const uploadEmpty = document.querySelector("#upload-empty");
const uploadPreview = document.querySelector("#upload-preview");
const previewImage = document.querySelector("#preview-image");
const previewName = document.querySelector("#preview-name");
const previewSize = document.querySelector("#preview-size");
const analyzeButton = document.querySelector("#analyze-button");
const analysisNotice = document.querySelector("#analysis-notice");
const resultsPanel = document.querySelector("#prediction-results");
const resultGrade = document.querySelector("#result-grade");
const resultConfidence = document.querySelector("#result-confidence");
const probabilityList = document.querySelector("#probability-list");
const heatmapImage = document.querySelector("#heatmap-image");
const heatmapEmpty = document.querySelector("#heatmap-empty");
const overlayResultImage = document.querySelector("#overlay-result-image");
const originalResultImage = document.querySelector("#original-result-image");
const preprocessedImage = document.querySelector("#preprocessed-result-image");
const segmentationEmpty = document.querySelector("#segmentation-empty");
const segmentationVisuals = document.querySelector("#segmentation-visuals");
const segmentationOverlayImage = document.querySelector("#segmentation-overlay-image");
const segmentationOverlayEmpty = document.querySelector("#segmentation-overlay-empty");
const segmentationGuidedImage = document.querySelector("#segmentation-guided-gradcam-image");
const segmentationGuidedEmpty = document.querySelector("#segmentation-guided-gradcam-empty");
const downloadReportButton = document.querySelector("#download-report-button");
const reportStatus = document.querySelector("#report-status");

let currentImageUrl;
let selectedFile;
let isAnalyzing = false;
let currentPrediction;

function showNotice(message, kind = "error") {
  analysisNotice.textContent = message;
  analysisNotice.classList.toggle("notice-error", kind === "error");
  analysisNotice.classList.toggle("notice-info", kind === "info");
  analysisNotice.hidden = false;
}


function clearResults() {
  resultsPanel.hidden = true;
  currentPrediction = undefined;
  downloadReportButton.disabled = true;
  reportStatus.hidden = true;
  reportStatus.textContent = "";
  reportStatus.classList.remove("report-status-error");

  resultGrade.textContent = "";
  resultConfidence.textContent = "";

  probabilityList.replaceChildren();

  originalResultImage.hidden = false;
  originalResultImage.removeAttribute("src");

  preprocessedImage.hidden = true;
  preprocessedImage.removeAttribute("src");

  heatmapImage.hidden = true;
  heatmapImage.removeAttribute("src");
  heatmapEmpty.hidden = false;

   // Grad-CAM overlay
  overlayResultImage.hidden = true;
  overlayResultImage.removeAttribute("src");

  segmentationVisuals.hidden = true;
  segmentationEmpty.textContent = "Segmentation preview is unavailable until its checkpoint is added to the backend.";
  segmentationEmpty.hidden = false;
  segmentationOverlayImage.hidden = true;
  segmentationOverlayImage.removeAttribute("src");
  segmentationOverlayEmpty.hidden = false;
  segmentationGuidedImage.hidden = true;
  segmentationGuidedImage.removeAttribute("src");
  segmentationGuidedEmpty.hidden = false;
}

function validatePrediction(data) {
  if (!data || typeof data !== "object") throw new Error("The API response must be a JSON object.");
  if (!Number.isInteger(data.grade) || data.grade < 0 || data.grade > 4) {
    throw new Error("The API response must include a grade from 0 to 4.");
  }
  if (typeof data.class_name !== "string" || !data.class_name.trim()) {
    throw new Error("The API response is missing class_name.");
  }
  if (typeof data.confidence !== "number" || !Number.isFinite(data.confidence) || data.confidence < 0 || data.confidence > 1) {
    throw new Error("The API response confidence must be between 0 and 1.");
  }
  if (!Array.isArray(data.probabilities) || data.probabilities.length !== 5 || data.probabilities.some((value) => typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1)) {
    throw new Error("The API response must include five probabilities between 0 and 1.");
  }
  if (data.heatmap_data_url != null && (typeof data.heatmap_data_url !== "string" || !/^data:image\/(png|jpeg|webp);base64,/i.test(data.heatmap_data_url))) {
    throw new Error("heatmap_data_url must be a base64 PNG, JPEG, or WebP data URL.");
  }


  if (
  data.preprocessed_data_url != null &&(typeof data.preprocessed_data_url !== "string" ||!/^data:image\/(png|jpeg|webp);base64,/i.test(data.preprocessed_data_url))) {
  throw new Error("preprocessed_data_url must be a base64 PNG, JPEG, or WebP data URL.");
  }

    
  if (
    data.overlay_data_url != null &&(typeof data.overlay_data_url !== "string" ||!/^data:image\/(png|jpeg|webp);base64,/i.test(data.overlay_data_url))) {
    throw new Error("overlay_data_url must be a base64 PNG, JPEG, or WebP data URL.");
  }

  if (data.segmentation_available != null && typeof data.segmentation_available !== "boolean") {
    throw new Error("segmentation_available must be a boolean.");
  }
  if (data.segmentation_overlay_data_url != null && (typeof data.segmentation_overlay_data_url !== "string" || !/^data:image\/(png|jpeg|webp);base64,/i.test(data.segmentation_overlay_data_url))) {
    throw new Error("segmentation_overlay_data_url must be a valid image data URL.");
  }
  if (data.segmentation_guided_gradcam_data_url != null && (typeof data.segmentation_guided_gradcam_data_url !== "string" || !/^data:image\/(png|jpeg|webp);base64,/i.test(data.segmentation_guided_gradcam_data_url))) {
    throw new Error("segmentation_guided_gradcam_data_url must be a valid image data URL.");
  }

const imageFields = [
  "original_data_url",
  "preprocessed_data_url",
];

for (const field of imageFields) {
  if (
    typeof data[field] !== "string" ||
    !/^data:image\/(png|jpeg|webp);base64,/i.test(
      data[field]
    )
  ) {
    throw new Error(
      `The API response is missing a valid ${field}.`
    );
  }
}


  return data;
}

function renderPrediction(data) {
  currentPrediction = data;
  downloadReportButton.disabled = false;
  resultGrade.textContent =
    `Grade ${data.grade} · ${data.class_name}`;

  resultConfidence.textContent =
    `${(data.confidence * 100).toFixed(1)}% confidence`;

  // ---------------------------------------------------------
  // Original
  // ---------------------------------------------------------

  if (data.original_data_url) {
    originalResultImage.src = data.original_data_url;
  } else {
    originalResultImage.src = currentImageUrl;
  }

  // ---------------------------------------------------------
  // Preprocessed
  // ---------------------------------------------------------

  if (data.preprocessed_data_url) {
  preprocessedImage.src = data.preprocessed_data_url;
  preprocessedImage.hidden = false;
} else {
  preprocessedImage.hidden = true;
  preprocessedImage.removeAttribute("src");
}

  // ---------------------------------------------------------
  // Probabilities
  // ---------------------------------------------------------

  probabilityList.replaceChildren(
    ...data.probabilities.map(
      (probability, grade) => {

        const row =
          document.createElement("div");

        row.className =
          "probability-row";

        const label =
          document.createElement("span");

        label.className =
          "probability-label";

        label.textContent =
          `${grade} · ${GRADE_NAMES[grade]}`;

        const track =
          document.createElement("span");

        track.className =
          "probability-track";

        const bar =
          document.createElement("span");

        bar.className =
          `probability-bar grade-bar-${grade}`;

        bar.style.width =
          `${probability * 100}%`;

        track.append(bar);

        const value =
          document.createElement("span");

        value.className =
          "probability-value";

        value.textContent =
          `${(probability * 100).toFixed(1)}%`;

        row.append(
          label,
          track,
          value
        );

        return row;
      }
    )
  );

  // ---------------------------------------------------------
  // Grad-CAM
  // ---------------------------------------------------------

  if (data.heatmap_data_url) {
    heatmapImage.src = data.heatmap_data_url;
    heatmapImage.hidden = false;
    heatmapEmpty.hidden = true;
  } 
  
  else {
    heatmapImage.hidden = true;
    heatmapImage.removeAttribute("src");
    heatmapEmpty.hidden = false;
  }

    // ---------------------------------------------------------
  // Grad-CAM overlay
  // ---------------------------------------------------------
  if (data.overlay_data_url) {
    overlayResultImage.src = data.overlay_data_url;
    overlayResultImage.hidden = false;
  } else {
    overlayResultImage.hidden = true;
    overlayResultImage.removeAttribute("src");
  }

  if (data.segmentation_overlay_data_url || data.segmentation_guided_gradcam_data_url) {
    if (data.segmentation_overlay_data_url) {
      segmentationOverlayImage.src = data.segmentation_overlay_data_url;
      segmentationOverlayImage.hidden = false;
      segmentationOverlayEmpty.hidden = true;
    } else {
      segmentationOverlayImage.hidden = true;
      segmentationOverlayImage.removeAttribute("src");
      segmentationOverlayEmpty.hidden = false;
    }
    if (data.segmentation_guided_gradcam_data_url) {
      segmentationGuidedImage.src = data.segmentation_guided_gradcam_data_url;
      segmentationGuidedImage.hidden = false;
      segmentationGuidedEmpty.hidden = true;
    } else {
      segmentationGuidedImage.hidden = true;
      segmentationGuidedImage.removeAttribute("src");
      segmentationGuidedEmpty.hidden = false;
    }
    segmentationVisuals.hidden = false;
    segmentationEmpty.hidden = true;
  } else {
    segmentationVisuals.hidden = true;
    segmentationEmpty.textContent = data.segmentation_message || "Segmentation checkpoint is not available.";
    segmentationEmpty.hidden = false;
  }

  // ---------------------------------------------------------
  // Show results
  // ---------------------------------------------------------

  resultsPanel.hidden = false;
}

function reportDownloadName(imageName) {
  const stem = imageName
    .replace(/\.[^.]+$/, "")
    .replace(/[^a-z0-9_-]+/gi, "_")
    .replace(/^_+|_+$/g, "");
  return `RetinaGrade_${stem || "fundus_image"}_report.pdf`;
}


function chooseImage(file) {
  if (!file || isAnalyzing) return;
  const validTypes = ["image/png", "image/jpeg"];
  if (!validTypes.includes(file.type)) {
    showNotice("Choose a PNG or JPEG image to continue.");
    return;
  }
  if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
  currentImageUrl = URL.createObjectURL(file);
  selectedFile = file;
  dropzone.classList.add("has-image");
  previewImage.src = currentImageUrl;
  originalResultImage.src = currentImageUrl;
  previewName.textContent = file.name;
  previewSize.textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · Ready for analysis`;
  uploadEmpty.hidden = true;
  uploadPreview.hidden = false;
  analyzeButton.disabled = false;
  analyzeButton.classList.remove("button-disabled");
  analysisNotice.hidden = true;
  clearResults();
}

document.querySelector("#browse-button").addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", (event) => chooseImage(event.target.files[0]));
document.querySelector("#remove-image").addEventListener("click", () => {
  if (isAnalyzing) return;
  if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
  currentImageUrl = undefined;
  selectedFile = undefined;
  dropzone.classList.remove("has-image");
  imageInput.value = "";
  uploadPreview.hidden = true;
  uploadEmpty.hidden = false;
  analyzeButton.disabled = true;
  analyzeButton.classList.add("button-disabled");
  analysisNotice.hidden = true;
  clearResults();
});

for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("drag-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag-over");
  });
}
dropzone.addEventListener("drop", (event) => chooseImage(event.dataTransfer.files[0]));
analyzeButton.addEventListener("click", async () => {
  const file = selectedFile;
  if (!file || analyzeButton.disabled) return;
  analysisNotice.hidden = true;
  clearResults();
  analyzeButton.disabled = true;
  isAnalyzing = true;
  imageInput.disabled = true;
  document.querySelector("#browse-button").disabled = true;
  document.querySelector("#remove-image").disabled = true;
  analyzeButton.classList.add("button-disabled");
  analyzeButton.innerHTML = '<span class="button-spinner" aria-hidden="true"></span>Analyzing…';
  try {
    const formData = new FormData();
    formData.append("image", file, file.name);
    const response = await fetch(PREDICT_ENDPOINT, { method: "POST", body: formData });
    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error(response.ok ? "The API returned an unreadable response. Check that it returns JSON." : `The API returned an error (HTTP ${response.status}).`);
    }
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : typeof data.error === "string" ? data.error : `HTTP ${response.status}`;
      throw new Error(`Analysis failed: ${detail}`);
    }
    renderPrediction(validatePrediction(data));
  } catch (error) {
    const message = error instanceof TypeError
      ? `Could not reach ${API_BASE_URL}. Start your backend and allow this page's origin in CORS.`
      : error.message || "Analysis failed. Check the backend and try again.";
    showNotice(message);
  } finally {
    isAnalyzing = false;
    imageInput.disabled = false;
    document.querySelector("#browse-button").disabled = false;
    document.querySelector("#remove-image").disabled = false;
    analyzeButton.disabled = !selectedFile;
    analyzeButton.classList.toggle("button-disabled", !selectedFile);
    analyzeButton.innerHTML = 'Analyze image <span>→</span>';
  }
});

downloadReportButton.addEventListener("click", async () => {
  if (!currentPrediction || downloadReportButton.disabled) return;

  downloadReportButton.disabled = true;
  downloadReportButton.textContent = "Preparing PDF…";
  reportStatus.hidden = true;
  reportStatus.classList.remove("report-status-error");

  try {
    const response = await fetch(`${API_BASE_URL}/api/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        grade: currentPrediction.grade,
        class_name: currentPrediction.class_name,
        confidence: currentPrediction.confidence,
        probabilities: currentPrediction.probabilities,
        original_data_url: currentPrediction.original_data_url,
        overlay_data_url: currentPrediction.overlay_data_url,
        segmentation_available: currentPrediction.segmentation_available,
        segmentation_message: currentPrediction.segmentation_message,
        segmentation_overlay_data_url: currentPrediction.segmentation_overlay_data_url,
        segmentation_guided_gradcam_data_url: currentPrediction.segmentation_guided_gradcam_data_url,
        segmentation_lesion_stats: currentPrediction.segmentation_lesion_stats,
        image_name: selectedFile?.name || "fundus_image.png",
      }),
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errorData = await response.json();
        if (typeof errorData.detail === "string") detail = errorData.detail;
      } catch {
        // Keep the HTTP status when the backend does not return JSON.
      }
      throw new Error(detail);
    }

    const pdfBlob = await response.blob();
    if (pdfBlob.type !== "application/pdf") {
      throw new Error("The backend response was not a PDF.");
    }

    const downloadUrl = URL.createObjectURL(pdfBlob);
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = reportDownloadName(selectedFile?.name || "fundus_image.png");
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);

    reportStatus.textContent = "PDF report downloaded.";
    reportStatus.hidden = false;
  } catch (error) {
    reportStatus.textContent = error instanceof TypeError
      ? `Could not reach ${API_BASE_URL}. Start the backend and try again.`
      : `Report could not be created: ${error.message || "unknown error"}`;
    reportStatus.classList.add("report-status-error");
    reportStatus.hidden = false;
  } finally {
    downloadReportButton.textContent = "Download PDF report";
    downloadReportButton.disabled = !currentPrediction;
  }
});
