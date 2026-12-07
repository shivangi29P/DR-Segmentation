"""FastAPI wrapper for the RetinaGrade DR inference pipeline."""

from __future__ import annotations

import base64
import binascii
import html
import io
import math
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import CLASS_NAMES
from src.gradcam import GradCAM
from src.inference import load_model, predict_and_explain
from src.lesion_segmentation.inference import (
    load_segmenter,
    predict_segmentation_visuals,
)
from src.preprocessing import preprocess_fundus

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PredictionReportPayload(BaseModel):
    grade: int
    class_name: str
    confidence: float
    probabilities: list[float]
    original_data_url: str
    image_name: str = "fundus_image.png"
    preprocessed_data_url: str | None = None
    heatmap_data_url: str | None = None
    overlay_data_url: str | None = None
    segmentation_available: bool = False
    segmentation_message: str | None = None
    segmentation_overlay_data_url: str | None = None
    segmentation_guided_gradcam_data_url: str | None = None
    segmentation_lesion_stats: dict[str, dict[str, float | int]] | None = None


def build_segmentation_guided_gradcam(
    image_rgb: np.ndarray,
    gradcam: np.ndarray,
    lesion_probability: np.ndarray,
    segmentation_threshold: float,
) -> np.ndarray:
    """Emphasize grader Grad-CAM pixels also supported by lesion segmentation."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    coordinates = cv2.findNonZero((gray > 10).astype(np.uint8))
    if coordinates is None:
        x, y, width, height = 0, 0, image_rgb.shape[1], image_rgb.shape[0]
    else:
        x, y, width, height = cv2.boundingRect(coordinates)

    support_crop = lesion_probability[y : y + height, x : x + width]
    support = cv2.resize(
        support_crop,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    cam = cv2.resize(
        gradcam,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)

    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    support = np.clip(np.nan_to_num(support), 0.0, 1.0)
    # Map segmenter probabilities to the same visible range as Grad-CAM,
    # retaining only its predicted-positive evidence above the model threshold.
    support = np.clip(
        (support - segmentation_threshold)
        / max(1.0 - segmentation_threshold, 1e-6),
        0.0,
        1.0,
    )
    # Weight each grade-relevant Grad-CAM pixel by lesion evidence. Pixels
    # without segmentation support disappear, while overlap stays strongest.
    guided = cam * support
    guided_max = float(guided.max())
    if guided_max > 0:
        guided = guided / guided_max

    heatmap_bgr = cv2.applyColorMap(
        np.uint8(np.clip(guided, 0.0, 1.0) * 255),
        cv2.COLORMAP_JET,
    )
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the trained model once when the API starts.
    """
    model, config, device = load_model()

    app.state.model = model
    app.state.config = config
    app.state.device = device

    try:
        (
            app.state.segmenter,
            app.state.segmenter_image_size,
            app.state.segmenter_threshold,
        ) = load_segmenter(
            os.environ.get("DR_SEGMENTATION_CHECKPOINT"),
            device=device,
        )
        app.state.segmentation_message = "Lesion segmentation is ready."
    except FileNotFoundError as error:
        app.state.segmenter = None
        app.state.segmenter_image_size = None
        app.state.segmenter_threshold = None
        app.state.segmentation_message = str(error)

    # One Grad-CAM object reused by requests.
    from src.gradcam import GradCAM

    app.state.gradcam = GradCAM(model, model.attention)

    app.state.inference_lock = threading.Lock()
    # app.state.checkpoint_path = checkpoint_path.resolve()

    

    print(
        f"RetinaGrade API ready | "
        # f"checkpoint={checkpoint_path} | "
        f"device={device}"
    )
    if app.state.segmenter is None:
        print(f"Lesion segmentation unavailable | {app.state.segmentation_message}")
    else:
        print("Lesion segmentation model ready.")

    yield

    app.state.gradcam.remove_hooks()


app = FastAPI(
    title="RetinaGrade CBAM Inference API",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


app.mount(
    "/styles",
    StaticFiles(directory=str(PROJECT_ROOT / "styles")),
    name="styles",
)


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(PROJECT_ROOT / "frontend" / "index.html")


@app.get("/backend/app.js", include_in_schema=False)
def serve_frontend_script():
    return FileResponse(
        PROJECT_ROOT / "backend" / "app.js",
        media_type="text/javascript",
    )


@app.get("/api/health")
def health():
    if not hasattr(app.state, "model"):
        raise HTTPException(
            status_code=503,
            detail="Model has not loaded.",
        )

    return {
        "status": "ready",
        "model": "EfficientNet-B3 + Parallel CBAM",
        "segmentation_available": app.state.segmenter is not None,
        "segmentation_message": app.state.segmentation_message,
    }

@app.post("/api/predict")
def predict(image: UploadFile = File(...)):

    if image.content_type not in {
        "image/png",
        "image/jpeg",
    }:
        raise HTTPException(
            status_code=415,
            detail="Upload a PNG or JPEG fundus image.",
        )

    image_bytes = image.file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    # =========================================================
    # Decode uploaded image
    # =========================================================

    encoded = np.frombuffer(
        image_bytes,
        dtype=np.uint8,
    )

    bgr = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR,
    )

    if bgr is None:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be detected as an image.",
        )

    rgb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGB,
    )

    # =========================================================
    # Run inference + Grad-CAM
    # =========================================================

    try:

        with app.state.inference_lock:

            result = predict_and_explain(
                rgb,
                app.state.model,
                app.state.config,
                app.state.device,
                app.state.gradcam,
            )

            segmentation_overlay = None
            segmentation_probability = None
            segmentation_lesion_stats = None
            if app.state.segmenter is not None:
                (
                    segmentation_overlay,
                    segmentation_probability,
                    segmentation_lesion_stats,
                ) = predict_segmentation_visuals(
                    rgb,
                    app.state.segmenter,
                    app.state.segmenter_image_size,
                    app.state.segmenter_threshold,
                    app.state.device,
                )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Model inference failed: {error}",
        ) from error

    # =========================================================
    # Create Grad-CAM overlay
    # =========================================================

    processed_rgb = preprocess_fundus(rgb)
    resized_heatmap = cv2.resize(
        result["cam"],
        (processed_rgb.shape[1], processed_rgb.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    resized_heatmap = np.clip(
        resized_heatmap,
        0.0,
        1.0,
    )

    # ---------------------------------------------------------
    # 3. PURE GRAD-CAM HEATMAP
    # ---------------------------------------------------------

    color_map = cv2.applyColorMap(
        np.uint8(255 * resized_heatmap),
        cv2.COLORMAP_JET,
    )

    color_rgb = cv2.cvtColor(
        color_map,
        cv2.COLOR_BGR2RGB,
    )

    success, heatmap_png = cv2.imencode(
        ".png",
        cv2.cvtColor(
            color_rgb,
            cv2.COLOR_RGB2BGR,
        ),
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not encode the Grad-CAM heatmap.",
        )

    heatmap_data_url = (
        "data:image/png;base64,"
        + base64.b64encode(
            heatmap_png.tobytes()
        ).decode("ascii")
    )


    overlay = cv2.addWeighted(
        processed_rgb,
        0.60,
        color_rgb,
        0.40,
        0,
    )

    success, overlay_png = cv2.imencode(
        ".png",
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR,
        ),
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not encode the Grad-CAM overlay.",
        )

    overlay_data_url = (
        "data:image/png;base64,"
        + base64.b64encode(
            overlay_png.tobytes()
        ).decode("ascii")
    )

    segmentation_overlay_data_url = None
    segmentation_guided_gradcam_data_url = None
    if segmentation_overlay is not None:
        success, segmentation_png = cv2.imencode(
            ".jpg",
            cv2.cvtColor(segmentation_overlay, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not success:
            raise HTTPException(
                status_code=500,
                detail="Could not encode the lesion segmentation overlay.",
            )
        segmentation_overlay_data_url = (
            "data:image/jpeg;base64,"
            + base64.b64encode(segmentation_png.tobytes()).decode("ascii")
        )

    if segmentation_probability is not None:
        segmentation_guided_gradcam = build_segmentation_guided_gradcam(
            rgb,
            result["cam"],
            segmentation_probability,
            app.state.segmenter_threshold,
        )
        # Match the regular Grad-CAM presentation: show the colored map over
        # the preprocessed fundus instead of showing a heatmap on blue alone.
        segmentation_guided_overlay = cv2.addWeighted(
            processed_rgb.astype(np.uint8),
            0.60,
            segmentation_guided_gradcam,
            0.40,
            0,
        )
        success, segmentation_heatmap_png = cv2.imencode(
            ".jpg",
            cv2.cvtColor(segmentation_guided_overlay, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not success:
            raise HTTPException(
                status_code=500,
                detail="Could not encode the segmentation-guided Grad-CAM overlay.",
            )
        segmentation_guided_gradcam_data_url = (
            "data:image/jpeg;base64,"
            + base64.b64encode(segmentation_heatmap_png.tobytes()).decode("ascii")
        )

    
    # =========================================================
    # API response
    # =========================================================

    grade = result["predicted_class"]

    return {
        "grade": grade,
        "class_name": CLASS_NAMES[grade],
        "confidence": float(result["confidence"]),
        "probabilities": [
            float(result["probabilities"][CLASS_NAMES[i]])
            for i in range(len(CLASS_NAMES))
        ],

        "original_data_url": result["original_data_url"],
        
        "preprocessed_data_url": result["preprocessed_data_url"],

        "heatmap_data_url": heatmap_data_url,
        "overlay_data_url": overlay_data_url,
        "segmentation_available": app.state.segmenter is not None,
        "segmentation_message": app.state.segmentation_message,
        "segmentation_overlay_data_url": segmentation_overlay_data_url,
        "segmentation_guided_gradcam_data_url": segmentation_guided_gradcam_data_url,
        "segmentation_lesion_stats": segmentation_lesion_stats,
    }


@app.post("/api/report")
def create_prediction_report(payload: PredictionReportPayload):
    """Create a clean, rounded PDF report from the displayed prediction."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfbase.pdfmetrics import stringWidth
        from reportlab.platypus import (
            Flowable,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="PDF support is not installed. Run 'python -m pip install -r requirements.txt'.",
        ) from error

    if not 0 <= payload.grade < len(CLASS_NAMES):
        raise HTTPException(status_code=422, detail="Grade must be between 0 and 4.")
    if payload.class_name != CLASS_NAMES[payload.grade]:
        raise HTTPException(status_code=422, detail="Grade and class name do not match.")
    if len(payload.probabilities) != len(CLASS_NAMES) or any(
        not math.isfinite(value) or value < 0 or value > 1
        for value in payload.probabilities
    ):
        raise HTTPException(status_code=422, detail="Five valid grade probabilities are required.")
    if not math.isfinite(payload.confidence) or not 0 <= payload.confidence <= 1:
        raise HTTPException(status_code=422, detail="Confidence must be between 0 and 1.")

    def decode_image(data_url: str | None):
        if not data_url:
            return None
        try:
            header, encoded = data_url.split(",", 1)
            if header not in {"data:image/png;base64", "data:image/jpeg;base64"}:
                raise ValueError("Unsupported image type")
            raw = base64.b64decode(encoded, validate=True)
            reader = ImageReader(io.BytesIO(raw))
            image_width, image_height = reader.getSize()
            if image_width <= 0 or image_height <= 0:
                raise ValueError("Invalid image dimensions")
            return reader
        except (ValueError, OSError, binascii.Error) as error:
            raise HTTPException(status_code=422, detail="A report image could not be decoded.") from error

    class Pill(Flowable):
        def __init__(self, label, fill, text_color, width=None, height=21, font_size=7.5):
            super().__init__()
            self.label = label
            self.fill = fill
            self.text_color = text_color
            self.height = height
            self.font_size = font_size
            self.width = width or (stringWidth(label, "Helvetica-Bold", font_size) + 18)

        def draw(self):
            canvas = self.canv
            canvas.setFillColor(self.fill)
            canvas.roundRect(0, 0, self.width, self.height, self.height / 2, stroke=0, fill=1)
            canvas.setFillColor(self.text_color)
            canvas.setFont("Helvetica-Bold", self.font_size)
            canvas.drawCentredString(self.width / 2, (self.height - self.font_size) / 2 + 2, self.label)

    class ProgressBar(Flowable):
        def __init__(self, value, color, width, height=9):
            super().__init__()
            self.value = min(max(float(value), 0.0), 1.0)
            self.color = color
            self.width = width
            self.height = height

        def draw(self):
            canvas = self.canv
            canvas.setFillColor(colors.HexColor("#e9eef2"))
            canvas.roundRect(0, 0, self.width, self.height, self.height / 2, stroke=0, fill=1)
            if self.value > 0:
                fill_width = min(self.width * self.value, self.width)
                canvas.setFillColor(self.color)
                if fill_width < self.height:
                    canvas.rect(0, 0, fill_width, self.height, stroke=0, fill=1)
                else:
                    canvas.roundRect(0, 0, fill_width, self.height, self.height / 2, stroke=0, fill=1)

    class HeaderBanner(Flowable):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.height = 62

        def draw(self):
            canvas = self.canv
            canvas.setFillColor(colors.HexColor("#173653"))
            canvas.roundRect(0, 0, self.width, self.height, 13, stroke=0, fill=1)
            canvas.setFillColor(colors.white)
            canvas.setFont("Helvetica-Bold", 20)
            canvas.drawString(16, 34, "RetinaGrade")
            canvas.setFillColor(colors.HexColor("#d9e8f5"))
            canvas.setFont("Helvetica", 8.5)
            canvas.drawString(16, 17, "DR grading and lesion localization report")
            tag_width = 100
            canvas.setFillColor(colors.HexColor("#2b5273"))
            canvas.roundRect(self.width - tag_width - 13, 20, tag_width, 24, 12, stroke=0, fill=1)
            canvas.setFillColor(colors.HexColor("#e4eff9"))
            canvas.setFont("Helvetica-Bold", 7)
            canvas.drawCentredString(self.width - tag_width / 2 - 13, 29, "ANALYSIS SUMMARY")

    class SummaryCards(Flowable):
        def __init__(self, width, grade_text, confidence, grade_color, grade_fill):
            super().__init__()
            self.width = width
            self.height = 82
            self.grade_text = grade_text
            self.confidence = confidence
            self.grade_color = grade_color
            self.grade_fill = grade_fill

        def draw(self):
            canvas = self.canv
            gap = 10
            left_width = self.width * 0.61
            right_x = left_width + gap
            right_width = self.width - right_x
            canvas.setFillColor(colors.HexColor("#f1f6fc"))
            canvas.roundRect(0, 0, left_width, self.height, 12, stroke=0, fill=1)
            canvas.setFillColor(colors.HexColor("#f0f7f2"))
            canvas.roundRect(right_x, 0, right_width, self.height, 12, stroke=0, fill=1)
            canvas.setFillColor(colors.HexColor("#64788c"))
            canvas.setFont("Helvetica-Bold", 7)
            canvas.drawString(13, 63, "PREDICTED DR GRADE")
            canvas.setFillColor(colors.HexColor("#173653"))
            canvas.setFont("Helvetica-Bold", 19)
            canvas.drawString(13, 37, self.grade_text)
            canvas.setFillColor(colors.HexColor("#64788c"))
            canvas.setFont("Helvetica", 7.2)
            canvas.drawString(13, 18, "Five-class grading model output")
            canvas.setFillColor(colors.HexColor("#64788c"))
            canvas.setFont("Helvetica-Bold", 7)
            canvas.drawString(right_x + 13, 63, "MODEL CONFIDENCE")
            canvas.setFillColor(self.grade_color)
            canvas.setFont("Helvetica-Bold", 19)
            canvas.drawString(right_x + 13, 37, f"{self.confidence * 100:.1f}%")
            canvas.setFillColor(colors.HexColor("#dce8df"))
            canvas.roundRect(right_x + 13, 17, right_width - 26, 7, 3.5, stroke=0, fill=1)
            fill_width = (right_width - 26) * self.confidence
            if fill_width > 0:
                canvas.setFillColor(self.grade_color)
                canvas.roundRect(right_x + 13, 17, fill_width, 7, 3.5, stroke=0, fill=1)

    class ImageCard(Flowable):
        def __init__(self, width, caption, reader, height=205):
            super().__init__()
            self.width = width
            self.height = height
            self.caption = caption
            self.reader = reader

        def draw(self):
            canvas = self.canv
            canvas.setFillColor(colors.white)
            canvas.setStrokeColor(colors.HexColor("#dce5ed"))
            canvas.setLineWidth(0.7)
            canvas.roundRect(0, 0, self.width, self.height, 10, stroke=1, fill=1)
            canvas.setFillColor(colors.HexColor("#173653"))
            canvas.setFont("Helvetica-Bold", 8)
            canvas.drawString(10, self.height - 18, self.caption)
            canvas.setStrokeColor(colors.HexColor("#edf1f5"))
            canvas.line(10, self.height - 27, self.width - 10, self.height - 27)
            canvas.drawImage(
                self.reader,
                9,
                8,
                width=self.width - 18,
                height=self.height - 43,
                preserveAspectRatio=True,
                anchor="c",
                mask="auto",
            )

    grade_palette = [
        (colors.HexColor("#228653"), colors.HexColor("#e2f3e9")),
        (colors.HexColor("#6e9635"), colors.HexColor("#edf4df")),
        (colors.HexColor("#ad8500"), colors.HexColor("#fbf2d7")),
        (colors.HexColor("#c76b2b"), colors.HexColor("#fceade")),
        (colors.HexColor("#c44b4b"), colors.HexColor("#f9e5e5")),
    ]
    lesion_palette = {
        "MA": (colors.HexColor("#df4141"), colors.HexColor("#fde8e8"), "Microaneurysms"),
        "HE": (colors.HexColor("#159447"), colors.HexColor("#e6f5eb"), "Hemorrhages"),
        "EX": (colors.HexColor("#3449d6"), colors.HexColor("#e9ebff"), "Hard exudates"),
        "SE": (colors.HexColor("#c6a900"), colors.HexColor("#fbf4d7"), "Soft exudates"),
    }
    grade_color, grade_fill = grade_palette[payload.grade]
    base = getSampleStyleSheet()
    section_style = ParagraphStyle(
        "CleanSection", parent=base["Heading2"], fontName="Helvetica-Bold",
        fontSize=12, leading=15, textColor=colors.HexColor("#173653"),
        spaceBefore=11, spaceAfter=6,
    )
    small_style = ParagraphStyle(
        "CleanSmall", parent=base["Normal"], fontName="Helvetica",
        fontSize=7.2, leading=10, textColor=colors.HexColor("#718397"),
    )
    body_style = ParagraphStyle(
        "CleanBody", parent=base["Normal"], fontName="Helvetica",
        fontSize=8.2, leading=11, textColor=colors.HexColor("#3d5368"),
    )
    table_head = ParagraphStyle(
        "CleanTableHead", parent=body_style, fontName="Helvetica-Bold",
        fontSize=6.9, leading=9, textColor=colors.HexColor("#718397"),
    )

    page_size = A4
    page_width = page_size[0]
    margin = 17 * mm
    content_width = page_width - margin * 2
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=page_size, leftMargin=margin, rightMargin=margin,
        topMargin=14 * mm, bottomMargin=19 * mm,
        title="RetinaGrade Analysis Report", author="RetinaGrade",
    )
    generated_at = datetime.now().astimezone().strftime("%d %b %Y · %H:%M %Z")
    image_name = html.escape(Path(payload.image_name.replace("\\", "/")).name or "fundus image")
    story = [
        HeaderBanner(content_width),
        Spacer(1, 8),
        Paragraph(f"<b>Image</b> &nbsp; {image_name} &nbsp;&nbsp;&nbsp; <b>Generated</b> &nbsp; {generated_at}", small_style),
        Spacer(1, 10),
        SummaryCards(content_width, f"{payload.grade} · {payload.class_name}", payload.confidence, grade_color, grade_fill),
        Paragraph("Grade probabilities", section_style),
    ]

    grade_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
    probability_rows = []
    for index, probability in enumerate(payload.probabilities):
        bar_color, pill_fill = grade_palette[index]
        pill = Pill(f"{index} · {grade_names[index]}", pill_fill, bar_color, width=122, height=20, font_size=7.1)
        probability_rows.append([
            pill,
            ProgressBar(probability, bar_color, width=content_width - 132 - 58 - 8, height=8),
            Paragraph(f"<b>{probability * 100:.1f}%</b>", body_style),
        ])
    probability_table = Table(
        probability_rows,
        colWidths=[132, content_width - 132 - 58, 58],
        rowHeights=[29] * 5,
        hAlign="LEFT",
    )
    probability_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.45, colors.HexColor("#e7edf2")),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.extend([probability_table, Paragraph("Lesion classification and predicted area", section_style)])

    lesion_stats = payload.segmentation_lesion_stats or {}
    lesion_header = [
        Paragraph("LESION CLASS", table_head),
        Paragraph("PREDICTED MASK PIXELS", table_head),
        Paragraph("VISIBLE FUNDUS COVERAGE", table_head),
    ]
    lesion_rows = [lesion_header]
    for code in ("MA", "HE", "EX", "SE"):
        color, fill, label = lesion_palette[code]
        details = lesion_stats.get(code, {})
        pixels = details.get("pixel_count")
        coverage = details.get("fundus_coverage_percent")
        pixels_text = f"{int(pixels):,}" if isinstance(pixels, (int, float)) and math.isfinite(pixels) else "n/a"
        coverage_text = f"{coverage:.2f}%" if isinstance(coverage, (int, float)) and math.isfinite(coverage) else "n/a"
        lesion_rows.append([
            Pill(f"{code} · {label}", fill, color, width=147, height=20, font_size=7.0),
            Paragraph(pixels_text, body_style),
            Paragraph(coverage_text, body_style),
        ])
    lesion_table = Table(
        lesion_rows,
        colWidths=[content_width * 0.48, content_width * 0.24, content_width * 0.28],
        rowHeights=[20, 29, 29, 29, 29],
        hAlign="LEFT",
    )
    lesion_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.45, colors.HexColor("#e7edf2")),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.extend([
        lesion_table,
        Spacer(1, 5),
        Paragraph(
            "Mask pixel counts use the segmenter's prediction threshold. Coverage is the estimated share of non-black fundus pixels, not a physical measurement in mm². Class masks may overlap.",
            small_style,
        ),
    ])
    if not payload.segmentation_available:
        story.extend([
            Spacer(1, 4),
            Paragraph("Lesion segmentation was unavailable for this image; lesion values are shown as n/a.", small_style),
        ])

    story.extend([PageBreak(), Paragraph("Visual findings", section_style)])
    legend_items = []
    for code in ("MA", "HE", "EX", "SE"):
        color, fill, label = lesion_palette[code]
        legend_items.append(Pill(f"{code} · {label}", fill, color, height=20, font_size=6.8))
    legend_table = Table([legend_items], colWidths=[content_width / 4] * 4)
    legend_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([Paragraph("Lesion color key", section_style), legend_table])

    image_specs = [
        ("Original fundus image", payload.original_data_url),
        ("Grading model · Grad-CAM", payload.overlay_data_url),
        ("Segmentation model · lesion classes", payload.segmentation_overlay_data_url),
        ("Combined · segmentation-guided heatmap", payload.segmentation_guided_gradcam_data_url),
    ]
    card_width = (content_width - 12) / 2
    cards = []
    for caption, data_url in image_specs:
        reader = decode_image(data_url)
        if reader is not None:
            cards.append(ImageCard(card_width, caption, reader))
    rows = []
    for index in range(0, len(cards), 2):
        rows.append([cards[index], "", cards[index + 1] if index + 1 < len(cards) else ""])
    if rows:
        visual_grid = Table(rows, colWidths=[card_width, 12, card_width], hAlign="LEFT")
        visual_grid.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.append(visual_grid)

    def draw_footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#e1e8ee"))
        canvas.line(doc.leftMargin, 13 * mm, page_width - doc.rightMargin, 13 * mm)
        canvas.setFont("Helvetica", 7.3)
        canvas.setFillColor(colors.HexColor("#718397"))
        canvas.drawString(doc.leftMargin, 8 * mm, "For research and education only · Not a medical diagnosis")
        canvas.drawRightString(page_width - doc.rightMargin, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(payload.image_name.replace("\\", "/")).stem).strip("_")[:56]
    filename = f"RetinaGrade_{safe_stem or 'fundus_image'}_report.pdf"
    return Response(
        content=output.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
