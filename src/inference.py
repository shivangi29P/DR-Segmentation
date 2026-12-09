"""Inference utilities for the trained CBAM diabetic-retinopathy model."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .config import CLASS_NAMES, ExperimentConfig
from .gradcam import GradCAM
from .model import build_model
from .preprocessing import build_transform
from .preprocessing import preprocess_fundus
# ============================================================
# Default checkpoint
# ============================================================

# CHECKPOINT_PATH = Path("model/best_model_aptos.pt")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "model" / "best_model.pt"



# ============================================================
# Load model
# ============================================================

def load_model(checkpoint_path: str | Path | None = None):
    """
    Load the trained CBAM model and its saved configuration.

    Returns:
        model
        config
        device
    """

    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT_PATH

    checkpoint_path = Path(checkpoint_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print(
        f"Loading checkpoint: {checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    # --------------------------------------------------------
    # Validate checkpoint
    # --------------------------------------------------------

    if checkpoint.get("model_variant") != "cbam":
        raise ValueError(
            "Expected a CBAM checkpoint, "
            f"but found: {checkpoint.get('model_variant')}"
        )

    if "model_state" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain model_state."
        )

    if "config" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain config."
        )

    # --------------------------------------------------------
    # Reconstruct training configuration
    # --------------------------------------------------------

    saved_config = checkpoint["config"]

    config_fields = (
        ExperimentConfig.__dataclass_fields__
    )

    config_values = {
        key: value
        for key, value in saved_config.items()
        if key in config_fields
    }

    config = ExperimentConfig(
        **config_values
    )

    # --------------------------------------------------------
    # Reconstruct exact CBAM architecture
    # --------------------------------------------------------

    model = build_model(
        model_variant="cbam",
        dropout=config.dropout,
        pretrained=False,
    )

    # --------------------------------------------------------
    # Load trained weights
    # --------------------------------------------------------

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.to(device)
    model.eval()

    print(
        f"Model: EfficientNet-B3 + Parallel CBAM"
    )
    print(
        f"Image size: {config.image_size}"
    )
    print(
        f"Device: {device}"
    )

    return model, config, device

def predict_and_explain(
    image_np,
    model,
    config,
    device,
    gradcam,
):
    """
    Run prediction and Grad-CAM for one RGB retinal image.

    Returns:
        Prediction information, probabilities,
        original image as a base64 data URL,
        preprocessed image as a base64 data URL,
        and Grad-CAM.
    """

    if image_np is None:
        raise ValueError("Input image is empty.")

    if not isinstance(image_np, np.ndarray):
        raise TypeError("image_np must be a NumPy array.")

    # =========================================================
    # 1. ORIGINAL IMAGE
    # =========================================================

    original_image = image_np.copy()

    # Convert original RGB NumPy image -> PNG -> base64
    original_bgr = cv2.cvtColor(
        original_image,
        cv2.COLOR_RGB2BGR,
    )

    success, original_png = cv2.imencode(
        ".png",
        original_bgr,
    )

    if not success:
        raise ValueError("Could not encode original image.")

    original_data_url = (
        "data:image/png;base64,"
        + base64.b64encode(
            original_png.tobytes()
        ).decode("ascii")
    )

    # =========================================================
    # 2. PREPROCESSING
    # =========================================================

    # This is the visible preprocessing:
    # crop black borders + CLAHE
    processed_rgb = preprocess_fundus(
        image_np
    )

    # Convert processed RGB -> PNG -> base64
    processed_bgr = cv2.cvtColor(
        processed_rgb,
        cv2.COLOR_RGB2BGR,
    )

    success, processed_png = cv2.imencode(
        ".png",
        processed_bgr,
    )

    if not success:
        raise ValueError(
            "Could not encode preprocessed image."
        )

    preprocessed_data_url = (
        "data:image/png;base64,"
        + base64.b64encode(
            processed_png.tobytes()
        ).decode("ascii")
    )

    # =========================================================
    # 3. MODEL INPUT
    # =========================================================

    transform = build_transform(
        config,
        training=False,
    )

    image_tensor = (
        transform(image_np)
        .unsqueeze(0)
        .to(device)
    )

    # =========================================================
    # 4. PREDICTION
    # =========================================================

    with torch.no_grad():

        logits = model(
            image_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

        predicted_class = torch.argmax(
            probabilities
        ).item()

    # =========================================================
    # 5. GRAD-CAM
    # =========================================================

    with torch.enable_grad():

        cam, _, _ = gradcam.generate(
            image_tensor,
            predicted_class,
        )

    # =========================================================
    # 6. RESULT INFORMATION
    # =========================================================

    predicted_label = CLASS_NAMES[
        predicted_class
    ]

    confidence = probabilities[
        predicted_class
    ].item()

    all_probabilities = {
        CLASS_NAMES[i]: probabilities[i].item()
        for i in range(len(CLASS_NAMES))
    }

    # =========================================================
    # 7. RETURN
    # =========================================================

    return {
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "probabilities": all_probabilities,

        # IMPORTANT:
        # These are now strings, NOT NumPy arrays.
        "original_data_url": original_data_url,
        "preprocessed_data_url": preprocessed_data_url,

        # Grad-CAM remains a NumPy array.
        "cam": cam,
    }
