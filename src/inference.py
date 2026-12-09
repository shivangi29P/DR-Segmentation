"""Inference utilities for the trained CBAM diabetic-retinopathy model."""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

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


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as checkpoint_file:
            return checkpoint_file.read(128).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            )
    except OSError:
        return False


def _download_grading_checkpoint(url: str) -> Path:
    cache_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    checkpoint_path = Path(tempfile.gettempdir()) / f"dr_grader_{cache_key}.pt"
    if not checkpoint_path.is_file() or _is_lfs_pointer(checkpoint_path):
        temporary_path = checkpoint_path.with_suffix(".download")
        try:
            with urlopen(url, timeout=180) as response, temporary_path.open("wb") as output:
                shutil.copyfileobj(response, output)
            if _is_lfs_pointer(temporary_path):
                raise ValueError("The URL returned a Git LFS pointer instead of the checkpoint.")
            temporary_path.replace(checkpoint_path)
        except Exception as error:
            temporary_path.unlink(missing_ok=True)
            raise FileNotFoundError(
                "Could not download the grading checkpoint from "
                "DR_GRADE_CHECKPOINT_URL. Set it to a direct, public download URL."
            ) from error
    return checkpoint_path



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

    checkpoint_url = os.environ.get("DR_GRADE_CHECKPOINT_URL")
    if checkpoint_url:
        checkpoint_path = _download_grading_checkpoint(checkpoint_url)
    else:
        checkpoint_path = Path(checkpoint_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )
    if _is_lfs_pointer(checkpoint_path):
        raise FileNotFoundError(
            f"The grading checkpoint at {checkpoint_path} is a Git LFS pointer, "
            "not the model file. Railway GitHub deployments do not fetch Git LFS "
            "objects; host the checkpoint at a direct download URL and set "
            "DR_GRADE_CHECKPOINT_URL."
        )

    print(
        f"Loading checkpoint: {checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        # Project-generated checkpoint includes config metadata as well as weights.
        # Keep compatibility with PyTorch 2.6+, which defaults to weights_only=True.
        weights_only=False,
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
