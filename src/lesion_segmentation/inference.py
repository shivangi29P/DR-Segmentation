"""Load the DDR lesion segmenter and create a color overlay for one image."""

from __future__ import annotations

import os
import hashlib
import shutil
import tempfile
from urllib.request import urlopen
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import UNetResNet34


LESIONS = ("MA", "HE", "EX", "SE")
LESION_COLORS_RGB = {
    "MA": (255, 0, 0),
    "HE": (0, 255, 0),
    "EX": (0, 0, 255),
    "SE": (255, 255, 0),
}
IMAGENET_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# DEFAULT_CHECKPOINT = PROJECT_ROOT / "model" / "segmentation_best.pth"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "model" / "best_model_segmented.pth"


def load_segmenter(checkpoint_path=None, device=None):
    """Load the standalone training checkpoint produced by train.py."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path is None:
        checkpoint_path = os.environ.get(
            "DR_SEGMENTATION_CHECKPOINT", DEFAULT_CHECKPOINT
        )
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        checkpoint_url = os.environ.get("DR_SEGMENTATION_CHECKPOINT_URL")
        if checkpoint_url:
            cache_key = hashlib.sha256(checkpoint_url.encode("utf-8")).hexdigest()[:16]
            checkpoint_path = Path(tempfile.gettempdir()) / f"dr_segmenter_{cache_key}.pth"
            if not checkpoint_path.is_file():
                temporary_path = checkpoint_path.with_suffix(".download")
                try:
                    with urlopen(checkpoint_url, timeout=180) as response, temporary_path.open("wb") as output:
                        shutil.copyfileobj(response, output)
                    temporary_path.replace(checkpoint_path)
                except Exception as error:
                    temporary_path.unlink(missing_ok=True)
                    raise FileNotFoundError(
                        "Could not download the segmentation checkpoint from "
                        "DR_SEGMENTATION_CHECKPOINT_URL. Check that it is a direct, "
                        "public download URL."
                    ) from error
        else:
            raise FileNotFoundError(
                f"Segmentation checkpoint not found: {checkpoint_path}. "
                "Set DR_SEGMENTATION_CHECKPOINT to a local file or "
                "DR_SEGMENTATION_CHECKPOINT_URL to a direct download URL."
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    checkpoint_lesions = tuple(checkpoint.get("lesions", LESIONS))
    if checkpoint_lesions != LESIONS:
        raise ValueError(
            f"Segmentation checkpoint classes {checkpoint_lesions} "
            f"do not match the app classes {LESIONS}."
        )

    image_size = int(checkpoint.get("image_size", 768))
    threshold = float(checkpoint.get("threshold", 0.5))
    model = UNetResNet34(out_channels=len(LESIONS), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, image_size, threshold


@torch.no_grad()
def predict_segmentation_visuals(
    image_rgb: np.ndarray,
    model: torch.nn.Module,
    image_size: int,
    threshold: float,
    device,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float | int]]]:
    """Return a class-color mask overlay and the combined lesion probability map."""
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must be an HxWx3 RGB image.")

    height, width = image_rgb.shape[:2]
    resized = cv2.resize(
        image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    ).astype(np.float32) / 255.0
    normalized = (resized - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).float()
    probabilities = torch.sigmoid(model(tensor.unsqueeze(0).to(device)))[0]
    probabilities = probabilities.cpu().numpy()

    probability_maps = [
        cv2.resize(
            probabilities[index],
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        for index in range(len(LESIONS))
    ]

    fundus_region = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) > 10
    fundus_pixel_count = max(int(np.count_nonzero(fundus_region)), 1)
    lesion_stats: dict[str, dict[str, float | int]] = {}
    color_sum = np.zeros((height, width, 3), dtype=np.float32)
    active_count = np.zeros((height, width, 1), dtype=np.float32)
    for index, lesion in enumerate(LESIONS):
        probability_map = probability_maps[index]
        selected = (probability_map >= threshold) & fundus_region
        lesion_pixels = int(np.count_nonzero(selected))
        lesion_stats[lesion] = {
            "pixel_count": lesion_pixels,
            "fundus_coverage_percent": lesion_pixels / fundus_pixel_count * 100.0,
        }
        color_sum[selected] += np.asarray(LESION_COLORS_RGB[lesion], dtype=np.float32)
        active_count[selected] += 1.0

    selected_any = active_count[..., 0] > 0
    color_layer = np.zeros_like(color_sum)
    class_overlay = image_rgb.astype(np.float32).copy()
    if np.any(selected_any):
        color_layer[selected_any] = (
            color_sum[selected_any] / active_count[selected_any]
        )
        class_overlay[selected_any] = (
            (1.0 - alpha) * class_overlay[selected_any]
            + alpha * color_layer[selected_any]
        )

    combined_probability = np.maximum.reduce(probability_maps)
    return (
        np.clip(class_overlay, 0, 255).astype(np.uint8),
        np.clip(combined_probability, 0.0, 1.0).astype(np.float32),
        lesion_stats,
    )
