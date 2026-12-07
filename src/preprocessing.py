"""Retinal-image preprocessing and train/evaluation transforms."""

from __future__ import annotations

import cv2
import numpy as np
from torchvision import transforms

from .config import ExperimentConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_black_borders(image: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Remove empty dark margins without cutting away the retinal image."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    coordinates = cv2.findNonZero(mask.astype(np.uint8))
    if coordinates is None:
        return image
    x, y, width, height = cv2.boundingRect(coordinates)
    return image[y : y + height, x : x + width]


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Improve local contrast while preserving the three RGB colour channels."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


def preprocess_fundus(image: np.ndarray) -> np.ndarray:
    """Apply deterministic preprocessing used for every split and dataset."""
    return apply_clahe(crop_black_borders(image))


def build_transform(config: ExperimentConfig, training: bool) -> transforms.Compose:
    """Build transforms. Augmentation deliberately occurs only for training data."""
    steps: list = [
        transforms.Lambda(preprocess_fundus),
        transforms.ToPILImage(),
    ]
    if training:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=12),
                transforms.ColorJitter(brightness=0.12, contrast=0.12),
            ]
        )
    steps.extend(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)
