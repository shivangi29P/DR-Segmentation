"""Generate Grad-CAM visual explanations for a saved DR model."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import CLASS_NAMES, ExperimentConfig
from .model import build_model
from .preprocessing import build_transform, preprocess_fundus


class GradCAM:
    """Grad-CAM from the final spatial features used by the classifier."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, _module, _inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("Grad-CAM target layer must return a tensor.")
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradients)

    def _save_gradients(self, gradient):
        self.gradients = gradient.detach()

    def generate(self, image_tensor: torch.Tensor, class_index: int | None = None):
        self.activations = None
        self.gradients = None
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)
        class_index = int(logits.argmax(dim=1).item()) if class_index is None else class_index
        if not 0 <= class_index < logits.shape[1]:
            raise ValueError(f"class_index must be between 0 and {logits.shape[1] - 1}.")
        logits[0, class_index].backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM did not capture target-layer activations and gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(dim=1))[0].cpu().numpy()
        heatmap = heatmap / (heatmap.max() + 1e-8)
        confidence = float(torch.softmax(logits, dim=1)[0, class_index].detach().cpu())
        return heatmap, class_index, confidence


def parse_args():
    parser = argparse.ArgumentParser(description="Create a Grad-CAM explanation for one fundus image.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--target-grade", type=int, choices=range(5), help="Optional grade to explain instead of the prediction.")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ExperimentConfig(**{key: value for key, value in checkpoint["config"].items() if key in ExperimentConfig.__dataclass_fields__})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(checkpoint["model_variant"], dropout=config.dropout, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    original_bgr = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if original_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image_path}")
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    processed_rgb = preprocess_fundus(original_rgb)
    image_tensor = build_transform(config, training=False)(original_rgb).unsqueeze(0).to(device)
    # These are the final spatial features immediately before global pooling
    # and the classifier, including CBAM refinement when the checkpoint uses it.
    cam = GradCAM(model, model.attention)
    heatmap, grade, confidence = cam.generate(image_tensor, args.target_grade)

    resized = cv2.resize(processed_rgb, (config.image_size, config.image_size))
    colour_map = cv2.applyColorMap(np.uint8(255 * cv2.resize(heatmap, (config.image_size, config.image_size))), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(resized, 0.60, cv2.cvtColor(colour_map, cv2.COLOR_BGR2RGB), 0.40, 0)
    figure, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(resized); axes[0].set_title("Preprocessed image")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM heatmap")
    axes[2].imshow(overlay); axes[2].set_title(f"Prediction: {grade} ({CLASS_NAMES[grade]})\nConfidence: {confidence:.1%}")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved Grad-CAM explanation to {output_path}")


if __name__ == "__main__":
    main()

