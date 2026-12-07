
# """Generate Grad-CAM visual explanations for the DR grading model."""

# from __future__ import annotations

# from pathlib import Path

# import cv2
# import numpy as np
# import torch
# from PIL import Image
# import matplotlib.pyplot as plt

# from .preprocessing import preprocess_fundus


# class GradCAM:
#     """
#     Grad-CAM for the DRClassifier.

#     The hook is placed on the final convolutional feature-producing
#     module of the EfficientNet-B3 backbone. For the CBAM model,
#     CBAM remains part of the forward/backward computation, so the
#     resulting Grad-CAM still reflects the complete trained model.
#     """

#     def __init__(self, model):
#         self.model = model
#         self.activations = None
#         self.gradients = None

#         # --------------------------------------------------------
#         # Find the final convolutional feature layer
#         # --------------------------------------------------------
#         #
#         # timm's EfficientNet-B3 normally exposes `conv_head`
#         # as the final convolutional feature layer.
#         #
#         # We hook this layer rather than the classifier or pooling.
#         #
#         if hasattr(model.backbone, "conv_head"):
#             self.target_layer = model.backbone.conv_head
#         else:
#             raise AttributeError(
#                 "Could not find model.backbone.conv_head for Grad-CAM."
#             )

#         self.forward_handle = self.target_layer.register_forward_hook(
#             self._save_activation
#         )

#         self.backward_handle = self.target_layer.register_full_backward_hook(
#             self._save_gradient
#         )

#     # ============================================================
#     # Hooks
#     # ============================================================

#     def _save_activation(self, module, inputs, output):
#         self.activations = output

#     def _save_gradient(self, module, grad_input, grad_output):
#         self.gradients = grad_output[0]

#     # ============================================================
#     # Generate Grad-CAM
#     # ============================================================

#     def generate(
#         self,
#         image_tensor: torch.Tensor,
#         class_index: int | None = None,
#     ):
#         """
#         Generate a Grad-CAM heatmap.

#         Args:
#             image_tensor:
#                 Input tensor with shape [1, 3, H, W].

#             class_index:
#                 DR class to explain.
#                 If None, the predicted class is explained.

#         Returns:
#             cam:
#                 Normalized Grad-CAM heatmap with values in [0, 1].

#             predicted_class:
#                 Predicted DR class index.

#             probabilities:
#                 Probability for each of the five DR classes.
#         """

#         self.model.eval()

#         # Clear old hook values
#         self.activations = None
#         self.gradients = None

#         # --------------------------------------------------------
#         # Forward pass
#         # --------------------------------------------------------

#         logits = self.model(image_tensor)

#         probabilities = torch.softmax(logits, dim=1)

#         predicted_class = torch.argmax(
#             probabilities,
#             dim=1,
#         ).item()

#         if class_index is None:
#             class_index = predicted_class

#         # --------------------------------------------------------
#         # Backward pass for selected class
#         # --------------------------------------------------------

#         self.model.zero_grad(set_to_none=True)

#         class_score = logits[:, class_index]

#         class_score.backward()

#         # --------------------------------------------------------
#         # Validate hooks
#         # --------------------------------------------------------

#         if self.activations is None:
#             raise RuntimeError(
#                 "Grad-CAM activation was not captured."
#             )

#         if self.gradients is None:
#             raise RuntimeError(
#                 "Grad-CAM gradient was not captured."
#             )

#         # --------------------------------------------------------
#         # Remove batch dimension
#         # --------------------------------------------------------

#         activations = self.activations[0]
#         gradients = self.gradients[0]

#         # --------------------------------------------------------
#         # Grad-CAM weights
#         # --------------------------------------------------------
#         #
#         # Average gradients spatially for every feature channel.
#         #
#         weights = gradients.mean(
#             dim=(1, 2),
#             keepdim=True,
#         )

#         # --------------------------------------------------------
#         # Weighted feature maps
#         # --------------------------------------------------------

#         cam = (
#             weights * activations
#         ).sum(dim=0)

#         # --------------------------------------------------------
#         # Keep only positive influence
#         # --------------------------------------------------------

#         cam = torch.relu(cam)

#         # --------------------------------------------------------
#         # Convert to NumPy
#         # --------------------------------------------------------

#         cam = cam.detach().cpu().numpy()

#         # --------------------------------------------------------
#         # Normalize to [0, 1]
#         # --------------------------------------------------------

#         cam -= cam.min()

#         maximum = cam.max()

#         if maximum > 0:
#             cam /= maximum

#         return (
#             cam,
#             predicted_class,
#             probabilities[0].detach().cpu().numpy(),
#         )

#     # ============================================================
#     # Remove hooks
#     # ============================================================

#     def remove_hooks(self):
#         """Remove registered forward and backward hooks."""

#         self.forward_handle.remove()
#         self.backward_handle.remove()


# # ================================================================
# # Create heatmap overlay
# # ================================================================

# def create_heatmap_overlay(
#     image_path,
#     cam,
#     output_path,
#     predicted_class=None,
#     probabilities=None,
#     class_names=None,
#     alpha: float = 0.40,
# ):
#     """
#     Create one combined Grad-CAM visualization.

#     Panels:
#         1. Original fundus image
#         2. Preprocessed fundus image
#         3. Grad-CAM heatmap
#         4. Grad-CAM overlay

#     Only the combined image is saved.
#     """

#     image_path = Path(image_path)
#     output_path = Path(output_path)

#     if not image_path.exists():
#         raise FileNotFoundError(
#             f"Image not found: {image_path}"
#         )

#     # ------------------------------------------------------------
#     # 1. Load ORIGINAL image
#     # ------------------------------------------------------------

#     original = Image.open(image_path).convert("RGB")
#     original = np.asarray(original)

#     # ------------------------------------------------------------
#     # 2. Apply project's fundus preprocessing
#     # ------------------------------------------------------------

#     processed = preprocess_fundus(original)

#     # ------------------------------------------------------------
#     # 3. Resize CAM to processed image
#     # ------------------------------------------------------------

#     cam_resized = cv2.resize(
#         cam,
#         (processed.shape[1], processed.shape[0]),
#         interpolation=cv2.INTER_LINEAR,
#     )

#     cam_resized = np.clip(
#         cam_resized,
#         0,
#         1,
#     )

#     # ------------------------------------------------------------
#     # 4. Create colour heatmap
#     # ------------------------------------------------------------

#     heatmap_uint8 = np.uint8(
#         cam_resized * 255
#     )

#     heatmap_bgr = cv2.applyColorMap(
#         heatmap_uint8,
#         cv2.COLORMAP_JET,
#     )

#     heatmap_rgb = cv2.cvtColor(
#         heatmap_bgr,
#         cv2.COLOR_BGR2RGB,
#     )

#     # ------------------------------------------------------------
#     # 5. Create overlay
#     # ------------------------------------------------------------

#     overlay = (
#         processed.astype(np.float32) * (1.0 - alpha)
#         + heatmap_rgb.astype(np.float32) * alpha
#     )

#     overlay = np.clip(
#         overlay,
#         0,
#         255,
#     ).astype(np.uint8)

#     # ------------------------------------------------------------
#     # 6. Create four-panel figure
#     # ------------------------------------------------------------

#     figure, axes = plt.subplots(
#         2,
#         2,
#         figsize=(12, 10),
#     )

#     # --------------------------------------------------------
#     # Panel 1 — Original
#     # --------------------------------------------------------

#     axes[0, 0].imshow(original)
#     axes[0, 0].set_title(
#         "Original Fundus Image"
#     )

#     # --------------------------------------------------------
#     # Panel 2 — Preprocessed
#     # --------------------------------------------------------

#     axes[0, 1].imshow(processed)
#     axes[0, 1].set_title(
#         "Preprocessed Image"
#     )

#     # --------------------------------------------------------
#     # Panel 3 — Grad-CAM
#     # --------------------------------------------------------

#     axes[1, 0].imshow(
#         cam_resized,
#         cmap="jet",
#         vmin=0,
#         vmax=1,
#     )

#     axes[1, 0].set_title(
#         "Grad-CAM Heatmap"
#     )

#     # --------------------------------------------------------
#     # Panel 4 — Overlay
#     # --------------------------------------------------------

#     axes[1, 1].imshow(overlay)

#     if (
#         predicted_class is not None
#         and probabilities is not None
#         and class_names is not None
#     ):
#         confidence = probabilities[predicted_class]

#         axes[1, 1].set_title(
#             f"Grad-CAM Overlay\n"
#             f"Prediction: {class_names[predicted_class]} | "
#             f"Confidence: {confidence:.1%}"
#         )
#     else:
#         axes[1, 1].set_title(
#             "Grad-CAM Overlay"
#         )

#     # ------------------------------------------------------------
#     # Remove axes
#     # ------------------------------------------------------------

#     for axis in axes.flat:
#         axis.axis("off")

#     figure.tight_layout()

#     # ------------------------------------------------------------
#     # Save ONLY combined image
#     # ------------------------------------------------------------

#     output_path.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     figure.savefig(
#         output_path,
#         dpi=180,
#         bbox_inches="tight",
#     )

#     plt.close(figure)

#     print(
#         f"Saved Grad-CAM visualization to: {output_path}"
#     )

#     return output_path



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
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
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

