"""Shared model definition, preprocessing, and inference helpers for BRISC 2025."""

from pathlib import Path
from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
IMG_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    """Select the best available compute device (Apple MPS -> CUDA -> CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_multitask_model(
    device: torch.device | None = None,
    pretrained_encoder: bool = True,
) -> nn.Module:
    """Build U-Net with ConvNeXt-Tiny encoder and 4-class auxiliary head."""
    model = smp.Unet(
        encoder_name="tu-convnext_tiny",
        encoder_weights="imagenet" if pretrained_encoder else None,
        in_channels=3,
        classes=1,
        aux_params={
            "pooling": "avg",
            "dropout": 0.2,
            "classes": len(CLASS_NAMES),
        },
    )
    if device is not None:
        model = model.to(device)
    return model


def load_multitask_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, bool, str]:
    """Load trained checkpoint if present; otherwise return an untrained demo model."""
    model = build_multitask_model(device=device, pretrained_encoder=False)
    if checkpoint_path.exists():
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        return (
            model,
            True,
            f"Checkpoint terlatih aktif: `{checkpoint_path.name}` pada device `{device}`.",
        )

    model.eval()
    return (
        model,
        False,
        (
            f"Checkpoint `{checkpoint_path}` belum ditemukan. "
            "UI berjalan dalam **mode demo (bobot belum dilatih)** — "
            "jalankan training di `model/model.ipynb` untuk hasil prediksi akurat."
        ),
    )


def _letterbox_transform(img_size: int = IMG_SIZE) -> A.Compose:
    """Aspect-ratio preserving resize and zero-padding to square img_size."""
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size,
            min_width=img_size,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
        ),
    ])


def _normalize_tensor_transform() -> A.Compose:
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def create_mask_overlay(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.45,
    color: tuple[int, int, int] = (255, 64, 64),
) -> np.ndarray:
    """Blend a binary mask onto an RGB image with contour highlights."""
    overlay = image_rgb.copy()
    mask_bool = binary_mask > 0
    if not mask_bool.any():
        return overlay

    color_arr = np.array(color, dtype=np.float32)
    blended = (1.0 - alpha) * overlay[mask_bool].astype(np.float32) + alpha * color_arr
    overlay[mask_bool] = np.clip(blended, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(overlay, contours, -1, (255, 220, 0), 1)
    return overlay


def predict_mri(
    model: nn.Module,
    image_rgb: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
    overlay_alpha: float = 0.45,
) -> dict[str, Any]:
    """Run multi-task classification and segmentation inference on an RGB MRI slice."""
    if image_rgb.ndim == 2:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    elif image_rgb.shape[2] == 4:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2RGB)

    letterboxed = _letterbox_transform(IMG_SIZE)(image=image_rgb)["image"]
    tensor = _normalize_tensor_transform()(image=letterboxed)["image"]

    model.eval()
    with torch.no_grad():
        mask_logits, cls_logits = model(tensor.unsqueeze(0).to(device))
        probs = torch.softmax(cls_logits[0], dim=0).cpu().numpy()
        mask_prob = torch.sigmoid(mask_logits[0, 0]).cpu().numpy()

    prob_dict = {name: float(p) for name, p in zip(CLASS_NAMES, probs)}
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    pred_conf = float(probs[pred_idx])

    mask_bool = mask_prob > threshold
    binary_mask = (mask_bool.astype(np.uint8)) * 255
    tumor_area_pct = float(mask_bool.mean() * 100.0)
    overlay_image = create_mask_overlay(letterboxed, binary_mask, alpha=overlay_alpha)

    return {
        "overlay_image": overlay_image,
        "binary_mask": binary_mask,
        "probabilities": prob_dict,
        "pred_label": pred_label,
        "pred_conf": pred_conf,
        "tumor_area_pct": tumor_area_pct,
    }
