"""Point-prompted berry segmentation and spectral extraction for IDASNet."""

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from data import build


def load_sam(weights, device):
    """Load a local SAM 2.1 Large checkpoint."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if weights.name != "sam2.1_l.pt":
        raise ValueError("Use the Ultralytics SAM 2.1 Large checkpoint (sam2.1_l.pt).")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    try:
        from ultralytics.models.sam import SAM2Predictor
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to use SAM 2.1 Large.") from exc
    return SAM2Predictor(
        overrides=dict(
            model=str(weights.resolve()),
            task="segment",
            mode="predict",
            imgsz=1024,
            device=device,
            verbose=False,
            save=False,
        )
    )


@torch.inference_mode()
def point_mask(predictor, point, image_shape):
    """Select the highest-confidence mask for one positive point."""
    result = predictor(points=[point], labels=[1], multimask_output=True)[0]
    if result.masks is None or not len(result.masks.data):
        raise ValueError("SAM returned no mask for this point.")
    idx = int(result.boxes.conf.argmax())
    mask = result.masks.data[idx].cpu().numpy()
    if mask.shape != image_shape:
        raise ValueError("Mask dimensions differ from the image.")
    return mask.astype(bool, copy=False)


def roi_indices(mask):
    """Apply the study's ROI scaling to the berry outline."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    outlines = [c[:, 0, :] for c in contours if len(c) >= 3]
    roi = build.build_roi_mask(outlines, build.DEFAULT_ROI_SCALE_FACTOR, shape=mask.shape)
    return np.where(roi)


def mean_spectrum(reflectance):
    """Filter pixels, preprocess their spectra and average each channel within the ROI."""
    keep = build.robust_common_pixel_mask(
        reflectance, build.DEFAULT_OUTLIER_Z_THRESHOLD, build.DEFAULT_OUTLIER_REQUIRED_BAND_FRACTION
    )
    if keep.sum() < build.DEFAULT_MIN_PIXELS:
        raise ValueError("Insufficient pixels in the selected berry region.")
    methods = build.preprocess_roi_pixels(reflectance[keep])
    return np.stack([methods[k].mean(0) for k in build.PROCESSING_METHODS])

