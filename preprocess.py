"""Preprocessing of a cropped plate image to make OCR easier."""
from __future__ import annotations

import cv2
import numpy as np

_TARGET_H = 120


def to_gray_enhanced(plate_bgr: np.ndarray) -> np.ndarray:
    """Upscale, grayscale, denoise and boost contrast (CLAHE)."""
    h, w = plate_bgr.shape[:2]
    scale = _TARGET_H / max(h, 1)
    img = cv2.resize(plate_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold; make sure text is dark on a light background."""
    th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if th.mean() < 127:       # mostly black -> inverted plate
        th = cv2.bitwise_not(th)
    return th


def add_border(img: np.ndarray, size: int = 10) -> np.ndarray:
    """White border helps Tesseract/EasyOCR with text touching the edge."""
    return cv2.copyMakeBorder(img, size, size, size, size, cv2.BORDER_CONSTANT, value=255)


def variants(plate_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """All image variants that will be sent to OCR."""
    gray = to_gray_enhanced(plate_bgr)
    th = binarize(gray)
    return {"gray": add_border(gray), "binary": add_border(th)}
