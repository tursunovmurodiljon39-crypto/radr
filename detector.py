"""License plate detection: classical OpenCV (3 modes) + optional YOLOv8."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

YOLO_WEIGHTS = Path(__file__).resolve().parent / "models" / "plate.pt"
MODES = ["auto", "canny", "adaptive", "morphology"]
_MAX_W = 1000  # working width for detection
_YOLO_MODEL = None


@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    score: float
    method: str

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def _iou(a: Candidate, b: Candidate) -> float:
    ax2, ay2, bx2, by2 = a.x + a.w, a.y + a.h, b.x + b.w, b.y + b.h
    iw = max(0, min(ax2, bx2) - max(a.x, b.x))
    ih = max(0, min(ay2, by2) - max(a.y, b.y))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union else 0.0


def _score(contour, w: int, h: int, img_area: float) -> float | None:
    """Score a contour as a plate candidate; None if it clearly is not one."""
    x, y, bw, bh = cv2.boundingRect(contour)
    if bh == 0 or bw == 0:
        return None
    ratio = bw / bh
    area_ratio = (bw * bh) / img_area
    if not (2.0 <= ratio <= 6.5) or not (0.0015 <= area_ratio <= 0.30):
        return None
    if bw < 60 or bh < 15:
        return None
    rectangularity = cv2.contourArea(contour) / float(bw * bh)
    ratio_fit = 1.0 - min(abs(ratio - 4.6) / 4.6, 1.0)      # Uzbek plate ~ 520x112
    size_fit = min(area_ratio / 0.02, 1.0)
    # plates sit in the lower 2/3 of the car photo: small bonus
    pos_fit = 1.0 if (y + bh / 2) / h > 0.35 else 0.6
    return 0.35 * ratio_fit + 0.25 * rectangularity + 0.25 * size_fit + 0.15 * pos_fit


def _contours_canny(gray, lo=30, hi=200):
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(blur, lo, hi)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def _contours_adaptive(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 19, 9)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3)))
    cnts, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def _contours_morph(gray):
    # black-hat finds dark text on light plate, Sobel finds vertical strokes
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect)
    grad = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1)
    grad = np.absolute(grad)
    mn, mx = grad.min(), grad.max()
    grad = (255 * (grad - mn) / (mx - mn + 1e-6)).astype("uint8")
    grad = cv2.GaussianBlur(grad, (5, 5), 0)
    grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 5)))
    th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    th = cv2.erode(th, None, iterations=2)
    th = cv2.dilate(th, None, iterations=3)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def _detect_yolo(img: np.ndarray) -> list[Candidate]:
    """Optional YOLOv8 detection. Returns [] if weights/ultralytics are missing."""
    if not YOLO_WEIGHTS.exists():
        return []
    try:
        global _YOLO_MODEL
        if _YOLO_MODEL is None:                      # load weights only once
            from ultralytics import YOLO  # type: ignore
            _YOLO_MODEL = YOLO(str(YOLO_WEIGHTS))
        res = _YOLO_MODEL.predict(img, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            out.append(Candidate(x1, y1, x2 - x1, y2 - y1, 1.0 + float(b.conf[0]), "yolo"))
        return out
    except Exception:
        return []


def find_candidates(img: np.ndarray, mode: str = "auto", max_candidates: int = 6) -> list[Candidate]:
    """Return plate candidates (original image coordinates), best first."""
    cands: list[Candidate] = []
    if mode == "auto":
        cands += _detect_yolo(img)

    scale = min(1.0, _MAX_W / img.shape[1])
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area = float(h * w)

    funcs = {"canny": _contours_canny, "adaptive": _contours_adaptive, "morphology": _contours_morph}
    todo = list(funcs) if mode == "auto" else [mode]
    for name in todo:
        for c in funcs[name](gray):
            s = _score(c, w, h, area)
            if s is None:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            # pad a little and map back to the original resolution
            pad_x, pad_y = int(bw * 0.04), int(bh * 0.10)
            x, y = max(x - pad_x, 0), max(y - pad_y, 0)
            bw, bh = min(bw + 2 * pad_x, w - x), min(bh + 2 * pad_y, h - y)
            cands.append(Candidate(int(x / scale), int(y / scale), int(bw / scale),
                                   int(bh / scale), s, name))

    # non-maximum suppression
    cands.sort(key=lambda c: c.score, reverse=True)
    kept: list[Candidate] = []
    for c in cands:
        if all(_iou(c, k) < 0.4 for k in kept):
            kept.append(c)
        if len(kept) >= max_candidates:
            break
    return kept


def draw_box(img: np.ndarray, cand: Candidate, color=(0, 200, 0)) -> np.ndarray:
    """Return a copy of img with a rectangle around the candidate."""
    out = img.copy()
    t = max(2, img.shape[1] // 300)
    cv2.rectangle(out, (cand.x, cand.y), (cand.x + cand.w, cand.y + cand.h), color, t)
    return out


def crop(img: np.ndarray, cand: Candidate) -> np.ndarray:
    return img[cand.y:cand.y + cand.h, cand.x:cand.x + cand.w]
