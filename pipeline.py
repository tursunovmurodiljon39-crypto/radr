"""End-to-end pipeline: image -> detection -> preprocessing -> OCR -> validation."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import detector
import preprocess
from ocr import OCREngine
from validator import PlateText, parse_plate


@dataclass
class Result:
    found: bool = False
    plate: PlateText | None = None
    confidence: float = 0.0
    box: detector.Candidate | None = None
    annotated: np.ndarray | None = None
    crop: np.ndarray | None = None
    processed: np.ndarray | None = None
    method: str = ""
    message: str = ""
    tried: list = field(default_factory=list)   # debug: all candidates + text


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode uploaded bytes into a BGR image (None if corrupted)."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _rank(plate: PlateText, conf: float, det_score: float) -> float:
    """Higher is better. A valid format dominates, then OCR confidence."""
    return (2.0 if plate.valid else 0.0) - 0.15 * plate.fixes + conf + 0.3 * det_score


def recognize(img: np.ndarray, ocr: OCREngine, mode: str = "auto") -> Result:
    """Run the whole ANPR pipeline on one image."""
    res = Result()
    if img is None or img.size == 0:
        res.message = "Rasm o'qilmadi (fayl buzilgan bo'lishi mumkin)."
        return res
    if not ocr.ready:
        res.message = f"OCR ishlamayapti. {ocr.error}"
        return res

    cands = detector.find_candidates(img, mode=mode)
    if not cands:
        res.message = "Raqam topilmadi. Boshqa rejimni sinab ko'ring (adaptive / morphology)."
        return res

    best = None
    for c in cands:
        crop = detector.crop(img, c)
        if crop.size == 0:
            continue
        local_best = None
        for name, var in preprocess.variants(crop).items():
            text, conf = ocr.read(var)
            if not text:
                continue
            plate = parse_plate(text)
            r = _rank(plate, conf, c.score)
            if local_best is None or r > local_best[0]:
                local_best = (r, plate, conf, var)
        if local_best is None:
            res.tried.append((c, ""))
            continue
        res.tried.append((c, local_best[1].formatted))
        if best is None or local_best[0] > best[0]:
            best = (*local_best, c, crop)

    if best is None:
        res.box = cands[0]
        res.annotated = detector.draw_box(img, cands[0], (0, 165, 255))
        res.crop = detector.crop(img, cands[0])
        res.message = "Raqam joyi topildi, lekin matnni o'qib bo'lmadi."
        return res

    _, plate, conf, var, cand, crop = best
    res.found = True
    res.plate, res.confidence, res.box, res.crop = plate, conf, cand, crop
    res.processed, res.method = var, cand.method
    res.annotated = detector.draw_box(img, cand, (0, 200, 0) if plate.valid else (0, 165, 255))
    res.message = "OK" if plate.valid else "Matn o'qildi, lekin format Oʻzbekiston raqamiga mos emas."
    return res


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
