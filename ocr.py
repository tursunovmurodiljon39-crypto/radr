"""OCR engine: EasyOCR (preferred) with automatic Tesseract fallback."""
from __future__ import annotations

import numpy as np

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class OCREngine:
    """Thin wrapper so the rest of the code does not care which backend is used."""

    def __init__(self, prefer: str = "easyocr"):
        self.backend = None
        self.reader = None
        self.error = ""
        if prefer == "easyocr":
            try:
                import easyocr  # type: ignore
                self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                self.backend = "easyocr"
            except Exception as e:  # missing package / model download failed
                self.error = f"EasyOCR yuklanmadi: {e}"
        if self.backend is None:
            try:
                import pytesseract  # type: ignore
                pytesseract.get_tesseract_version()
                self.pytesseract = pytesseract
                self.backend = "tesseract"
            except Exception as e:
                self.error += f" | Tesseract ham topilmadi: {e}"

    @property
    def ready(self) -> bool:
        return self.backend is not None

    def read(self, img: np.ndarray) -> tuple[str, float]:
        """Return (text, confidence 0..1) for a single-line plate image."""
        if not self.ready:
            return "", 0.0
        try:
            if self.backend == "easyocr":
                res = self.reader.readtext(img, allowlist=ALLOWLIST, detail=1, paragraph=False)
                if not res:
                    return "", 0.0
                res.sort(key=lambda r: r[0][0][0])           # left to right
                text = "".join(r[1] for r in res)
                conf = float(np.mean([r[2] for r in res]))
                return text, conf
            cfg = f"--psm 7 -c tessedit_char_whitelist={ALLOWLIST}"
            data = self.pytesseract.image_to_data(img, config=cfg,
                                                  output_type=self.pytesseract.Output.DICT)
            words = [(w, float(c)) for w, c in zip(data["text"], data["conf"]) if w.strip()]
            if not words:
                return "", 0.0
            confs = [c for _, c in words if c > 0]
            # Tesseract reports 0 when a whitelist is used; treat that as 'unknown' (0.5)
            conf = float(np.mean(confs)) / 100.0 if confs else 0.5
            return "".join(w for w, _ in words), conf
        except Exception:
            return "", 0.0
