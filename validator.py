"""Plate text cleaning, Uzbekistan format validation and region lookup."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Characters that OCR often confuses, by the class expected at that position
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "B": "8",
            "S": "5", "Z": "2", "G": "6", "T": "7"}
TO_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G", "7": "T", "4": "A"}

# D = digit, L = letter
TEMPLATES = {
    "DDLDDDLL": lambda t: f"{t[:2]} {t[2]} {t[3:6]} {t[6:]}",   # 01 A 123 AA
    "DDDDDLLL": lambda t: f"{t[:2]} {t[2:5]} {t[5:]}",          # 01 123 AAA
}

REGIONS = {
    range(1, 10): "Toshkent shahri",
    range(10, 20): "Toshkent viloyati",
    range(20, 25): "Sirdaryo viloyati",
    range(25, 30): "Jizzax viloyati",
    range(30, 40): "Samarqand viloyati",
    range(40, 50): "Farg'ona viloyati",
    range(50, 60): "Namangan viloyati",
    range(60, 70): "Andijon viloyati",
    range(70, 75): "Qashqadaryo viloyati",
    range(75, 80): "Surxondaryo viloyati",
    range(80, 85): "Buxoro viloyati",
    range(85, 90): "Navoiy viloyati",
    range(90, 95): "Xorazm viloyati",
    range(95, 100): "Qoraqalpog'iston Respublikasi",
}

_STRICT = [re.compile(r"^\d{2}[A-Z]\d{3}[A-Z]{2}$"), re.compile(r"^\d{5}[A-Z]{3}$")]


@dataclass
class PlateText:
    raw: str            # text exactly as OCR returned
    cleaned: str        # uppercase, only A-Z0-9 (after correction if possible)
    formatted: str      # e.g. "01 A 123 AA"
    valid: bool         # matches an Uzbekistan format
    region: str
    fixes: int          # how many characters were corrected


def clean(text: str) -> str:
    """Uppercase and drop everything except A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def region_name(code: str) -> str:
    """Return the region name for a 2-digit code."""
    if not (code and code[:2].isdigit()):
        return "Noma'lum"
    n = int(code[:2])
    for rng, name in REGIONS.items():
        if n in rng:
            return name
    return "Noma'lum"


def _fit(chunk: str, template: str):
    """Try to force `chunk` into `template`, fixing look-alike characters."""
    out, fixes = [], 0
    for ch, kind in zip(chunk, template):
        if kind == "D":
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch]); fixes += 1
            else:
                return None
        else:
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_LETTER:
                out.append(TO_LETTER[ch]); fixes += 1
            else:
                return None
    return "".join(out), fixes


def parse_plate(raw: str) -> PlateText:
    """Clean raw OCR text and try to match it to a valid plate format.

    A sliding window of 8 characters is used so that extra noise
    (like the 'UZ' strip on the plate) does not break the match.
    """
    cleaned = clean(raw)
    best = None  # (fixes, offset, template, text)
    for tpl in TEMPLATES:
        for off in range(0, len(cleaned) - 7):
            fit = _fit(cleaned[off:off + 8], tpl)
            if fit is None:
                continue
            cand = (fit[1], off, tpl, fit[0])
            if best is None or cand[:2] < best[:2]:
                best = cand
    if best is None:
        return PlateText(raw, cleaned, cleaned, False, "Noma'lum", 0)
    fixes, _, tpl, text = best
    return PlateText(raw, text, TEMPLATES[tpl](text), True, region_name(text), fixes)


def is_valid(text: str) -> bool:
    """Strict check on an already cleaned plate string."""
    return any(p.match(clean(text)) for p in _STRICT)
