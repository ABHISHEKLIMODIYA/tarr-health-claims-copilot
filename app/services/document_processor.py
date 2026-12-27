from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image

logger = logging.getLogger(__name__)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = 16) -> str:
    """Compute perceptual difference hash (256-bit hex string) for image dedup."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 256
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def render_file_to_images(file_path: Path, output_dir: Path, dpi: int = 180) -> List[Dict[str, Any]]:
    """Render a PDF (one or multiple pages) or image file to PNG page artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = file_path.suffix.lower()
    pages: List[Dict[str, Any]] = []
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", file_path.stem)

    if suffix == ".pdf":
        doc = pymupdf.open(str(file_path))
        try:
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=dpi)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
                elif pix.n == 1:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                out_path = output_dir / f"{safe_stem}_p{idx}.png"
                Image.fromarray(img).save(out_path, format="PNG")
                pages.append(
                    {
                        "page_number": idx,
                        "image_path": out_path,
                        "width": img.shape[1],
                        "height": img.shape[0],
                        "embedded_text": page.get_text("text") or "",
                        "dhash": compute_dhash(img),
                    }
                )
        finally:
            doc.close()
    else:
        pil_img = Image.open(file_path).convert("RGB")
        # Resize very large phone photos for fast OCR while preserving legibility
        max_side = 2200
        if max(pil_img.size) > max_side:
            pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img = np.array(pil_img)
        out_path = output_dir / f"{safe_stem}_p1.png"
        pil_img.save(out_path, format="PNG")
        pages.append(
            {
                "page_number": 1,
                "image_path": out_path,
                "width": img.shape[1],
                "height": img.shape[0],
                "embedded_text": "",
                "dhash": compute_dhash(img),
            }
        )
    return pages


def preprocess_for_ocr(image_path: Path) -> Tuple[np.ndarray, float]:
    """Load RGB image, gently deskew tilted scans if needed, return (rgb_image, skew_angle)."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        rgb = np.array(Image.open(image_path).convert("RGB"))
        return rgb, 0.0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Estimate skew angle using text pixel bounding box (robust for small tilts < 12 deg)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    angle = 0.0
    if len(coords) > 500:
        rect = cv2.minAreaRect(coords)
        raw_angle = rect[-1]
        if raw_angle < -45:
            angle = -(90 + raw_angle)
        elif raw_angle > 45:
            angle = 90 - raw_angle
        else:
            angle = -raw_angle
        # Only deskew plausible scan tilts (0.6° to 10°)
        if abs(angle) < 0.6 or abs(angle) > 10.0:
            angle = 0.0

    if angle != 0.0:
        h, w = bgr.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        bgr = cv2.warpAffine(
            bgr, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, round(angle, 2)


def detect_devanagari(text: str) -> bool:
    """Return True if text contains Hindi/Devanagari script characters."""
    if not text:
        return False
    dev_count = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    return dev_count >= 4


def classify_page_text(text: str, filename: str = "") -> Tuple[str, float, bool]:
    """Classify a document page into bill | discharge | prescription | id | lab | other.

    Returns (doc_type, confidence, is_handwritten_hint).
    """
    low = re.sub(r"\s+", " ", (text or "").lower())
    compact = re.sub(r"[^a-z0-9\u0900-\u097f]", "", low)

    scores: Dict[str, float] = {
        "bill": 0.0,
        "discharge": 0.0,
        "prescription": 0.0,
        "id": 0.0,
        "lab": 0.0,
    }

    # Bill indicators
    for kw, wt in [
        ("final bill", 4.0), ("finalbill", 4.0), ("invoice", 3.0), ("bill no", 2.5),
        ("billno", 2.5), ("particulars", 2.5), ("amount (rs", 2.5), ("room rent", 2.0),
        ("roomrent", 2.0), ("nursing charge", 1.5), ("gstin", 2.0), ("total", 1.0),
        ("बिल", 3.5), ("कुल राशि", 3.0), ("चालान", 3.0),
    ]:
        if kw in low or kw.replace(" ", "") in compact:
            scores["bill"] += wt

    # Discharge summary indicators
    for kw, wt in [
        ("discharge summary", 5.0), ("dischargesummary", 5.0), ("course in hospital", 3.5),
        ("courseinhospital", 3.5), ("date of admission", 2.0), ("date of discharge", 2.0),
        ("diagnosis", 2.0), ("ip no", 2.0), ("treating doctor", 2.0), ("medical management", 1.5),
        ("छुट्टी", 3.5), ("डिस्चार्ज", 3.5), ("निदान", 2.5),
    ]:
        if kw in low or kw.replace(" ", "") in compact:
            scores["discharge"] += wt

    # Prescription indicators (also hints handwriting)
    rx_hits = 0
    for kw, wt in [
        ("mbbs", 2.5), ("rx ", 3.0), ("tab ", 2.5), ("cap ", 2.5), ("syp ", 2.5),
        ("inj ", 2.0), ("1-0-1", 3.0), ("1-0-0", 3.0), ("0-0-1", 3.0), ("sos", 2.0),
        ("pantoprazole", 2.5), ("ibuprofen", 2.5), ("amoxiclav", 2.5), ("paracetamol", 2.5),
        ("दवा", 3.0), ("गोली", 3.0), ("पर्चा", 3.5), ("डॉ", 2.0),
    ]:
        if kw in low or (len(kw) >= 4 and kw.replace(" ", "") in compact):
            scores["prescription"] += wt
            rx_hits += 1

    # Member ID indicators
    for kw, wt in [
        ("starr health insurance", 5.0), ("starrhealthinsurance", 5.0),
        ("member:", 2.5), ("policy no", 2.0), ("sum insured", 3.0),
        ("suminsured", 3.0), ("dob:", 2.5), ("plan:", 2.0), ("tpa id", 2.5),
        ("uhid", 2.0), ("बीमा कार्ड", 3.5), ("पहचान", 2.5),
    ]:
        if kw in low or kw.replace(" ", "") in compact:
            scores["id"] += wt

    # Lab report indicators
    for kw, wt in [
        ("diagnostics lab", 4.5), ("diagnosticslab", 4.5), ("haemoglobin", 3.5),
        ("hemoglobin", 3.5), ("total wbc", 3.0), ("platelets", 3.0), ("creatinine", 3.0),
        ("cumm", 2.5), ("g/dl", 2.5), ("mg/dl", 2.5), ("collected:", 2.5),
        ("pathology", 3.0), ("laboratory", 2.5), ("cbc", 2.0),
    ]:
        if kw in low or kw.replace(" ", "") in compact:
            scores["lab"] += wt

    # Avoid misclassifying discharge summary as bill if both share admitted/discharged
    best_type = max(scores, key=lambda k: scores[k])
    best_score = scores[best_type]
    if best_score < 2.0:
        return "other", 0.35, rx_hits >= 1

    total = sum(scores.values())
    confidence = min(0.99, round(best_score / max(total, 1.0) * 1.15, 2))
    is_handwritten = best_type == "prescription"
    return best_type, confidence, is_handwritten
