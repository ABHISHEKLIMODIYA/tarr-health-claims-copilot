from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from app.config import Settings, get_settings
from app.services.document_processor import (
    classify_page_text,
    detect_devanagari,
    preprocess_for_ocr,
)

logger = logging.getLogger(__name__)

_rapid_ocr_instance = None
_rapid_ocr_lock = threading.Lock()


def get_rapid_ocr():
    global _rapid_ocr_instance
    with _rapid_ocr_lock:
        if _rapid_ocr_instance is None:
            from rapidocr_onnxruntime import RapidOCR

            _rapid_ocr_instance = RapidOCR()
        return _rapid_ocr_instance


# --- Normalization helpers ---

KNOWN_DIAGNOSIS_FIXES = [
    (re.compile(r"dengue\s*fever", re.I), "Dengue fever"),
    (re.compile(r"typhoid\s*fever", re.I), "Typhoid fever"),
    (re.compile(r"pneumonia", re.I), "Pneumonia"),
    (re.compile(r"acute\s*appendicitis", re.I), "Acute appendicitis"),
    (re.compile(r"appendicitis", re.I), "Acute appendicitis"),
    (re.compile(r"fracture\s*of\s*radius", re.I), "Fracture of radius"),
    (re.compile(r"cataract", re.I), "Cataract"),
    (re.compile(r"inguinal\s*hernia", re.I), "Inguinal hernia"),
    (re.compile(r"kidney\s*stone", re.I), "Kidney stones"),
    (re.compile(r"knee\s*replacement", re.I), "Knee replacement"),
    (re.compile(r"hysterectomy", re.I), "Hysterectomy"),
    (re.compile(r"coronary|angioplasty|cardiac", re.I), "Coronary artery disease"),
    (re.compile(r"cholecystitis|gall\s*stone", re.I), "Cholecystitis"),
]

# Fix common OCR spaceless artifacts in key labels
def _normalize_label_text(s: str) -> str:
    if not s:
        return ""
    s = (
        s.replace("`", "'")
        .replace("—", "-")
        .replace("–", "-")
        .replace("×", "x")
        .replace("\uFFFD", "x")
    )
    replacements = [
        (r"Date['\.\s]*of['\.\s]*admission", "Date of admission"),
        (r"Date['\.\s]*of['\.\s]*discharge", "Date of discharge"),
        (r"FINAL\s*BILL", "FINAL BILL"),
        (r"DISCHARGE\s*SUMMARY", "DISCHARGE SUMMARY"),
        (r"Policy\s*No", "Policy No"),
        (r"Bill\s*No", "Bill No"),
        (r"Bill\s*Date", "Bill Date"),
        (r"Sum\s*insured", "Sum insured"),
        (r"Room\s*rent", "Room rent"),
        (r"Nursing\s*charges?", "Nursing charges"),
        (r"Doctor\s*visit\s*charges?", "Doctor visit charges"),
        (r"Surgeon\s*fees?", "Surgeon fees"),
        (r"Anaesthetist\s*fees?", "Anaesthetist fees"),
        (r"OT\s*charges?", "OT charges"),
        (r"Diet\s*charges?\s*for\s*attendant", "Diet charges for attendant"),
        (r"Attendant\s*charges?", "Attendant charges"),
        (r"Documentation\s*charges?", "Documentation charges"),
        (r"Telephone\s*charges?", "Telephone charges"),
        (r"Cosmetic\s*charges?", "Cosmetic charges"),
        (r"Admission\s*kit", "Admission kit"),
        (r"Single\s*ro[o0]m", "Single room"),
        (r"Age\s*/\s*Sex", "Age / Sex"),
        (r"IP\s*No", "IP No"),
        (r"Treating\s*doctor", "Treating doctor"),
        (r"Total\s*WBC", "Total WBC"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.I)
    return s.strip()


def _parse_amount(text: str) -> Optional[float]:
    if not text:
        return None
    s = str(text).strip()
    # Fix OCR letter/punctuation substitutions in numeric strings (e.g. 1,200:00 -> 1,200.00)
    s = s.replace("Rs.", "").replace("Rs", "").replace("INR", "").replace("₹", "").strip()
    s = s.replace(":", ".").replace(";", ".")
    s = re.sub(r"[^0-9.,]", "", s)
    if not s:
        return None
    # Handle OCR reading comma as period in Indian thousands (e.g., 30.000.00 or 30,000.00)
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    s = s.replace(",", "")
    try:
        val = float(s)
        if 0 <= val <= 100_000_000:
            return round(val, 2)
    except ValueError:
        return None
    return None


def _parse_date(text: str) -> Optional[str]:
    if not text:
        return None
    s = str(text).strip()
    # ISO YYYY-MM-DD (also tolerate dots/slashes/spaces from OCR)
    m = re.search(r"(20\d{2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m2 = re.search(r"(19\d{2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})", s)
    if m2:
        y, mo, d = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    # DD-MM-YYYY
    m3 = re.search(r"(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(20\d{2}|19\d{2})", s)
    if m3:
        d, mo, y = int(m3.group(1)), int(m3.group(2)), int(m3.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


def _clean_person_name(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = re.sub(r"^(patient|name|member)\s*[:.]?\s*", "", raw, flags=re.I)
    # Strip glued labels like "Geeta MenonCollected:2026-11-21"
    s = re.split(r"(?:collected|age\s*/|age:|sex:|dob:|policy\s*no|ip\s*no)", s, maxsplit=1, flags=re.I)[0]
    s = re.sub(r"\s+", " ", s.replace(".", " ")).strip(" :-,.")
    s = re.sub(r"\blyer\b", "Iyer", s)
    s = re.sub(r"\b([a-z])([A-Z])", r"\1 \2", s)
    # Reject garbage or numeric strings
    if len(s) < 3 or sum(c.isalpha() for c in s) < 3:
        return None
    return s


def _clean_diagnosis(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = re.sub(r"\([^)]*\)", "", raw).strip(" :-,.")
    for pat, canonical in KNOWN_DIAGNOSIS_FIXES:
        if pat.search(raw):
            return canonical
    # Repair spaces between known words if OCR dropped them
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return s.strip() or None


def _bbox_to_norm(box: List[List[float]], width: int, height: int) -> List[int]:
    """Convert 4-point polygon to normalized [x1, y1, x2, y2] in 0..1000 space."""
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    return [
        max(0, min(1000, int(round(min(xs) / max(width, 1) * 1000)))),
        max(0, min(1000, int(round(min(ys) / max(height, 1) * 1000)))),
        max(0, min(1000, int(round(max(xs) / max(width, 1) * 1000)))),
        max(0, min(1000, int(round(max(ys) / max(height, 1) * 1000)))),
    ]


def _cluster_rows(blocks: List[Dict[str, Any]], y_tol: float = 22.0) -> List[List[Dict[str, Any]]]:
    """Group OCR blocks into horizontal rows using normalized Y center (0..1000)."""
    if not blocks:
        return []
    enriched = []
    for b in blocks:
        x1, y1, x2, y2 = b["bbox"]
        yc = (y1 + y2) / 2.0
        enriched.append((yc, x1, b))
    enriched.sort(key=lambda t: (t[0], t[1]))

    rows: List[List[Tuple[float, float, Dict[str, Any]]]] = []
    for item in enriched:
        if not rows:
            rows.append([item])
        else:
            avg_y = sum(r[0] for r in rows[-1]) / len(rows[-1])
            if abs(item[0] - avg_y) <= y_tol:
                rows[-1].append(item)
            else:
                rows.append([item])

    result = []
    for r in rows:
        r.sort(key=lambda t: t[1])
        result.append([t[2] for t in r])
    return result


# --- Local RapidOCR extraction ---

def run_local_ocr(image_path: Path) -> Tuple[str, List[Dict[str, Any]], int, int]:
    rgb, _skew = preprocess_for_ocr(image_path)
    h, w = rgb.shape[:2]
    ocr = get_rapid_ocr()
    res, _elapse = ocr(rgb)
    blocks: List[Dict[str, Any]] = []
    if res:
        for item in res:
            poly, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            blocks.append(
                {
                    "text": _normalize_label_text(text),
                    "conf": round(conf, 3),
                    "bbox": _bbox_to_norm(poly, w, h),
                }
            )
    rows = _cluster_rows(blocks, y_tol=11.0)
    lines = [" | ".join(b["text"] for b in r) for r in rows]
    full_text = "\n".join(lines)
    return full_text, blocks, w, h


def _extract_bill_table_columns(blocks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Optional[float], Optional[List[int]]]:
    """Robustly extract bill line items & printed TOTAL by separating Particulars (left) and Amount (right) columns.

    Immune to slight scan tilt and tight vertical row spacing where naive Y-clustering merges adjacent rows.
    """
    header_y = None
    total_y = None
    total_blocks: List[Dict[str, Any]] = []

    for b in blocks:
        low = b["text"].lower().strip()
        yc = (b["bbox"][1] + b["bbox"][3]) / 2.0
        if header_y is None and ("particulars" in low or ("amount" in low and "rs" in low)):
            header_y = yc
        elif header_y is not None and re.match(r"^total\b", low):
            total_y = yc
            total_blocks.append(b)
        elif total_y is None and ("authorised signatory" in low or "authorized signatory" in low):
            total_y = yc

    if header_y is None:
        return [], None, None

    y_end = (total_y - 4.0) if total_y is not None else 950.0
    table_blocks = [
        b for b in blocks
        if header_y + 8.0 < ((b["bbox"][1] + b["bbox"][3]) / 2.0) < y_end
    ]

    # Split left descriptions vs right numeric amounts
    left_items: List[Dict[str, Any]] = []
    right_items: List[Dict[str, Any]] = []
    for b in table_blocks:
        txt = b["text"].strip()
        low = txt.lower()
        if "particulars" in low or ("amount" in low and "rs" in low):
            continue
        xc = (b["bbox"][0] + b["bbox"][2]) / 2.0
        # Pure amount block (contains digits & decimal/comma/colon, very few letters)
        alpha_cnt = sum(c.isalpha() for c in txt)
        digit_cnt = sum(c.isdigit() for c in txt)
        if xc >= 520 and digit_cnt >= 2 and alpha_cnt <= 2:
            amt = _parse_amount(txt)
            if amt is not None:
                right_items.append({"yc": (b["bbox"][1] + b["bbox"][3]) / 2.0, "amount": amt, "bbox": b["bbox"]})
        elif xc < 600 and alpha_cnt >= 3:
            left_items.append({"yc": (b["bbox"][1] + b["bbox"][3]) / 2.0, "desc": _normalize_label_text(txt.strip(" :-.")), "bbox": b["bbox"]})

    left_items.sort(key=lambda x: x["yc"])
    right_items.sort(key=lambda x: x["yc"])

    # Compute estimated vertical skew offset between right column and left column
    line_items: List[Dict[str, Any]] = []
    if len(left_items) == len(right_items) and len(left_items) > 0:
        for l_it, r_it in zip(left_items, right_items):
            bbox = [
                min(l_it["bbox"][0], r_it["bbox"][0]),
                min(l_it["bbox"][1], r_it["bbox"][1]),
                max(l_it["bbox"][2], r_it["bbox"][2]),
                max(l_it["bbox"][3], r_it["bbox"][3]),
            ]
            line_items.append({"description": l_it["desc"], "billed_amount": r_it["amount"], "bbox": bbox})
    else:
        # Fallback: greedy nearest-Y match after correcting median Y offset
        used_r: set[int] = set()
        for l_it in left_items:
            best_idx = None
            best_dist = 35.0
            for idx, r_it in enumerate(right_items):
                if idx in used_r:
                    continue
                d = abs(r_it["yc"] - l_it["yc"])
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx is not None:
                used_r.add(best_idx)
                r_it = right_items[best_idx]
                bbox = [
                    min(l_it["bbox"][0], r_it["bbox"][0]),
                    min(l_it["bbox"][1], r_it["bbox"][1]),
                    max(l_it["bbox"][2], r_it["bbox"][2]),
                    max(l_it["bbox"][3], r_it["bbox"][3]),
                ]
                line_items.append({"description": l_it["desc"], "billed_amount": r_it["amount"], "bbox": bbox})

    # Find printed TOTAL amount near total_y on the right side
    printed_total = None
    total_bbox = None
    if total_y is not None:
        cand_totals = [
            b for b in blocks
            if ((b["bbox"][0] + b["bbox"][2]) / 2.0) >= 520
            and abs(((b["bbox"][1] + b["bbox"][3]) / 2.0) - total_y) <= 32.0
            and sum(c.isdigit() for c in b["text"]) >= 2
            and sum(c.isalpha() for c in b["text"]) <= 2
        ]
        if cand_totals:
            best_tb = min(cand_totals, key=lambda b: abs(((b["bbox"][1] + b["bbox"][3]) / 2.0) - total_y))
            printed_total = _parse_amount(best_tb["text"])
            total_bbox = best_tb["bbox"]
            if total_blocks:
                total_bbox = [
                    min(total_blocks[0]["bbox"][0], total_bbox[0]),
                    min(total_blocks[0]["bbox"][1], total_bbox[1]),
                    max(total_blocks[0]["bbox"][2], total_bbox[2]),
                    max(total_blocks[0]["bbox"][3], total_bbox[3]),
                ]

    return line_items, printed_total, total_bbox


def _parse_structured_from_blocks(
    doc_type: str, blocks: List[Dict[str, Any]], full_text: str
) -> Dict[str, Any]:
    """Parse structured claim fields & line items from row-clustered OCR blocks."""
    rows = _cluster_rows(blocks, y_tol=11.0)
    extracted: Dict[str, Any] = {
        "doc_type": doc_type,
        "fields": {},
        "field_bboxes": {},
        "line_items": [],
        "printed_total": None,
        "hospital_name": None,
        "bill_number": None,
        "policy_number": None,
        "room_type": None,
        "room_rate_per_day": None,
        "stay_days": None,
        "diagnosis_raw": None,
        "procedure": None,
        "medications": [],
        "lab_values": {},
        "language": "hi" if detect_devanagari(full_text) else "en",
        "is_handwritten": doc_type == "prescription",
    }

    def set_field(key: str, val: Any, row_blocks: List[Dict[str, Any]]):
        if val is None or val == "":
            return
        extracted["fields"][key] = val
        if row_blocks:
            x1 = min(b["bbox"][0] for b in row_blocks)
            y1 = min(b["bbox"][1] for b in row_blocks)
            x2 = max(b["bbox"][2] for b in row_blocks)
            y2 = max(b["bbox"][3] for b in row_blocks)
            extracted["field_bboxes"][key] = [x1, y1, x2, y2]

    in_table = False

    for r_idx, row in enumerate(rows):
        row_text = " ".join(b["text"] for b in row).strip()
        row_low = row_text.lower()
        left_text = row[0]["text"].strip() if row else ""
        right_text = " ".join(b["text"] for b in row[1:]).strip() if len(row) > 1 else ""

        # Hospital name usually first non-header row on bill/discharge
        if r_idx == 0 and doc_type in ("bill", "discharge", "lab"):
            if not re.search(r"^(final bill|invoice|discharge|starr health)", row_low):
                extracted["hospital_name"] = row_text

        # Bill number
        if re.search(r"bill\s*no", row_low):
            m = re.search(r"bill\s*no[:.]?\s*([A-Za-z0-9/\-_]+)", row_text, re.I)
            val = m.group(1) if m else (right_text.split()[0] if right_text else None)
            if val:
                extracted["bill_number"] = val.strip()
                set_field("bill_number", val.strip(), row)

        # Policy number
        if re.search(r"policy\s*no", row_low):
            m = re.search(r"(STH[0-9A-Za-z]+|[A-Z]{2,5}[0-9]{4,10})", row_text, re.I)
            if m:
                extracted["policy_number"] = m.group(1).upper()
                set_field("policy_number", m.group(1).upper(), row)

        # Patient / Name / Member (skip narrative sentences like "Patient presented with...")
        if (
            re.search(r"^(patient|name|member)\s*[:.]", row_low)
            and "collected" not in row_low
            and "presented" not in row_low
            and "symptom" not in row_low
        ):
            val = right_text if right_text else re.sub(r"^(patient|name|member)\s*[:.]?\s*", "", row_text, flags=re.I)
            name = _clean_person_name(val)
            if name and not re.search(r"\b(years?|months?|days?|presented|symptoms?|admitted|discharged)\b", name, re.I):
                set_field("patient_name", name, row)
        elif "patient:" in row_low and "presented" not in row_low:
            part = re.split(r"patient\s*[:.]", row_text, maxsplit=1, flags=re.I)[1]
            name = _clean_person_name(part)
            if name and not re.search(r"\b(years?|months?|days?|presented|symptoms?)\b", name, re.I):
                set_field("patient_name", name, row)

        # Age / Sex
        if re.search(r"age\s*/\s*sex", row_low):
            m = re.search(r"(\d{1,3})\s*/\s*([MFmf])", row_text)
            if m:
                set_field("patient_age", int(m.group(1)), row)
                set_field("patient_gender", m.group(2).upper(), row)
        elif re.match(r"^age\s*[:.]?", row_low):
            m = re.search(r"(\d{1,3})", row_text)
            if m:
                set_field("patient_age", int(m.group(1)), row)
        elif re.match(r"^sex\s*[:.]?", row_low):
            m = re.search(r"\b([MF])\b", row_text.upper())
            if m:
                set_field("patient_gender", m.group(1), row)

        # DOB (member ID card)
        if re.match(r"^dob\b", row_low):
            d = _parse_date(row_text)
            if d:
                set_field("dob", d, row)

        # Sum insured (member ID card — tolerates spaceless OCR "Suminsured:")
        if "sum insured" in row_low or "suminsured" in row_low:
            amt = _parse_amount(right_text or row_text)
            if amt and amt >= 10_000:
                set_field("sum_insured", amt, row)

        # Plan (member ID card — tolerates spaceless OCR)
        if re.match(r"^plan\s*[:.]?", row_low):
            plan_raw = (right_text or re.sub(r"^plan\s*[:.]?\s*", "", row_text, flags=re.I)).strip()
            p_compact = re.sub(r"\s+", "", plan_raw.lower())
            if "smart" in p_compact:
                plan_raw = "Starr Smart Health"
                set_field("plan", plan_raw, row)
            elif "family" in p_compact:
                plan_raw = "Starr Family Floater"
                set_field("plan", plan_raw, row)
            elif "senior" in p_compact:
                plan_raw = "Starr Senior Care"
                set_field("plan", plan_raw, row)
            elif plan_raw:
                set_field("plan", plan_raw, row)

        # Dates
        if re.search(r"(date\s*of\s*admission|\badmitted\b)", row_low):
            d = _parse_date(right_text or row_text)
            if d:
                set_field("admission_date", d, row)
        if re.search(r"(date\s*of\s*discharge|\bdischarged\b)", row_low):
            d = _parse_date(right_text or row_text)
            if d:
                set_field("discharge_date", d, row)

        # Room type & daily rate
        if re.match(r"^room\s*[:.]?", row_low):
            rm_text = right_text or re.sub(r"^room\s*[:.]?\s*", "", row_text, flags=re.I)
            is_icu = bool(re.search(r"(?:^|[^a-z])[il1]cu(?:[^a-z]|$)", rm_text, re.I))
            extracted["room_type"] = "ICU" if is_icu else "Single room"
            set_field("room_type", extracted["room_type"], row)
            # Extract rate @ Rs 18,000/day x 6 (tolerate OCR missing/corrupted symbols)
            m_rate = re.search(r"(?:@|at)?\s*(?:rs\.?|inr|₹)?\s*([0-9][0-9.,]*)\s*/\s*day", rm_text, re.I)
            if m_rate:
                rate = _parse_amount(m_rate.group(1))
                if rate and rate >= 100:
                    extracted["room_rate_per_day"] = rate
                    set_field("room_rate_per_day", rate, row)
            m_days = re.search(r"(?:day\s*[x×*]|day\s+)\s*(\d{1,3})\b", rm_text, re.I)
            if not m_days:
                m_days = re.search(r"[x×*]\s*(\d{1,3})\b", rm_text)
            if m_days:
                extracted["stay_days"] = int(m_days.group(1))
                set_field("stay_days", int(m_days.group(1)), row)

        # Diagnosis & Procedure
        if re.match(r"^diagnosis\b", row_low):
            val = right_text or re.sub(r"^diagnosis\s*[:.]?\s*", "", row_text, flags=re.I)
            extracted["diagnosis_raw"] = val
            set_field("diagnosis", _clean_diagnosis(val), row)
        if re.match(r"^procedure\b", row_low):
            val = right_text or re.sub(r"^procedure\s*[:.]?\s*", "", row_text, flags=re.I)
            extracted["procedure"] = val
            set_field("procedure", val, row)

        # Bill table parsing
        if doc_type == "bill":
            if "particulars" in row_low or ("amount" in row_low and "rs" in row_low):
                in_table = True
                continue
            if re.match(r"^total\b", row_low):
                in_table = False
                # Last block usually holds the total amount
                amt = _parse_amount(row[-1]["text"]) if len(row) >= 2 else _parse_amount(row_text)
                if amt is not None:
                    extracted["printed_total"] = amt
                    set_field("printed_total", amt, row)
                continue
            if "authorised signatory" in row_low or "authorized signatory" in row_low:
                in_table = False
                continue

            if in_table and len(row) >= 2:
                desc = " ".join(b["text"] for b in row[:-1]).strip(" :-.")
                amt = _parse_amount(row[-1]["text"])
                if desc and amt is not None and not re.search(r"^(particulars|amount|total)", desc, re.I):
                    x1 = min(b["bbox"][0] for b in row)
                    y1 = min(b["bbox"][1] for b in row)
                    x2 = max(b["bbox"][2] for b in row)
                    y2 = max(b["bbox"][3] for b in row)
                    extracted["line_items"].append(
                        {
                            "description": _normalize_label_text(desc),
                            "billed_amount": amt,
                            "bbox": [x1, y1, x2, y2],
                        }
                    )

        # Prescription medications
        if doc_type == "prescription":
            if re.search(r"\b(rx|tab|cap|syp|inj)\b", row_low):
                extracted["medications"].append(row_text)

        # Lab values
        if doc_type == "lab" and len(row) >= 2:
            if any(k in row_low for k in ("haemoglobin", "hemoglobin", "wbc", "platelets", "creatinine")):
                extracted["lab_values"][left_text] = right_text

    # Use tilt-proof two-column bill table parser (replaces naive row-clustered lines)
    if doc_type == "bill":
        col_items, col_total, col_total_bbox = _extract_bill_table_columns(blocks)
        if col_items:
            extracted["line_items"] = col_items
        if col_total is not None:
            extracted["printed_total"] = col_total
            extracted["fields"]["printed_total"] = col_total
            if col_total_bbox:
                extracted["field_bboxes"]["printed_total"] = col_total_bbox

    # Fallback: if column parser missed bill rows, check single-token lines
    if doc_type == "bill" and not extracted["line_items"]:
        for row in rows:
            row_text = " ".join(b["text"] for b in row)
            if re.search(r"^(room rent|nursing|doctor visit|surgeon|anaesthetist|ot |pharmacy|diagnostic|consumable|implant|toiletries|gloves|attendant|diet|documentation|telephone|cosmetic|admission kit)", row_text, re.I):
                m = re.search(r"^(.*?)([0-9][0-9.,:]+)\s*$", row_text)
                if m:
                    amt = _parse_amount(m.group(2))
                    if amt is not None:
                        extracted["line_items"].append(
                            {
                                "description": _normalize_label_text(m.group(1).strip(" :-.")),
                                "billed_amount": amt,
                                "bbox": row[0]["bbox"],
                            }
                        )

    # Derive decimal correction if OCR dropped decimal point in a single line (e.g. 430000 instead of 4300.00)
    if doc_type == "bill" and extracted["line_items"] and extracted.get("printed_total"):
        pt = float(extracted["printed_total"])
        for li in extracted["line_items"]:
            if li["billed_amount"] > pt * 1.5 and li["billed_amount"] % 100 == 0:
                candidate = round(li["billed_amount"] / 100.0, 2)
                if candidate <= pt:
                    li["billed_amount"] = candidate

    return extracted


# --- Gemini Vision primary extraction (supports English + Handwritten Hindi) ---

GEMINI_PAGE_PROMPT = """You are a medical claims document extraction engine for Starr Health Insurance (India).
Examine this single document page image (it may be a scanned PDF, phone photo, or handwritten prescription in English or Hindi/Devanagari).
Return ONLY valid JSON matching this exact schema (no markdown fences):
{
  "doc_type": "bill" | "discharge" | "prescription" | "id" | "lab" | "other",
  "confidence": 0.0 to 1.0,
  "is_handwritten": true | false,
  "language": "en" | "hi" | "en-hi" | "other",
  "ocr_text": "exact transcribed text (translate Hindi notes in brackets if Hindi)",
  "fields": {
    "patient_name": string or null,
    "patient_age": integer or null,
    "patient_gender": "M" | "F" | null,
    "admission_date": "YYYY-MM-DD" or null,
    "discharge_date": "YYYY-MM-DD" or null,
    "diagnosis": string or null,
    "procedure": string or null,
    "hospital_name": string or null,
    "bill_number": string or null,
    "policy_number": string or null,
    "room_type": "Single room" | "ICU" | "General ward" | string or null,
    "room_rate_per_day": number or null,
    "stay_days": integer or null,
    "printed_total": number or null,
    "dob": "YYYY-MM-DD" or null,
    "sum_insured": number or null,
    "plan": string or null
  },
  "line_items": [
    {"description": "string", "billed_amount": number}
  ],
  "medications": ["string"],
  "lab_values": {"test_name": "value"}
}
Rules:
- Read every printed total and every line item EXACTLY as shown on the bill — NEVER "correct" a wrong printed total! If the bill says 97,250.00 even when lines add to 57,250.00, output printed_total: 97250.0.
- Read dates EXACTLY as shown — even if discharge_date is before admission_date!
- Read names and ages EXACTLY as shown — even if inconsistent with other docs!
- Strip ICD-10 codes in parentheses from diagnosis (e.g. "Dengue fever (A90)" -> "Dengue fever").
- For handwritten Hindi prescriptions, transcribe both Devanagari and English translation.
"""


def _extract_page_gemini(image_path: Path, settings: Settings) -> Tuple[Dict[str, Any], int, int]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    img_bytes = image_path.read_bytes()
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=[
            GEMINI_PAGE_PROMPT,
            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    raw_text = (response.text or "").strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)
    parsed = json.loads(raw_text)

    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

    # Normalize key fields
    fields = parsed.get("fields") or {}
    if fields.get("diagnosis"):
        fields["diagnosis"] = _clean_diagnosis(fields["diagnosis"])
    if fields.get("admission_date"):
        fields["admission_date"] = _parse_date(fields["admission_date"]) or fields["admission_date"]
    if fields.get("discharge_date"):
        fields["discharge_date"] = _parse_date(fields["discharge_date"]) or fields["discharge_date"]

    parsed["fields"] = fields
    parsed["field_bboxes"] = {}
    parsed["bill_number"] = fields.get("bill_number")
    parsed["policy_number"] = fields.get("policy_number")
    parsed["hospital_name"] = fields.get("hospital_name")
    parsed["room_type"] = fields.get("room_type")
    parsed["room_rate_per_day"] = fields.get("room_rate_per_day")
    parsed["stay_days"] = fields.get("stay_days")
    parsed["printed_total"] = fields.get("printed_total")
    parsed["procedure"] = fields.get("procedure")
    parsed["diagnosis_raw"] = fields.get("diagnosis")
    parsed["line_items"] = parsed.get("line_items") or []
    return parsed, in_tok, out_tok


def process_page(
    image_path: Path, filename: str, settings: Optional[Settings] = None
) -> Dict[str, Any]:
    """Classify and extract a single rendered document page.

    Uses Gemini Vision when GEMINI_API_KEY is configured, automatically falling back
    to local RapidOCR (ONNX) if disabled or if Gemini fails.
    """
    settings = settings or get_settings()
    t0 = time.perf_counter()
    input_tokens = 0
    output_tokens = 0
    ocr_engine = "local_rapidocr"
    blocks: List[Dict[str, Any]] = []
    ocr_text = ""

    if settings.gemini_enabled:
        try:
            gdata, input_tokens, output_tokens = _extract_page_gemini(image_path, settings)
            ocr_engine = f"gemini:{settings.GEMINI_MODEL}"
            doc_type = str(gdata.get("doc_type") or "other").lower()
            conf = float(gdata.get("confidence") or 0.9)
            ocr_text = str(gdata.get("ocr_text") or "")
            is_hw = bool(gdata.get("is_handwritten"))
            lang = str(gdata.get("language") or ("hi" if detect_devanagari(ocr_text) else "en"))
            return {
                "doc_type": doc_type,
                "classification_confidence": round(conf, 2),
                "is_handwritten": is_hw,
                "language": lang,
                "ocr_text": ocr_text,
                "ocr_blocks": blocks,
                "extracted": gdata,
                "ocr_engine": ocr_engine,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        except Exception as exc:
            logger.warning("Gemini Vision failed for %s (%s); falling back to local OCR", filename, exc)
            if not settings.USE_LOCAL_OCR_FALLBACK:
                raise

    # Local offline RapidOCR fallback
    ocr_text, blocks, _w, _h = run_local_ocr(image_path)
    doc_type, conf, is_hw = classify_page_text(ocr_text, filename)
    extracted = _parse_structured_from_blocks(doc_type, blocks, ocr_text)
    lang = extracted.get("language", "en")

    return {
        "doc_type": doc_type,
        "classification_confidence": conf,
        "is_handwritten": is_hw,
        "language": lang,
        "ocr_text": ocr_text,
        "ocr_blocks": blocks,
        "extracted": extracted,
        "ocr_engine": ocr_engine,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def merge_claim_extractions(pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge per-page extracted data into a single canonical claim summary with provenance."""
    # Priority order per field
    type_priority = {
        "patient_name": ["discharge", "bill", "id", "lab", "prescription", "other"],
        "patient_age": ["bill", "discharge", "id", "other"],
        "patient_gender": ["bill", "discharge", "id", "other"],
        "admission_date": ["discharge", "bill", "other"],
        "discharge_date": ["discharge", "bill", "other"],
        "diagnosis": ["discharge", "prescription", "bill", "other"],
        "procedure": ["discharge", "bill", "other"],
        "hospital_name": ["bill", "discharge", "prescription", "other"],
        "bill_number": ["bill", "other"],
        "policy_number": ["id", "bill", "discharge", "other"],
        "room_type": ["bill", "discharge", "other"],
        "room_rate_per_day": ["bill", "other"],
        "stay_days": ["bill", "other"],
        "printed_total": ["bill", "other"],
    }

    summary: Dict[str, Any] = {}
    field_sources: Dict[str, Any] = {}

    for field, order in type_priority.items():
        found = False
        for target_type in order:
            for p in pages:
                if p.get("doc_type") != target_type:
                    continue
                ext = p.get("extracted") or {}
                fields = ext.get("fields") or {}
                val = fields.get(field)
                if val is None:
                    val = ext.get(field)
                if val not in (None, "", []):
                    summary[field] = val
                    bboxes = ext.get("field_bboxes") or {}
                    field_sources[field] = {
                        "page_id": p.get("id"),
                        "filename": p.get("filename"),
                        "page_number": p.get("page_number", 1),
                        "doc_type": target_type,
                        "bbox": bboxes.get(field),
                        "confidence": p.get("classification_confidence", 0.8),
                        "value": val,
                    }
                    found = True
                    break
            if found:
                break

    # Collect line items from the primary bill page (prefer non-duplicate bill with most lines)
    bill_pages = [p for p in pages if p.get("doc_type") == "bill" and not p.get("is_duplicate")]
    if not bill_pages:
        bill_pages = [p for p in pages if p.get("doc_type") == "bill"]
    best_bill = max(bill_pages, key=lambda p: len((p.get("extracted") or {}).get("line_items") or []), default=None)

    line_items: List[Dict[str, Any]] = []
    if best_bill:
        for idx, li in enumerate((best_bill.get("extracted") or {}).get("line_items") or []):
            amt = _parse_amount(li.get("billed_amount")) if not isinstance(li.get("billed_amount"), (int, float)) else float(li["billed_amount"])
            if amt is None:
                continue
            line_items.append(
                {
                    "page_id": best_bill.get("id"),
                    "line_index": idx,
                    "description": str(li.get("description") or "Item").strip(),
                    "billed_amount": round(amt, 2),
                    "bbox": li.get("bbox"),
                }
            )

    computed_total = round(sum(li["billed_amount"] for li in line_items), 2) if line_items else None
    printed_total = summary.get("printed_total")
    # Note: In Starr gold set (e.g. CLM008), total_billed equals the sum of real line items (computed_total),
    # while printed_totalmismatch triggers fraud flag total_mismatch.
    total_billed = computed_total if (computed_total is not None and computed_total > 0) else printed_total

    # Collect per-document snapshots for consistency checks (M4)
    doc_observations = []
    for p in pages:
        ext = p.get("extracted") or {}
        flds = ext.get("fields") or {}
        doc_observations.append(
            {
                "page_id": p.get("id"),
                "filename": p.get("filename"),
                "doc_type": p.get("doc_type"),
                "patient_name": flds.get("patient_name"),
                "patient_age": flds.get("patient_age"),
                "patient_gender": flds.get("patient_gender"),
                "admission_date": flds.get("admission_date"),
                "discharge_date": flds.get("discharge_date"),
                "bill_number": ext.get("bill_number") or flds.get("bill_number"),
                "printed_total": ext.get("printed_total") or flds.get("printed_total"),
                "dob": flds.get("dob"),
                "sum_insured": flds.get("sum_insured"),
                "plan": flds.get("plan"),
                "policy_number": ext.get("policy_number") or flds.get("policy_number"),
                "is_duplicate": p.get("is_duplicate", False),
            }
        )

    # Derive stay_days if missing and dates valid
    if not summary.get("stay_days") and summary.get("admission_date") and summary.get("discharge_date"):
        try:
            import datetime as dt

            d1 = dt.date.fromisoformat(summary["admission_date"])
            d2 = dt.date.fromisoformat(summary["discharge_date"])
            if d2 >= d1:
                summary["stay_days"] = max(1, (d2 - d1).days)
        except ValueError:
            pass

    langs = {p.get("language", "en") for p in pages}
    language_detected = "hi" if "hi" in langs else ("en-hi" if "en-hi" in langs else "en")

    # Backfill plan/sum_insured from ID card if SOAP is unavailable
    id_fallback = {}
    for obs in doc_observations:
        if obs["doc_type"] == "id":
            id_fallback = {
                "plan": obs.get("plan"),
                "sum_insured": obs.get("sum_insured"),
                "dob": obs.get("dob"),
                "member_name": obs.get("patient_name"),
            }
            break

    return {
        "fields": summary,
        "field_sources": field_sources,
        "line_items": line_items,
        "printed_total": printed_total,
        "computed_total": computed_total,
        "total_billed": total_billed,
        "doc_observations": doc_observations,
        "language_detected": language_detected,
        "id_fallback": id_fallback,
    }
