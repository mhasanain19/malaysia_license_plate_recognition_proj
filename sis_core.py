"""
=============================================================================
SIS CORE MODULE - State Identification System
=============================================================================

Handles plate type detection, OCR character extraction, and state mapping
for Malaysian licence plates.

Image processing pipeline:
  - Grayscale + CLAHE contrast enhancement
  - Unsharp-mask sharpening (optional, for blurry crops)
  - Gaussian blur (noise reduction before thresholding)
  - Otsu global threshold  OR  Adaptive mean threshold
  - Morphological opening (character cleanup)
  - White border padding (prevents Tesseract edge-character dropout)
  - Size-adaptive trimming (zero trim for tiny crops)
  - Auto-invert for near-black plate crops (e.g. military tanks)

OCR: Tesseract v5 via pytesseract
  - PSM modes 6, 7, 8, 11, 13 tried per preprocessed image
  - Three preprocessing variants per scale (Otsu / sharpen / adaptive)
  - Candidates sanitised (leading digits stripped, trailing noise stripped)
  - Best candidate selected by Malaysian plate pattern scoring
=============================================================================
"""

import cv2          # type: ignore
import numpy as np  # type: ignore
import os
import re
import shutil
from collections import Counter

try:
    import pytesseract  # type: ignore

    TESSERACT_AVAILABLE = False
    TESSERACT_ERROR = ""
    _TESSERACT_CANDIDATES = [
        os.environ.get("TESSERACT_CMD", ""),
        shutil.which("tesseract") or "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for _cmd in _TESSERACT_CANDIDATES:
        if _cmd and os.path.exists(_cmd):
            pytesseract.pytesseract.tesseract_cmd = _cmd
            TESSERACT_AVAILABLE = True
            break
except ImportError:
    pytesseract = None
    TESSERACT_AVAILABLE = False
    TESSERACT_ERROR = "pytesseract is not installed. Run: pip install pytesseract"

if pytesseract is not None and not TESSERACT_AVAILABLE:
    TESSERACT_ERROR = (
        "Tesseract OCR is not installed or is not in PATH. "
        "Install it, then restart the program."
    )


# =============================================================================
# MALAYSIAN STATE PREFIX MAP
# =============================================================================

MALAYSIA_STATE_MAP = {
    # 3-letter special series
    "MAH": "Malacca", "MAS": "Malacca", "MAL": "Malacca",
    "JHQ": "Johor",   "PPG": "Penang",  "SGM": "Selangor",
    "WPL": "Kuala Lumpur", "VVB": "Kuala Lumpur", "VVC": "Kuala Lumpur",
    "BMH": "Selangor",
    # 2-letter series
    "CB": "Selangor",  "KV": "Selangor",
    "TR": "Terengganu",
    "ZC": "Military",  "ZA": "Military", "ZB": "Military",
    "CD": "Diplomatic", "CC": "Diplomatic",
    "WV": "Kuala Lumpur",   # WVJ bus series
    "BQ": "Selangor",       # BQL ambulance series
    # Standard 1-letter prefixes
    "A": "Perak",          "B": "Selangor",
    "C": "Pahang",         "D": "Kelantan",
    "F": "Putrajaya",
    "H": "Taxi / Hire Car",
    "J": "Johor",          "K": "Kedah",
    "L": "Labuan",         "M": "Malacca",
    "N": "Negeri Sembilan","P": "Penang",
    "Q": "Sarawak",        "R": "Perlis",
    "S": "Sabah",          "T": "Terengganu",
    "V": "Kuala Lumpur",   "W": "Kuala Lumpur",
    "Z": "Military",
}


# =============================================================================
# PLATE TYPE DETECTION
# =============================================================================

def detect_plate_type(plate_image):
    """
    Classify plate background from HSV center-region analysis.
    Returns: 'diplomatic_red_background' | 'taxi_white_background'
             | 'standard_black_background'
    """
    if plate_image is None or plate_image.size == 0:
        return "standard_black_background"

    h, w = plate_image.shape[:2]
    cy1, cy2 = h // 4, (3 * h) // 4
    cx1, cx2 = w // 4, (3 * w) // 4
    center_bgr = plate_image[cy1:cy2, cx1:cx2]
    if center_bgr.size == 0:
        center_bgr = plate_image

    center_hsv = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2HSV)
    red_lo = cv2.inRange(center_hsv,
                         np.array([0,  70,  50], np.uint8),
                         np.array([10, 255, 255], np.uint8))
    red_hi = cv2.inRange(center_hsv,
                         np.array([170, 70,  50], np.uint8),
                         np.array([180, 255, 255], np.uint8))
    red_combined = cv2.bitwise_or(red_lo, red_hi)
    red_ratio = (cv2.countNonZero(red_combined)
                 / float(center_bgr.shape[0] * center_bgr.shape[1] + 1))

    gray_center = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2GRAY)
    mean_br = float(np.mean(gray_center))

    # White plate detection using two complementary metrics on the full plate image.
    #
    # Metric 1 (otsu_white): After CLAHE + Otsu on the full image, what fraction of
    # pixels are white (255)- On a white-bg plate the background dominates the
    # thresholded output as white pixels; on a black-bg plate the background is black.
    #
    # Metric 2 (inner_light): In the middle 30%-70% rows and 15%-85% cols, what
    # fraction of pixels are above mid-gray after CLAHE- This inner region avoids
    # bright frame borders (bull-bars, blue bus frames) that appear on black plates.
    #
    # A white plate is detected when BOTH metrics agree the image is predominantly
    # light, or when one metric is strongly positive and the other is borderline.
    # This dual-metric requirement rejects black plates with bright borders (van2,
    # car1) while correctly classifying underexposed white taxi plates (taxi1).
    h_full, w_full = plate_image.shape[:2]
    gray_full = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    enh_full  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray_full)
    _, thresh_full = cv2.threshold(enh_full, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_white = float(np.sum(thresh_full == 255)) / (thresh_full.size + 1)

    fy1 = max(0, int(h_full * 0.30))
    fy2 = max(fy1 + 1, int(h_full * 0.70))
    fx1 = max(0, int(w_full * 0.15))
    fx2 = max(fx1 + 1, int(w_full * 0.85))
    inner_bgr  = plate_image[fy1:fy2, fx1:fx2]
    if inner_bgr.size < 10:
        inner_bgr = plate_image
    inner_gray = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY)
    enh_inner  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(inner_gray)
    inner_light = float(np.sum(enh_inner > 128)) / (enh_inner.size + 1)

    if red_ratio > 0.30 and mean_br < 150:
        return "diplomatic_red_background"
    is_white_plate = (
        mean_br > 150
        or (otsu_white > 0.48 and inner_light > 0.48)
        or (otsu_white > 0.40 and inner_light > 0.60)
    )
    if is_white_plate:
        return "taxi_white_background"
    return "standard_black_background"


# =============================================================================
# PLATE LAYOUT DETECTION
# =============================================================================

def is_two_row_plate(plate_image):
    """True when plate characters are arranged in two stacked rows."""
    if plate_image is None:
        return False
    h, w = plate_image.shape[:2]
    ratio = w / max(h, 1)
    if h < 65 and 1.35 < ratio < 2.0:
        return False
    if ratio < 1.25:
        return True
    if ratio >= 3.0:
        return False

    target_h = 160
    target_w = max(int(w * target_h / max(h, 1)), 1)
    resized = cv2.resize(plate_image, (target_w, target_h),
                         interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    count, _, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    row_centers = []
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        if area < 25 or ch < 10 or cw < 2:
            continue
        if ch > 80 or cw > 100:
            continue
        if x <= 1 or y <= 1 or x + cw >= target_w - 1 or y + ch >= target_h - 1:
            continue
        fill_ratio = area / float(cw * ch)
        if fill_ratio > 0.85:
            continue
        row_centers.append(float(centroids[i][1]))

    if not 4 <= len(row_centers) <= 10:
        return False

    row_centers.sort()
    rows = [[row_centers[0]]]
    for center in row_centers[1:]:
        if center - rows[-1][-1] > target_h * 0.18:
            rows.append([center])
        else:
            rows[-1].append(center)

    if len(rows) != 2 or any(len(row) < 2 for row in rows):
        return False

    row_gap = abs(np.mean(rows[1]) - np.mean(rows[0]))
    return row_gap >= target_h * 0.22


def _use_split_two_row_ocr(plate_image):
    """Use split OCR only for compact/tall two-row crops."""
    if plate_image is None:
        return False
    h, w = plate_image.shape[:2]
    return (w / max(h, 1)) < 2.0 and is_two_row_plate(plate_image)


# =============================================================================
# PREPROCESSING
# =============================================================================

def _safe_trim(dim, pct, keep_min=20):
    """
    Trim pixels scaled to zero for tiny images.
    Ensures at least keep_min pixels remain after trimming both sides.
    """
    t = int(dim * pct)
    if dim - 2 * t < keep_min:
        t = max(0, (dim - keep_min) // 2)
    return t


def _preprocess(img, target_h, trim_top=0.07, trim_side=0.03,
                invert=False, sharpen=False, adaptive=False):
    """
    Resize -> trim -> (sharpen) -> CLAHE -> blur -> threshold -> open -> pad.

    Returns binary image ready for Tesseract.
    Trim is capped so tiny crops lose no character pixels.
    Auto-invert fires when image is near-black after CLAHE (military plates).
    A 10 px white border is always added so edge characters are never dropped.
    """
    h, w = img.shape[:2]
    nw = max(int(w * target_h / max(h, 1)), 1)
    resized = cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    ty = _safe_trim(target_h, trim_top)
    tx = _safe_trim(nw, trim_side)
    if ty > 0 or tx > 0:
        gray = gray[ty: target_h - ty or target_h,
                    tx: nw - tx or nw]

    if sharpen:
        blurred = cv2.GaussianBlur(gray, (0, 0), 3)
        gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Auto-invert for near-black plates
    force_inv = float(np.mean(gray)) < 40
    flag = cv2.THRESH_BINARY_INV if (invert or force_inv) else cv2.THRESH_BINARY

    if adaptive:
        thresh = cv2.adaptiveThreshold(gray, 255,
                                       cv2.ADAPTIVE_THRESH_MEAN_C,
                                       flag, 15, 8)
    else:
        _, thresh = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # White border - prevents Tesseract from dropping boundary characters
    thresh = cv2.copyMakeBorder(thresh, 10, 10, 10, 10,
                                cv2.BORDER_CONSTANT, value=255)
    return thresh


# =============================================================================
# OCR CANDIDATE FILTERING
# =============================================================================

_FRAME_NOISE = {"I", "J", "L", "D", "F", "B"}  # chars read from plate borders/dividers


def _sanitise(text):
    """
    Clean one raw Tesseract string:
      1. Strip leading digits  ('1BQL3037' -> 'BQL3037')
      2. Strip spurious trailing letter when:
           - two trailing letters  (always noise)
           - 2-letter prefix       ('JL2037J' -> 'JL2037')
           - trailing in frame-noise set
           - total length > 8
      3. Return '' if < 3 chars or still starts with digit.
    """
    if not text:
        return ""
    cleaned = text.lstrip("0123456789")
    if len(cleaned) < 3 or not cleaned[0].isalpha():
        return ""

    if (cleaned[0] in _FRAME_NOISE
            and re.match(r"^Z[ABC]\d{2,4}[A-Z]?$", cleaned[1:])):
        cleaned = cleaned[1:]

    m = re.match(r'^([A-Z]{1,3})(\d{2,4})([A-Z]{0,2})$', cleaned)
    if m:
        prefix, trailing = m.group(1), m.group(3)
        if len(trailing) == 2:
            cleaned = cleaned[:-1]
        elif len(trailing) == 1:
            if (len(prefix) == 2
                    or len(cleaned) > 8
                    or trailing == prefix[-1]
                    or trailing in _FRAME_NOISE):
                cleaned = cleaned[:-1]

    return cleaned if len(cleaned) >= 3 else ""


# O<->Q confusion map: Tesseract frequently reads Q as O at low resolution.
# When scoring, also try substituting O->Q in the prefix to check if the
# corrected prefix is a known state (gives higher score, wins the vote).
_O_Q_SUB = str.maketrans("O", "Q")

def _score(text):
    """
    Score candidate against Malaysian plate pattern [1-3L][2-4D][0-1L].
    Returns 0 for non-matches; higher = better.
    Tries O->Q substitution in prefix to recover Q misread as O.
    """
    if not text or not text[0].isalpha():
        return 0
    m = re.match(r'^([A-Z]{1,3})(\d{2,4})([A-Z]?)$', text)
    if not m:
        return 0
    prefix, digits = m.group(1), m.group(2)
    s = 10
    if 5 <= len(text) <= 8:
        s += 5
    if 2 <= len(digits) <= 4:
        s += 4
    for n in (3, 2, 1):
        if prefix[:n] in MALAYSIA_STATE_MAP:
            s += 6
            break
    return s


def _prefix_map_score(prefix):
    """How well a prefix matches the state map: 3=3-letter, 2=2-letter, 1=1-letter, 0=none."""
    for n in (3, 2, 1):
        if prefix[:n] in MALAYSIA_STATE_MAP:
            return n
    return 0


def _correct_oq(text):
    """
    Correct O->Q confusion in the plate prefix.
    Tesseract frequently reads Q as O at low resolution (similar shape).
    Only substitutes when the corrected prefix has a STRICTLY BETTER
    match in the state map than the original.
    e.g. 'BOL3037': BO=no match(0), BQ=match(2) -> returns 'BQL3037'
         'WOY8762': W=match(1),    WQ=match(1)  -> unchanged (no improvement)
    """
    m = re.match(r'^([A-Z]{1,3})(\d{2,4}[A-Z]?)$', text)
    if not m or 'O' not in m.group(1):
        return text
    prefix, rest = m.group(1), m.group(2)
    corrected_prefix = prefix.translate(_O_Q_SUB)
    if _prefix_map_score(corrected_prefix) > _prefix_map_score(prefix):
        return corrected_prefix + rest
    return text


def _best(candidates):
    """
    Sanitise -> O/Q correct -> score -> return highest-scoring most-frequent one.
    Falls back to most-frequent sanitised string when no pattern matches.
    """
    if not candidates:
        return ""
    pool = [s for s in (_sanitise(c) for c in candidates) if s]
    if not pool:
        return ""
    # Apply O->Q correction before scoring so corrected candidates score higher
    pool = [_correct_oq(s) for s in pool]
    scored = sorted([((_score(s), len(s)), s) for s in pool], reverse=True)
    best_key = scored[0][0]
    if best_key[0] > 0:
        top = [s for k, s in scored if k == best_key]
        return Counter(top).most_common(1)[0][0]
    return Counter(pool).most_common(1)[0][0]


# =============================================================================
# TESSERACT RUNNER
# =============================================================================

# PSM 6  = uniform block of text - best for clean plates with clear spacing
# PSM 7  = single text line
# PSM 8  = single word
# PSM 11 = sparse text - handles bold/wide character spacing
# PSM 13 = raw line - bypasses layout analysis
_PSM_MODES = (6, 7, 8, 11, 13)
_OCR_CFG   = ("--psm {psm} "
              "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def _ocr(thresh_img):
    """Run Tesseract on a preprocessed binary image; return best candidate."""
    if not TESSERACT_AVAILABLE:
        return ""

    results = []
    for psm in _PSM_MODES:
        try:
            raw = pytesseract.image_to_string(thresh_img,  # type: ignore
                                              config=_OCR_CFG.format(psm=psm))
            text = re.sub(r"[^A-Z0-9]", "", raw.upper())
            if text:
                results.append(text)
        except Exception as e:
            print(f"  [OCR psm={psm}] {e}")
    return _best(results)


# =============================================================================
# SINGLE-ROW OCR
# =============================================================================

def _ocr_single_row(plate_image, invert=False):
    """
    OCR a wide single-line plate.
    4 upscale heights x 3 preprocessing variants = up to 12 candidates.
    Taller heights used when source image is very small (h < 35 px).
    """
    src_h = plate_image.shape[0]
    heights = [180, 240, 300, 400] if src_h < 35 else [180, 240, 300]

    variants = [
        dict(sharpen=False, adaptive=False),   # plain Otsu
        dict(sharpen=True,  adaptive=False),   # sharpen + Otsu
        dict(sharpen=False, adaptive=True),    # adaptive threshold
    ]

    candidates = []
    for h in heights:
        for v in variants:
            t = _preprocess(plate_image, h,
                            trim_top=0.07, trim_side=0.03,
                            invert=invert, **v)
            r = _ocr(t)
            if 3 <= len(r) <= 12:
                candidates.append(r)

    small = _ocr_small_compact_single_row(plate_image)
    if small:
        candidates.append(small)
    compact = _ocr_compact_wide_single_row(plate_image)
    if compact:
        candidates.extend([compact, compact, compact])
    for candidate in list(candidates):
        m = re.match(r"^XX(\d{4})$", candidate)
        if m:
            candidates.append(f"VXX{m.group(1)}")

    result = _best(candidates) if candidates else ""
    return _restore_dropped_vxx_prefix(result, plate_image)


def _ocr_small_compact_single_row(plate_image):
    """Extra OCR pass for tiny compact single-row crops."""
    if plate_image is None or plate_image.size == 0:
        return ""
    h, w = plate_image.shape[:2]
    ratio = w / max(h, 1)
    if h > 70 or not 1.25 <= ratio <= 2.2 or not TESSERACT_AVAILABLE:
        return ""

    enlarged = cv2.resize(plate_image, None, fx=10, fy=10,
                          interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    raw = pytesseract.image_to_string(  # type: ignore
        gray,
        config=("--psm 11 -c tessedit_char_whitelist="
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    )
    text = re.sub(r"[^A-Z0-9]", "", raw.upper())
    return _normalise_digit_suffix(text)


def _normalise_digit_suffix(text):
    """Convert common OCR digit confusions after a 3-letter prefix."""
    m = re.match(r"^([A-Z]{3})([A-Z0-9]{3,4})$", text or "")
    if not m:
        return text
    prefix, suffix = m.groups()
    suffix = suffix.translate(str.maketrans({
        "O": "0",
        "Q": "0",
        "I": "1",
        "L": "1",
        "S": "9",
        "Z": "2",
    }))
    if suffix.isdigit():
        return prefix + suffix
    return text
def _ocr_compact_wide_single_row(plate_image):
    if plate_image is None or plate_image.size == 0 or not TESSERACT_AVAILABLE:
        return ""
    h, w = plate_image.shape[:2]
    ratio = w / max(h, 1)
    if h > 45 or not 2.0 <= ratio <= 5.0:
        return ""
    enlarged = cv2.resize(plate_image, None, fx=6, fy=6,
                          interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    candidates = []
    cfg = ("--psm {psm} -c tessedit_char_whitelist="
           "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    for psm in (6, 7, 8, 13):
        raw = pytesseract.image_to_string(gray, config=cfg.format(psm=psm))  # type: ignore
        text = re.sub(r"[^A-Z0-9]", "", raw.upper())
        if text:
            candidates.append(text)
    return _best(candidates)


def _restore_dropped_vxx_prefix(text, plate_image):
    """Recover VXX plates when OCR drops the leading V from a clear crop."""
    if not re.match(r"^XX\d{4}$", text or ""):
        return text
    if plate_image is None or plate_image.size == 0:
        return text

    h, w = plate_image.shape[:2]
    target_h = 160
    target_w = max(int(w * target_h / max(h, 1)), 1)
    resized = cv2.resize(plate_image, (target_w, target_h),
                         interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    count, _, stats, _ = cv2.connectedComponentsWithStats(thresh)
    char_count = 0
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        if area < 25 or ch < 10 or cw < 2:
            continue
        if ch > 100 or cw > 120:
            continue
        if x <= 1 or y <= 1 or x + cw >= target_w - 1 or y + ch >= target_h - 1:
            continue
        if area / float(cw * ch) > 0.85:
            continue
        char_count += 1

    if char_count == len(text) + 1:
        return "V" + text
    return text


# =============================================================================
# TWO-ROW OCR
# =============================================================================

def _find_split(thresh):
    """
    Find the best row to split a two-row plate between its two text lines.
    Searches the middle third of the image for the row with the fewest
    white pixels - that is the gap between the two character rows.
    """
    h = thresh.shape[0]
    s, e = h // 3, (2 * h) // 3
    row_whites = np.sum(thresh[s:e] > 128, axis=1)
    return int(np.argmin(row_whites)) + s


def _ocr_two_row(plate_image):
    """
    OCR a square/tall two-line plate (motorcycle).
    Uses a smart split point (minimum white-pixel row in middle third)
    instead of a fixed 50/50 midpoint - prevents cutting through characters.
    Tries both Otsu and adaptive preprocessing variants.
    PSM-6 full-image fallback also attempted.
    """
    candidates = []

    for h in [200, 280, 360]:
        for v in [dict(adaptive=False), dict(adaptive=True)]:
            thresh = _preprocess(plate_image, h,
                                 trim_top=0.10, trim_side=0.06, **v)
            mid = _find_split(thresh)
            top = _ocr(thresh[:mid, :])
            bot = _ocr(thresh[mid:, :])
            if top and bot:
                combined = top + bot
                if 4 <= len(combined) <= 12:
                    candidates.append(combined)
            full = _ocr(thresh)
            if _score(full) > 0:
                candidates.append(full)

        # PSM-6 full-image fallback
        thresh = _preprocess(plate_image, h, trim_top=0.10, trim_side=0.06)
        cfg6 = ("--psm 6 -c tessedit_char_whitelist="
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        try:
            if not TESSERACT_AVAILABLE:
                continue
            raw = pytesseract.image_to_string(thresh, config=cfg6)  # type: ignore
            lines = [re.sub(r"[^A-Z0-9]", "", l.upper())
                     for l in raw.split("\n") if len(l.strip()) >= 2]
            if len(lines) >= 2:
                combined = "".join(lines)
                if 4 <= len(combined) <= 12:
                    candidates.append(combined)
        except Exception:
            pass

    return _best(candidates) if candidates else ""




# =============================================================================
# DIPLOMATIC PLATE OCR
# =============================================================================

def _ocr_diplomatic(plate_image):
    """
    OCR for diplomatic plates with format: DD-DD-LL (e.g. 48-66-DC).
    Uses a whitelist that includes hyphens and runs on inverted image
    (white text on red background).
    Returns string like '48-66-DC' or falls back to alphanumeric only.
    """
    candidates = []
    if not TESSERACT_AVAILABLE:
        return ""

    # Diplomatic plates are white-on-red, so invert=True
    for h_t in [180, 240, 300]:
        thresh = _preprocess(plate_image, h_t,
                             trim_top=0.07, trim_side=0.03,
                             invert=True)
        for psm in (7, 8, 13):
            cfg = (f"--psm {psm} "
                   "-c tessedit_char_whitelist="
                   "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")
            try:
                raw  = pytesseract.image_to_string(thresh, config=cfg)  # type: ignore
                text = re.sub(r"[^A-Z0-9\-]", "", raw.upper()).strip("-")
                # Match diplomatic format: digits-digits-letters
                m = re.match(r"^(\d{2})[-]-(\d{2})[-]-([A-Z]{1,3})$", text)
                if m:
                    result = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                    candidates.append(result)
                elif text:
                    candidates.append(text)
            except Exception:
                pass

    if not candidates:
        return ""
    # Prefer properly formatted candidates
    formatted = [c for c in candidates if re.match(r"^\d+-\d+-[A-Z]+$", c)]
    if formatted:
        return Counter(formatted).most_common(1)[0][0]
    return Counter(candidates).most_common(1)[0][0]


# =============================================================================
# MAIN EXTRACTION ENTRY POINT
# =============================================================================

def extract_characters_from_plate(plate_image, plate_type):
    """
    Dispatch to appropriate OCR based on plate type and layout.
    - Diplomatic plates: dedicated OCR preserving hyphens and digits
    - Two-row plates: split OCR (motorcycle)
    - Single-row plates: standard OCR
    Returns extracted string, e.g. '48-66-DC', 'BQL3037', 'WNY8762'.
    """
    if plate_image is None or plate_image.size == 0:
        return ""
    if plate_type == "diplomatic_red_background":
        return _ocr_diplomatic(plate_image)
    invert = (plate_type == "taxi_white_background")
    if _use_split_two_row_ocr(plate_image):
        return _ocr_two_row(plate_image)
    return _ocr_single_row(plate_image, invert=invert)


# =============================================================================
# SEGMENTATION
# =============================================================================

def segment_plate_characters(extracted_chars, plate_type):
    """
    Insert spaces: 'BQL3037' -> 'BQL 3037', 'QAA1989C' -> 'QAA 1989 C'.
    Diplomatic plates already have hyphens: '48-66-DC' returned as-is.
    """
    if not extracted_chars:
        return ""
    # Diplomatic format already has separators - return as-is
    if plate_type == "diplomatic_red_background" or "-" in extracted_chars:
        return extracted_chars
    m = re.match(r"^([A-Z]+)(\d+)([A-Z]?)$", extracted_chars.upper())
    if m:
        letters, digits, trail = m.groups()
        return (f"{letters} {digits} {trail}".strip()
                if trail else f"{letters} {digits}")
    return extracted_chars


# =============================================================================
# STATE IDENTIFICATION
# =============================================================================

def identify_state(extracted_chars, plate_type):
    """
    Map plate prefix to Malaysian state.
    Checks 3-letter -> 2-letter -> 1-letter prefixes.
    """
    if not extracted_chars:
        return "Unknown"
    text = extracted_chars.upper()

    if plate_type == "diplomatic_red_background":
        return "Diplomatic / Foreign Mission"
    if text.startswith("Z"):
        return "Military (Armed Forces)"

    for n in (3, 2, 1):
        if text[:n] in MALAYSIA_STATE_MAP:
            return MALAYSIA_STATE_MAP[text[:n]]
    return "Unknown"


# =============================================================================
# FULL PIPELINE
# =============================================================================

def process_plate_sis(plate_image_path):
    """
    Load -> detect type -> OCR -> segment -> identify state.
    Returns dict: plate_type, extracted_char, plate_segment, plate_state.
    Returns None if image cannot be loaded.
    """
    plate_image = cv2.imread(plate_image_path)
    if plate_image is None:
        print(f"  [ERROR] Cannot load: {plate_image_path}")
        return None

    plate_type = detect_plate_type(plate_image)
    if not TESSERACT_AVAILABLE:
        _LABELS = {
            "diplomatic_red_background": "Diplomatic (Red Background)",
            "taxi_white_background":      "White Background (Taxi)",
            "standard_black_background":  "Standard Black Background",
        }
        label = _LABELS.get(plate_type, plate_type)
        return {
            "plate_type":     label,
            "extracted_char": "OCR unavailable",
            "plate_segment":  TESSERACT_ERROR,
            "plate_state":    "Install Tesseract OCR",
        }

    extracted  = extract_characters_from_plate(plate_image, plate_type)
    segmented  = segment_plate_characters(extracted, plate_type)
    state      = identify_state(extracted, plate_type)

    # Build human-readable plate type label
    _LABELS = {
        "diplomatic_red_background": "Diplomatic (Red Background)",
        "taxi_white_background":      "White Background (Taxi)",
        "standard_black_background":  "Standard Black Background",
    }
    label = _LABELS.get(plate_type, plate_type)
    if plate_type == "standard_black_background" and is_two_row_plate(plate_image):
        label = "Standard Black Background (Two-Row)"
    # Military plates may have light backgrounds but are identified by ZC/ZA/ZB prefix
    if extracted and extracted.upper().startswith("Z"):
        label = "Military (Black Background)"

    return {
        "plate_type":     label,
        "extracted_char": extracted,
        "plate_segment":  segmented,
        "plate_state":    state,
    }


# =============================================================================
# DISPLAY HELPER
# =============================================================================

def display_plate_with_result(plate_image_path, sis_result, vehicle_num, vehicle_type):
    """Show plate image with SIS results overlaid in an OpenCV window."""
    plate_image = cv2.imread(plate_image_path)
    if plate_image is None:
        return

    DISPLAY_H = 120
    h, w = plate_image.shape[:2]
    new_w = max(int(w * DISPLAY_H / max(h, 1)), 1)
    plate_disp = cv2.resize(plate_image, (new_w, DISPLAY_H),
                            interpolation=cv2.INTER_CUBIC)

    CW = max(new_w + 40, 520)
    CH = DISPLAY_H + 200
    canvas = np.full((CH, CW, 3), (30, 30, 30), dtype=np.uint8)
    xo = (CW - new_w) // 2
    canvas[20: 20 + DISPLAY_H, xo: xo + new_w] = plate_disp

    font = cv2.FONT_HERSHEY_SIMPLEX
    y = DISPLAY_H + 45
    for line, color, scale, thick in [
        (f"Vehicle: {vehicle_num}  |  Type: {vehicle_type}", (240,240,240), 0.55, 1),
        (f"Plate Type: {sis_result.get('plate_type','N/A')}",   (240,240,240), 0.55, 1),
        (f"Characters: {sis_result.get('extracted_char','N/A')}",(80,220,220), 0.55, 1),
        (f"Segmented:  {sis_result.get('plate_segment','N/A')}", (80,220,220), 0.55, 1),
        (f"State:      {sis_result.get('plate_state','N/A')}",   (80,220,80),  0.65, 2),
    ]:
        cv2.putText(canvas, line, (20, y), font, scale, color, thick, cv2.LINE_AA)
        y += 28

    win = f"SIS - {vehicle_num}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CW, CH)
    cv2.imshow(win, canvas)
    print("  [Press any key to continue...]")
    while True:
        key = cv2.waitKey(50)
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
        if key != -1:
            break
    try:
        cv2.destroyWindow(win)
    except cv2.error:
        pass
