import cv2  # type: ignore
import numpy as np  # type: ignore


# =============================================================================
# LPR CORE
# =============================================================================
# Organized into: main pipeline, plate extraction/refinement, vehicle-specific
# plate detectors, and final vehicle classification. Detection logic is unchanged.
# =============================================================================
# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
ALLOWED_TYPES = [
    "car",
    "taxi",
    "police",
    "bus",
    "truck",
    "van",
    "ambulance",
    "motorcycle",
    "ladder truck fire fighter",
    "military vehicle"
]


# -----------------------------------------------------------------------------
# Shared Image Utilities
# -----------------------------------------------------------------------------


def resize_keep_ratio(image, max_width=900):
    h, w = image.shape[:2]
    if w <= max_width:
        return image, 1.0
    scale = max_width / w
    resized = cv2.resize(image, (max_width, int(h * scale)))
    return resized, scale


def color_ratio(roi_hsv, lower, upper):
    mask = cv2.inRange(roi_hsv, np.array(lower, dtype=np.uint8),
                       np.array(upper, dtype=np.uint8))
    total = roi_hsv.shape[0] * roi_hsv.shape[1]
    return cv2.countNonZero(mask) / (total + 1e-6)


def color_ratio_bgr(roi_bgr, lower, upper):
    mask = cv2.inRange(roi_bgr,
                       np.array(lower, dtype=np.uint8),
                       np.array(upper, dtype=np.uint8))
    total = roi_bgr.shape[0] * roi_bgr.shape[1]
    return cv2.countNonZero(mask) / (total + 1e-6)


def safe_crop(image, y1_frac, y2_frac, x1_frac, x2_frac):
    h, w = image.shape[:2]
    y1 = int(h * y1_frac)
    y2 = int(h * y2_frac)
    x1 = int(w * x1_frac)
    x2 = int(w * x2_frac)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


# =============================================================================
# Main LPR Pipeline
# =============================================================================


def detect_plate(image_path):
    original = cv2.imread(image_path)
    if original is None:
        raise ValueError(f"Could not read image: {image_path}")
    image, scale = resize_keep_ratio(original)
    debug_image = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    candidates = []
    tank_context = looks_like_tank_context(image)
    if tank_context:
        candidates += find_tank_plate_candidates(image)
    ambulance_context = looks_like_ambulance_context(image)
    if ambulance_context:
        candidates += find_ambulance_plate_candidates(image)
    taxi_context = looks_like_taxi_context(image)
    police_context = looks_like_police_context(image)
    if police_context:
        candidates += find_police_plate_candidates(image)
    bus_context = looks_like_bus_context(image)
    if bus_context:
        candidates += find_bus_plate_candidates(image)
    truck_context = looks_like_truck_context(image)
    if truck_context:
        candidates += find_truck_plate_candidates(image)
    if looks_like_red_plate_car_context(image):
        candidates += find_car_red_plate_candidates(image)
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    blackhat = cv2.morphologyEx(filtered, cv2.MORPH_BLACKHAT, rect_kernel)
    grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=-1)
    grad_x = np.absolute(grad_x)
    grad_x = 255 * ((grad_x - grad_x.min()) / (grad_x.max() - grad_x.min() + 1e-5))
    grad_x = grad_x.astype("uint8")
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.erode(thresh, morph_kernel, iterations=2)
    thresh = cv2.dilate(thresh, morph_kernel, iterations=2)
    candidates += find_plate_candidates(thresh, image, plate_type="standard")
    edges = cv2.Canny(filtered, 80, 200)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, edge_kernel, iterations=1)
    candidates += find_plate_candidates(edges, image, plate_type="standard")
    inv_gray = 255 - gray
    inv_blackhat = cv2.morphologyEx(inv_gray, cv2.MORPH_BLACKHAT, rect_kernel)
    inv_grad_x = cv2.Sobel(inv_blackhat, cv2.CV_32F, 1, 0, ksize=-1)
    inv_grad_x = np.absolute(inv_grad_x)
    inv_grad_x = 255 * ((inv_grad_x - inv_grad_x.min()) / (inv_grad_x.max() - inv_grad_x.min() + 1e-5))
    inv_grad_x = inv_grad_x.astype("uint8")
    inv_grad_x = cv2.GaussianBlur(inv_grad_x, (5, 5), 0)
    _, inv_thresh = cv2.threshold(inv_grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    inv_thresh = cv2.morphologyEx(inv_thresh, cv2.MORPH_CLOSE, inv_close)
    inv_morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    inv_thresh = cv2.erode(inv_thresh, inv_morph_kernel, iterations=2)
    inv_thresh = cv2.dilate(inv_thresh, inv_morph_kernel, iterations=2)
    candidates += find_plate_candidates(inv_thresh, image, plate_type="motorcycle_standard")
    _, white_bright = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    white_bright = cv2.morphologyEx(white_bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    wb_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    white_bright = cv2.dilate(white_bright, wb_kernel, iterations=2)
    candidates += find_plate_candidates(white_bright, image, plate_type="motorcycle_white_text")
    _, dark_on_light = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    dol_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dark_on_light = cv2.dilate(dark_on_light, dol_kernel, iterations=2)
    dark_on_light = cv2.erode(dark_on_light, dol_kernel, iterations=1)
    candidates += find_plate_candidates(dark_on_light, image, plate_type="motorcycle_light_bg")
    bottom_edges = cv2.Canny(filtered, 50, 150)  # Lower threshold for motorcycle plates
    be_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bottom_edges = cv2.dilate(bottom_edges, be_kernel, iterations=2)
    candidates += find_plate_candidates(bottom_edges, image, plate_type="motorcycle_bottom")
    tiny_edges = cv2.Canny(filtered, 30, 100)  # Very aggressive
    te_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    tiny_edges = cv2.dilate(tiny_edges, te_kernel, iterations=3)
    tiny_edges = cv2.erode(tiny_edges, te_kernel, iterations=1)
    candidates += find_plate_candidates(tiny_edges, image, plate_type="motorcycle_tiny")
    emergency_vehicle = looks_like_emergency_vehicle(image)
    if emergency_vehicle:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        dark_mask = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                                np.array([180, 90, 95], dtype=np.uint8))
        dark_mask[:int(image.shape[0] * 0.35), :] = 0
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN,
                                     cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE,
                                     cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7)))
        candidates += find_plate_candidates(dark_mask, image, plate_type="dark_panel")
        candidates += find_emergency_text_plate_candidates(image)
    motorcycle_image_aspect = image.shape[1] / max(image.shape[0], 1)
    if not emergency_vehicle:
        candidates += find_motorcycle_two_line_plate_candidates(image)
        if motorcycle_image_aspect < 0.85:
            candidates += find_front_motorcycle_plate_candidates(image)
    elif motorcycle_image_aspect < 0.85:
        candidates += find_front_motorcycle_plate_candidates(image)
    if not candidates:
        vehicle_type, scores = classify_vehicle(image, None, None)
        return {
            "success": False,
            "message": "No plate-like rectangular region was detected.",
            "original": original,
            "debug": debug_image,
            "plate": None,
            "vehicle_type_guess": vehicle_type,
            "plate_type_guess": "unknown"
        }
    candidates = sorted(
        candidates,
        key=lambda x: candidate_context_score(x, image, emergency_vehicle),
        reverse=True
    )
    police_candidates = [candidate for candidate in candidates if candidate.get("source") == "police_plate"]
    best = max(police_candidates, key=lambda x: x["score"]) if police_context and police_candidates else None
    bus_candidates = [candidate for candidate in candidates if candidate.get("source") == "bus_plate"]
    if best is None and bus_context and bus_candidates:
        best = max(bus_candidates, key=lambda x: x["score"])
    truck_candidates = [candidate for candidate in candidates if candidate.get("source") == "truck_plate"]
    if best is None and truck_context and truck_candidates:
        best = max(truck_candidates, key=lambda x: x["score"])
    best_visual_score = -1
    if best is None:
        for candidate in candidates[:10]:  # Check top 10 candidates
            x, y, w, h = candidate["box"]
            roi = image[y:y+h, x:x+w]
            if roi.size == 0:
                continue
            visual_score = plate_visual_score(roi, candidate.get("source", "standard"))
            if visual_score > 0.8:
                best = candidate
                best_visual_score = visual_score
                break
            if visual_score > 0 and best is None:
                best = candidate
                best_visual_score = visual_score
    if best is None:
        best = candidates[0]
    x, y, w, h = best["box"]
    display_box = (x, y, w, h)
    inv = 1 / scale
    ox = int(x * inv)
    oy = int(y * inv)
    ow = int(w * inv)
    oh = int(h * inv)
    margin_x = int(ow * 0.05)  # Reduced from 0.08
    margin_y = int(oh * 0.10)  # Reduced from 0.20
    ox1 = max(0, ox - margin_x)
    oy1 = max(0, oy - margin_y)
    ox2 = min(original.shape[1], ox + ow + margin_x)
    oy2 = min(original.shape[0], oy + oh + margin_y)
    front_motorcycle_expanded = False
    if best.get("source") == "motorcycle_front" and oh > ow * 0.95:
        extra_left = int(ow * 0.45)
        extra_right = int(ow * 0.10)
        ox1 = max(0, ox1 - extra_left)
        ox2 = min(original.shape[1], ox2 + extra_right)
        front_motorcycle_expanded = True
    if best.get("source") == "motorcycle_two_line":
        extra_right = int(ow * 0.45)
        ox2 = min(original.shape[1], ox2 + extra_right)
    else:
        extra_right = 0
    raw_plate_crop = original[oy1:oy2, ox1:ox2]
    front_motorcycle_bounds = None
    if best.get("source") in ("tank_plate", "ambulance_plate", "motorcycle_front_text"):
        plate_crop = raw_plate_crop
    elif taxi_context and best.get("source") not in ("motorcycle_front", "motorcycle_two_line"):
        plate_crop = raw_plate_crop
    elif best.get("source") == "bus_plate":
        plate_crop = refine_bus_plate_crop(raw_plate_crop)
    elif best.get("source") == "truck_plate":
        plate_crop = refine_truck_plate_crop(raw_plate_crop)
    elif best.get("source") == "police_plate":
        plate_crop = refine_police_plate_crop(raw_plate_crop)
    else:
        plate_crop = refine_plate_crop(raw_plate_crop)
    if best.get("source") == "car_red_plate" or (
        looks_like_red_passenger_car(image) and not taxi_context
    ):
        plate_crop = refine_red_plate_panel(plate_crop)
    if best.get("source") == "motorcycle_front":
        if front_motorcycle_expanded:
            rear_crop, rear_bounds = refine_rear_motorcycle_plate(raw_plate_crop, return_bounds=True)
            if rear_bounds is not None:
                tight_crop, tight_bounds = tighten_rear_motorcycle_text_crop(rear_crop, return_bounds=True)
                plate_crop = tight_crop
                if tight_bounds is not None:
                    rx1, ry1, _, _ = rear_bounds
                    tx1, ty1, tx2, ty2 = tight_bounds
                    front_motorcycle_bounds = (rx1 + tx1, ry1 + ty1, rx1 + tx2, ry1 + ty2)
                else:
                    front_motorcycle_bounds = rear_bounds
            else:
                plate_crop = refine_front_motorcycle_crop(plate_crop)
        else:
            plate_crop = refine_front_motorcycle_crop(plate_crop)
    elif best.get("source") == "motorcycle_two_line":
        side_crop, side_bounds = refine_side_motorcycle_plate(raw_plate_crop, return_bounds=True)
        if side_crop.shape[:2] != raw_plate_crop.shape[:2]:
            plate_crop = side_crop
            display_box = crop_bounds_to_display_box(
                side_bounds, ox1, oy1, scale, original.shape, image.shape
            )
        else:
            plate_crop = refine_motorcycle_two_line_crop(raw_plate_crop)
            display_box = refined_motorcycle_display_box(best["box"], image, mode="side")
    plate_type = classify_plate_type(plate_crop)
    if best.get("source") == "motorcycle_front":
        if plate_type == "taxi_white_background":
            display_box = refined_motorcycle_display_box(best["box"], image, mode="front")
            dx, dy, dw, dh = display_box
            inv = 1 / scale
            rx1 = max(0, int((dx - max(2, dw * 0.02)) * inv))
            ry1 = max(0, int((dy - max(2, dh * 0.02)) * inv))
            rx2 = min(original.shape[1], int((dx + dw + max(2, dw * 0.02)) * inv))
            ry2 = min(original.shape[0], int((dy + dh + max(2, dh * 0.04)) * inv))
            recrop = original[ry1:ry2, rx1:rx2]
            if recrop.size != 0:
                plate_crop = recrop
        else:
            if front_motorcycle_bounds is not None:
                display_box = crop_bounds_to_display_box(
                    front_motorcycle_bounds, ox1, oy1, scale, original.shape, image.shape
                )
            elif front_motorcycle_expanded:
                display_box = crop_bounds_to_display_box(
                    (0, 0, ox2 - ox1, oy2 - oy1),
                    ox1, oy1, scale, original.shape, image.shape
                )
            else:
                display_box = refined_motorcycle_display_box(best["box"], image, mode="rear_center")
    matched_display_box = matched_crop_to_display_box(
        raw_plate_crop, plate_crop, ox1, oy1, scale, image.shape
    )
    if matched_display_box is not None:
        display_box = matched_display_box
    vehicle_type, scores = classify_vehicle(image, plate_type, best["box"])
    if best.get("source") == "car_red_plate":
        vehicle_type = "car"
        scores["car"] = max(scores["car"], max(scores.values()) + 1.0)
    if best.get("source") == "ambulance_plate" or ambulance_context:
        vehicle_type = "ambulance"
        scores["ambulance"] = max(scores["ambulance"], max(scores.values()) + 1.0)
    if best.get("source") == "police_plate" or police_context:
        vehicle_type = "police"
        scores["police"] = max(scores["police"], max(scores.values()) + 1.0)
    if best.get("source") == "tank_plate" or tank_context:
        vehicle_type = "military vehicle"
        scores["military vehicle"] = max(scores["military vehicle"], max(scores.values()) + 1.0)
    if best.get("source") == "bus_plate" or bus_context:
        vehicle_type = "bus"
        scores["bus"] = max(scores["bus"], max(scores.values()) + 1.0)
    if (best.get("source") == "truck_plate" or truck_context) and not tank_context:
        vehicle_type = "truck"
        scores["truck"] = max(scores["truck"], max(scores.values()) + 1.0)
    if best.get("source") in ("motorcycle_two_line", "motorcycle_front", "motorcycle_front_text") and vehicle_type not in ("ambulance", "bus", "truck", "military vehicle"):
        vehicle_type = "motorcycle"
        scores["motorcycle"] = max(scores["motorcycle"], max(scores.values()) + 1.0)
    dx, dy, dw, dh = display_box
    cv2.rectangle(debug_image, (dx, dy), (dx + dw, dy + dh), (0, 0, 255), 3)
    return {
        "success": True,
        "message": "Plate candidate detected successfully.",
        "original": original,
        "debug": debug_image,
        "plate": plate_crop,
        "vehicle_type_guess": vehicle_type,
        "plate_type_guess": plate_type
    }


# =============================================================================
# Plate Candidate Extraction
# =============================================================================


def find_plate_candidates(binary_image, color_image, plate_type="standard"):
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        if plate_type == "motorcycle_tiny":
            min_area = img_area * 0.0002  # Very small
            max_area = img_area * 0.06
            min_aspect = 1.0  # Almost square allowed
            max_aspect = 9.0  # Very wide allowed
            min_h = 4  # Extremely small
            min_w = 15
            min_rectangularity = 0.08  # Extremely relaxed
            score_multiplier = 2.0  # Huge boost for finding tiny plates
            center_y = y + h / 2
            if center_y < img_h * 0.25:
                continue
        elif plate_type == "motorcycle_bottom":
            min_area = img_area * 0.0004
            max_area = img_area * 0.08
            min_aspect = 1.5  # More relaxed
            max_aspect = 8.0  # Allow very wide
            min_h = 6  # Very small allowed
            min_w = 25
            min_rectangularity = 0.10  # Very relaxed
            score_multiplier = 1.5  # Strong boost
            center_y = y + h / 2
            if center_y < img_h * 0.50:
                continue  # Skip if not in bottom half
        elif plate_type == "motorcycle_standard":
            min_area = img_area * 0.0006
            max_area = img_area * 0.10
            min_aspect = 2.0
            max_aspect = 7.0
            min_h = 10
            min_w = 40
            min_rectangularity = 0.20
            score_multiplier = 1.3  # Boost for motorcycle-specific detection
        elif plate_type == "motorcycle_white_text":
            min_area = img_area * 0.0005
            max_area = img_area * 0.09
            min_aspect = 1.8
            max_aspect = 7.0
            min_h = 8
            min_w = 35
            min_rectangularity = 0.15
            score_multiplier = 1.15
        elif plate_type == "motorcycle_light_bg":
            min_area = img_area * 0.0005
            max_area = img_area * 0.09
            min_aspect = 1.8
            max_aspect = 7.0
            min_h = 8
            min_w = 35
            min_rectangularity = 0.15
            score_multiplier = 1.1
            center_y = y + h / 2
            if center_y < img_h * 0.35:
                continue
        elif plate_type == "dark_panel":
            min_area = img_area * 0.00025
            max_area = img_area * 0.035
            min_aspect = 1.6
            max_aspect = 7.5
            min_h = 8
            min_w = 28
            min_rectangularity = 0.35
            score_multiplier = 2.6
            center_x = x + w / 2
            center_y = y + h / 2
            if center_y < img_h * 0.55:
                continue
            if center_x < img_w * 0.12 or center_x > img_w * 0.88:
                continue
        else:
            min_area = img_area * 0.0008
            max_area = img_area * 0.12
            min_aspect = 2.0
            max_aspect = 6.8
            min_h = 12
            min_w = 45
            min_rectangularity = 0.25
            score_multiplier = 1.0
        if area < min_area or area > max_area:
            continue
        if aspect_ratio < min_aspect or aspect_ratio > max_aspect:
            continue
        if h < min_h or w < min_w:
            continue
        contour_area = cv2.contourArea(contour)
        rectangularity = contour_area / float(area + 1)
        if rectangularity < min_rectangularity:
            continue
        roi = color_image[y:y + h, x:x + w]
        visual_score = plate_visual_score(roi, plate_type)
        if visual_score <= 0:
            continue
        center_bonus = 1.0
        center_x = x + w / 2
        if img_w * 0.15 < center_x < img_w * 0.85:
            center_bonus = 1.2
        plate_position_bonus = 1.0
        center_y = y + h / 2
        if plate_type == "motorcycle_bottom":
            if center_y > img_h * 0.60:
                plate_position_bonus = 1.3
            elif center_y > img_h * 0.50:
                plate_position_bonus = 1.1
        elif "motorcycle" in plate_type:
            if img_h * 0.20 < center_y < img_h * 0.95:
                plate_position_bonus = 1.15
        else:
            if img_h * 0.35 < center_y < img_h * 0.90:
                plate_position_bonus = 1.15
        if plate_type == "dark_panel":
            area_ratio = area / float(img_area + 1)
            ideal_area = 0.0045
            area_fit = max(0.25, 1.0 - min(abs(area_ratio - ideal_area) / ideal_area, 0.9))
            aspect_fit = max(0.35, 1.0 - min(abs(aspect_ratio - 4.2) / 4.2, 0.9))
            score = (
                area_fit * 1200 +
                rectangularity * 700 +
                aspect_fit * 500
            ) * center_bonus * plate_position_bonus * score_multiplier * visual_score
        else:
            score = (
                area * 0.35 +
                rectangularity * 1000 +
                aspect_ratio * 80
            ) * center_bonus * plate_position_bonus * score_multiplier
        if plate_type == "standard":
            roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            red_ratio = color_ratio(roi_hsv, [0, 70, 80], [12, 255, 255]) + \
                        color_ratio(roi_hsv, [168, 70, 80], [180, 255, 255])
            dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 120, 120])
            if red_ratio > 0.30 and dark_ratio < 0.25:
                continue
        candidates.append({"box": (x, y, w, h), "score": score, "source": plate_type})
    return candidates


# -----------------------------------------------------------------------------
# Candidate Scoring and Visual Plate Validation
# -----------------------------------------------------------------------------


def candidate_context_score(candidate, color_image, emergency_vehicle=False):
    x, y, w, h = candidate["box"]
    img_h, img_w = color_image.shape[:2]
    source = candidate.get("source", "standard")
    score = candidate["score"]
    center_y = (y + h / 2) / max(img_h, 1)
    if emergency_vehicle:
        if source in ("emergency_text", "dark_panel") and center_y > 0.65:
            score *= 3.0
        if source == "standard" and center_y < 0.35:
            score *= 0.18
    if source in ("police_plate", "bus_plate", "truck_plate"):
        score *= 4.0
    if source == "motorcycle_two_line" and center_y > 0.84:
        score *= 0.22
    if source == "motorcycle_front_text":
        score *= 4.5
    return score


def plate_visual_score(roi_bgr, plate_type):
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    dark = color_ratio(hsv, [0, 0, 0], [180, 100, 95])
    bright = color_ratio(hsv, [0, 0, 145], [180, 80, 255])
    yellow = color_ratio(hsv, [15, 70, 70], [38, 255, 255])
    red = color_ratio(hsv, [0, 60, 45], [12, 255, 255]) + \
          color_ratio(hsv, [168, 60, 45], [180, 255, 255])
    orange = color_ratio(hsv, [8, 90, 70], [22, 255, 255])
    edges = cv2.Canny(gray, 60, 180)
    edge_density = cv2.countNonZero(edges) / float(gray.shape[0] * gray.shape[1] + 1)
    warning_text_ratio = red + yellow + orange
    if (yellow + orange) > 0.20 and warning_text_ratio > 0.45 and dark < 0.22:
        return 0.0
    score = 1.0
    if plate_type in ("dark_panel", "police_plate", "bus_plate", "truck_plate",
                      "motorcycle_standard", "motorcycle_white_text",
                      "motorcycle_bottom", "motorcycle_tiny"):
        if dark > 0.45 and bright > 0.015:
            score *= 2.2
        elif dark > 0.30:
            score *= 1.55
        else:
            score *= 0.55
    else:
        if dark > 0.28 and bright > 0.01:
            score *= 1.8
        elif bright > 0.20 and dark > 0.04:
            score *= 1.25
    if 0.04 <= edge_density <= 0.38:
        score *= 1.25
    elif edge_density > 0.55:
        score *= 0.55
    if (yellow + orange) > 0.15 and warning_text_ratio > 0.30 and dark < 0.35:
        score *= 0.30
    return score


# -----------------------------------------------------------------------------
# Plate Display Box Mapping
# -----------------------------------------------------------------------------


def crop_bounds_to_display_box(bounds, crop_x, crop_y, scale, original_shape, display_shape):
    if bounds is None:
        return (0, 0, 1, 1)
    x1, y1, x2, y2 = bounds
    ox1 = crop_x + x1
    oy1 = crop_y + y1
    ox2 = crop_x + x2
    oy2 = crop_y + y2
    dx1 = int(ox1 * scale)
    dy1 = int(oy1 * scale)
    dx2 = int(ox2 * scale)
    dy2 = int(oy2 * scale)
    img_h, img_w = display_shape[:2]
    dx1 = max(0, min(img_w - 1, dx1))
    dy1 = max(0, min(img_h - 1, dy1))
    dx2 = max(dx1 + 1, min(img_w, dx2))
    dy2 = max(dy1 + 1, min(img_h, dy2))
    return (dx1, dy1, dx2 - dx1, dy2 - dy1)


def matched_crop_to_display_box(search_crop, final_crop, crop_x, crop_y, scale, display_shape):
    if search_crop is None or final_crop is None:
        return None
    if search_crop.size == 0 or final_crop.size == 0:
        return None
    sh, sw = search_crop.shape[:2]
    fh, fw = final_crop.shape[:2]
    if fh > sh or fw > sw:
        return None
    if fh == sh and fw == sw:
        return crop_bounds_to_display_box((0, 0, sw, sh), crop_x, crop_y,
                                          scale, search_crop.shape, display_shape)
    try:
        result = cv2.matchTemplate(search_crop, final_crop, cv2.TM_SQDIFF_NORMED)
    except cv2.error:
        return None
    min_val, _, min_loc, _ = cv2.minMaxLoc(result)
    if min_val > 0.08:
        return None
    x1, y1 = min_loc
    return crop_bounds_to_display_box((x1, y1, x1 + fw, y1 + fh), crop_x, crop_y,
                                      scale, search_crop.shape, display_shape)


# =============================================================================
# Plate Crop Refinement
# =============================================================================


def refine_plate_crop(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    crop_area = crop_h * crop_w
    if crop_h < 14 or crop_w < 28:
        return plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                            np.array([180, 150, 145], dtype=np.uint8))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)))
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_score = 0.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        if area < crop_area * 0.08 or area > crop_area * 0.98:
            continue
        if aspect_ratio < 0.30 or aspect_ratio > 8.5:
            continue
        if w < 22 or h < 12:
            continue
        roi_hsv = hsv[y:y + h, x:x + w]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 150, 145])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 105], [180, 115, 255])
        if dark_ratio < 0.30 or bright_ratio < 0.018:
            continue
        center_x = (x + w / 2) / max(crop_w, 1)
        center_y = (y + h / 2) / max(crop_h, 1)
        center_bonus = 1.2 if 0.12 <= center_x <= 0.88 and 0.10 <= center_y <= 0.92 else 0.8
        vertical_bonus = 1.15 if h > w * 1.05 else 1.0
        score = (dark_ratio * 1200 + bright_ratio * 1800 + area / max(crop_area, 1) * 600)
        score *= center_bonus * vertical_bonus
        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)
    if best_box is None:
        return refine_crop_from_plate_text(plate_crop)
    x, y, w, h = best_box
    pad_x = max(1, int(w * 0.04))
    pad_y = max(1, int(h * 0.05))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(crop_w, x + w + pad_x)
    y2 = min(crop_h, y + h + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0:
        return plate_crop
    refined_area = refined.shape[0] * refined.shape[1]
    if refined_area < crop_area * 0.12:
        return plate_crop
    return refine_crop_from_plate_text(refined)


def refine_crop_from_plate_text(plate_crop):
    crop_h, crop_w = plate_crop.shape[:2]
    crop_area = crop_h * crop_w
    if crop_h < 14 or crop_w < 28:
        return plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                            np.array([180, 155, 150], dtype=np.uint8))
    dark_near = cv2.dilate(dark_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 9)),
                           iterations=1)
    bright_mask = cv2.inRange(hsv, np.array([0, 0, 105], dtype=np.uint8),
                              np.array([180, 120, 255], dtype=np.uint8))
    bright_mask = cv2.bitwise_and(bright_mask, dark_near)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_RECT, (17, 7)))
    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_score = 0.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < crop_area * 0.015 or area > crop_area * 0.70:
            continue
        aspect_ratio = w / float(h) if h > 0 else 0
        if aspect_ratio < 0.25 or aspect_ratio > 16.0:
            continue
        if aspect_ratio > 10.0 and (y + h / 2) / max(crop_h, 1) < 0.65:
            continue
        if h > w * 1.10:
            pad_x = int(w * 0.28)
            pad_y = int(h * 0.18)
        elif aspect_ratio > 10.0:
            pad_x = int(w * 0.12)
            pad_y = int(h * 1.10)
        else:
            pad_x = int(w * 0.30)
            pad_y = int(h * 0.45)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(crop_w, x + w + pad_x)
        y2 = min(crop_h, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            continue
        roi_hsv = hsv[y1:y2, x1:x2]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 155, 150])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 105], [180, 120, 255])
        candidate_area = (x2 - x1) * (y2 - y1)
        if dark_ratio < 0.42 or bright_ratio < 0.045:
            continue
        if candidate_area < crop_area * 0.10:
            continue
        score = dark_ratio * 1600 + bright_ratio * 2200
        score += (1.0 - min(candidate_area / max(crop_area, 1), 1.0)) * 500
        if score > best_score:
            best_score = score
            best_box = (x1, y1, x2, y2)
    if best_box is None:
        return refine_crop_from_dark_luminance(plate_crop)
    x1, y1, x2, y2 = best_box
    return plate_crop[y1:y2, x1:x2]


def refine_crop_from_dark_luminance(plate_crop):
    crop_h, crop_w = plate_crop.shape[:2]
    crop_area = crop_h * crop_w
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                            np.array([180, 255, 155], dtype=np.uint8))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (21, 11)))
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_area = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        if area < crop_area * 0.20 or area > crop_area * 0.92:
            continue
        if aspect_ratio < 0.6 or aspect_ratio > 7.0:
            continue
        roi_hsv = hsv[y:y + h, x:x + w]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 255, 155])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 105], [180, 120, 255])
        if dark_ratio < 0.45 or bright_ratio < 0.04:
            continue
        if area > best_area:
            best_area = area
            best_box = (x, y, w, h)
    if best_box is None:
        return plate_crop
    x, y, w, h = best_box
    pad_x = max(1, int(w * 0.02))
    pad_y = max(1, int(h * 0.03))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(crop_w, x + w + pad_x)
    y2 = min(crop_h, y + h + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0:
        return plate_crop
    return refined


# =============================================================================
# Vehicle-Specific Detection: Car and Taxi
# =============================================================================


def looks_like_red_passenger_car(image_bgr):
    sig = _extract_color_signals(image_bgr)
    return (
        0.08 < sig["red_body"] < 0.16 and
        sig["white_body"] > 0.25 and
        sig["red_roof"] < 0.10
    )


def looks_like_red_plate_car_context(image_bgr):
    sig = _extract_color_signals(image_bgr)
    return (
        sig["aspect_ratio"] > 0.95 and
        sig["red_body"] < 0.16 and
        sig["red_roof"] < 0.12 and
        sig["yellow_body"] < 0.12 and
        (
            sig["white_body"] < 0.25 or
            sig["red_body"] > 0.08 or
            (
                1.0 < sig["aspect_ratio"] < 1.45 and
                sig["white_body"] > 0.28 and
                sig["red_body"] > 0.045
            )
        )
    )


def refine_red_plate_panel(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    crop_area = crop_h * crop_w
    if crop_h < 20 or crop_w < 80:
        return plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    red_mask1 = cv2.inRange(hsv, np.array([0, 70, 60], dtype=np.uint8),
                            np.array([12, 255, 255], dtype=np.uint8))
    red_mask2 = cv2.inRange(hsv, np.array([168, 70, 60], dtype=np.uint8),
                            np.array([180, 255, 255], dtype=np.uint8))
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7)))
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_score = 0.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        if area < crop_area * 0.06 or area > crop_area * 0.75:
            continue
        if aspect_ratio < 2.0 or aspect_ratio > 8.5:
            continue
        if w < crop_w * 0.18 or h < crop_h * 0.18:
            continue
        roi_hsv = hsv[y:y + h, x:x + w]
        red_ratio = color_ratio(roi_hsv, [0, 70, 60], [12, 255, 255]) + \
                    color_ratio(roi_hsv, [168, 70, 60], [180, 255, 255])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 135], [180, 125, 255])
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 150, 130])
        if red_ratio < 0.30 or bright_ratio < 0.025:
            continue
        score = red_ratio * 1800 + bright_ratio * 2400 + dark_ratio * 250
        score += (1.0 - min(area / max(crop_area, 1), 1.0)) * 300
        if score > best_score:
            best_score = score
            best_box = (x, y, w, h)
    if best_box is None:
        bright = cv2.inRange(hsv, np.array([0, 0, 150], dtype=np.uint8),
                             np.array([180, 125, 255], dtype=np.uint8))
        red_near = cv2.dilate(red_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 15)),
                              iterations=1)
        bright = cv2.bitwise_and(bright, red_near)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / float(h) if h > 0 else 0
            if w < crop_w * 0.25 or h < crop_h * 0.18:
                continue
            if aspect_ratio < 3.0 or aspect_ratio > 10.0:
                continue
            best_box = (x, y, w, h)
            break
        if best_box is None:
            return plate_crop
    x, y, w, h = best_box
    pad_x = max(2, int(w * 0.35 if h < crop_h * 0.45 else w * 0.04))
    pad_y = max(2, int(h * 0.70 if h < crop_h * 0.45 else h * 0.10))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(crop_w, x + w + pad_x)
    y2 = min(crop_h, y + h + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0 or refined.shape[0] * refined.shape[1] < crop_area * 0.05:
        return plate_crop
    return refined


def find_car_red_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 35, 50], dtype=np.uint8),
                       np.array([14, 255, 255], dtype=np.uint8))
    red2 = cv2.inRange(hsv, np.array([165, 35, 50], dtype=np.uint8),
                       np.array([180, 255, 255], dtype=np.uint8))
    red = cv2.bitwise_or(red1, red2)
    red[:int(img_h * 0.48), :] = 0
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7)))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        if area < img_area * 0.0012 or area > img_area * 0.080:
            continue
        if aspect_ratio < 2.4 or aspect_ratio > 8.8:
            continue
        if center_y < 0.48 or center_y > 0.96:
            continue
        if center_x < 0.20 or center_x > 0.80:
            continue
        roi = color_image[y:y + h, x:x + w]
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red_ratio = color_ratio(roi_hsv, [0, 35, 50], [14, 255, 255]) + \
                    color_ratio(roi_hsv, [165, 35, 50], [180, 255, 255])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 135], [180, 150, 255])
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 160, 125])
        if red_ratio < 0.35 or bright_ratio < 0.025:
            continue
        area_fit = max(0.25, 1.0 - min(abs(area / max(img_area, 1) - 0.008) / 0.008, 0.9))
        aspect_fit = max(0.35, 1.0 - min(abs(aspect_ratio - 4.6) / 4.6, 0.9))
        rear_plate_position = 1.0
        if 0.25 <= center_x <= 0.62 and 0.55 <= center_y <= 0.78:
            rear_plate_position = 1.45
        elif center_x > 0.70 or center_y > 0.84:
            rear_plate_position = 0.55
        score = (
            red_ratio * 2600 +
            bright_ratio * 3200 +
            dark_ratio * 350 +
            area_fit * 1400 +
            aspect_fit * 700
        ) * 3.0 * rear_plate_position
        candidates.append({
            "box": (x, y, w, h),
            "score": score,
            "source": "car_red_plate"
        })
    return candidates


def looks_like_taxi_context(image_bgr):
    sig = _extract_color_signals(image_bgr)
    ar = sig["aspect_ratio"]
    red_white_car = (
        1.12 < ar < 1.75 and
        0.14 <= sig["red_body"] <= 0.30 and
        0.22 <= sig["white_body"] <= 0.38 and
        sig["red_roof"] < 0.08 and
        sig["yellow_body"] < 0.035 and
        sig["orange_body"] < 0.035 and
        sig["green_body"] < 0.08
    )
    not_emergency = (
        not looks_like_ambulance_context(image_bgr) and
        sig["bright_red_roof"] < 0.045
    )
    return red_white_car and not_emergency


# =============================================================================
# Vehicle-Specific Detection: Police
# =============================================================================


def police_livery_evidence(image_bgr):
    sig = _extract_color_signals(image_bgr)
    ar = sig["aspect_ratio"]
    car_shape = 1.05 < ar < 1.70
    white_police_body = sig["white_body"] > 0.30
    blue_light_or_marking = sig["blue_roof"] > 0.055 and 0.015 <= sig["blue_body"] <= 0.080
    yellow_checker = 0.012 <= sig["yellow_body"] <= 0.060
    not_red_service = sig["red_body"] < 0.095 and sig["orange_body"] < 0.030
    return car_shape and white_police_body and blue_light_or_marking and yellow_checker and not_red_service


def looks_like_police_context(image_bgr):
    return (
        police_livery_evidence(image_bgr) and
        not looks_like_ambulance_context(image_bgr) and
        not looks_like_taxi_context(image_bgr)
    )


# =============================================================================
# Vehicle-Specific Detection: Bus
# =============================================================================


def looks_like_bus_context(image_bgr):
    sig = _extract_color_signals(image_bgr)
    ar = sig["aspect_ratio"]
    front_bus_shape = 0.86 <= ar <= 1.24 and sig["black_body"] > 0.22
    bus_livery = sig["blue_body"] > 0.09 and sig["red_roof"] > 0.14
    not_fire_truck = sig["red_body"] < 0.15 and sig["orange_body"] < 0.075
    return (
        front_bus_shape and
        bus_livery and
        not_fire_truck and
        bus_front_evidence(image_bgr) and
        not looks_like_ambulance_context(image_bgr) and
        not looks_like_police_context(image_bgr) and
        not looks_like_taxi_context(image_bgr)
    )


def bus_front_evidence(image_bgr):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    route_area = safe_crop(hsv, 0.03, 0.24, 0.18, 0.82)
    windshield = safe_crop(hsv, 0.18, 0.58, 0.12, 0.88)
    lower_body = safe_crop(hsv, 0.58, 0.95, 0.12, 0.88)
    if route_area is None or windshield is None or lower_body is None:
        return False
    route_yellow = color_ratio(route_area, [15, 60, 70], [42, 255, 255])
    route_red = (
        color_ratio(route_area, [0, 60, 50], [12, 255, 255]) +
        color_ratio(route_area, [168, 60, 50], [180, 255, 255])
    )
    windshield_dark = color_ratio(windshield, [0, 0, 0], [180, 110, 125])
    lower_blue = color_ratio(lower_body, [85, 35, 35], [135, 255, 255])
    return route_yellow > 0.08 and route_red > 0.12 and windshield_dark > 0.18 and lower_blue > 0.14


def find_bus_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    bright = cv2.inRange(gray, np.array(95, dtype=np.uint8), np.array(255, dtype=np.uint8))
    dark_near = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                            np.array([180, 210, 150], dtype=np.uint8))
    dark_near = cv2.dilate(dark_near, cv2.getStructuringElement(cv2.MORPH_RECT, (23, 13)))
    bright = cv2.bitwise_and(bright, dark_near)
    bright[:int(img_h * 0.68), :] = 0
    bright[:, :int(img_w * 0.25)] = 0
    bright[:, int(img_w * 0.75):] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        area_ratio = (w * h) / max(img_area, 1)
        if area_ratio < 0.0009 or area_ratio > 0.010:
            continue
        if aspect_ratio < 2.4 or aspect_ratio > 8.2:
            continue
        if center_x < 0.34 or center_x > 0.66:
            continue
        if center_y < 0.76 or center_y > 0.88:
            continue
        pad_x = max(8, int(w * 0.20))
        pad_y = max(5, int(h * 0.40))
        bx1 = max(0, x - pad_x)
        by1 = max(0, y - pad_y)
        bx2 = min(img_w, x + w + pad_x)
        by2 = min(img_h, y + h + pad_y)
        y_fit = 1.0 - min(abs(center_y - 0.81) / 0.10, 0.85)
        x_fit = 1.0 - min(abs(center_x - 0.50) / 0.18, 0.85)
        aspect_fit = 1.0 - min(abs(aspect_ratio - 4.5) / 4.0, 0.80)
        score = (
            area_ratio * 65000 +
            y_fit * 2600 +
            x_fit * 1800 +
            aspect_fit * 900
        ) * 8.0
        candidates.append({
            "box": (bx1, by1, bx2 - bx1, by2 - by1),
            "score": score,
            "source": "bus_plate"
        })
    return candidates


def refine_bus_plate_crop(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    text_bounds, _, text_count = police_plate_text_bounds(plate_crop)
    if text_bounds is None or text_count < 3:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    x1, y1, x2, y2 = text_bounds
    text_w = x2 - x1
    text_h = y2 - y1
    pad_x = max(8, int(text_w * 0.50))
    pad_y = max(5, int(text_h * 0.95))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_x)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0:
        return plate_crop
    return refined


# =============================================================================
# Vehicle-Specific Detection: Truck and Van
# =============================================================================


def looks_like_truck_context(image_bgr):
    sig = _extract_color_signals(image_bgr)
    ar = sig["aspect_ratio"]
    front_box_shape = (
        1.10 <= ar <= 1.55 and
        0.24 <= sig["white_body"] <= 0.55 and
        0.10 <= sig["black_body"] <= 0.36
    )
    non_emergency_colors = (
        sig["red_body"] < 0.08 and
        sig["red_roof"] < 0.06 and
        sig["orange_body"] < 0.025 and
        sig["yellow_body"] < 0.035
    )
    truck_front_details = truck_front_evidence(image_bgr)
    return (
        front_box_shape and
        non_emergency_colors and
        truck_front_details and
        not looks_like_bus_context(image_bgr) and
        not looks_like_ambulance_context(image_bgr) and
        not looks_like_police_context(image_bgr) and
        not looks_like_taxi_context(image_bgr)
    )


def truck_front_evidence(image_bgr):
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    windshield = safe_crop(hsv, 0.12, 0.48, 0.12, 0.88)
    grille = safe_crop(hsv, 0.48, 0.78, 0.18, 0.84)
    lower = safe_crop(hsv, 0.68, 0.94, 0.20, 0.82)
    if windshield is None or grille is None or lower is None:
        return False
    windshield_dark = color_ratio(windshield, [0, 0, 0], [180, 90, 145])
    windshield_blue = color_ratio(windshield, [85, 20, 45], [135, 180, 230])
    grille_dark = color_ratio(grille, [0, 0, 0], [180, 120, 130])
    lower_dark = color_ratio(lower, [0, 0, 0], [180, 150, 130])
    flat_windshield = windshield_dark + windshield_blue > 0.20
    wide_dark_grille = grille_dark > 0.16 or lower_dark > 0.12
    left_side = safe_crop(hsv, 0.24, 0.62, 0.00, 0.18)
    right_side = safe_crop(hsv, 0.24, 0.62, 0.82, 1.00)
    side_dark = 0.0
    if left_side is not None and right_side is not None:
        side_dark = (
            color_ratio(left_side, [0, 0, 0], [180, 130, 130]) +
            color_ratio(right_side, [0, 0, 0], [180, 130, 130])
        )
    return flat_windshield and wide_dark_grille and side_dark > 0.08


def find_truck_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    bright = cv2.inRange(gray, np.array(120, dtype=np.uint8), np.array(255, dtype=np.uint8))
    dark_near = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                            np.array([180, 190, 135], dtype=np.uint8))
    dark_near = cv2.dilate(dark_near, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 13)))
    bright = cv2.bitwise_and(bright, dark_near)
    bright[:int(img_h * 0.76), :] = 0
    bright[:, :int(img_w * 0.25)] = 0
    bright[:, int(img_w * 0.75):] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        area_ratio = (w * h) / max(img_area, 1)
        if area_ratio < 0.0015 or area_ratio > 0.014:
            continue
        if aspect_ratio < 2.2 or aspect_ratio > 5.8:
            continue
        if center_x < 0.38 or center_x > 0.68:
            continue
        if center_y < 0.73 or center_y > 0.90:
            continue
        pad_x = max(10, int(w * 0.10))
        pad_y = max(7, int(h * 0.18))
        bx1 = max(0, x - pad_x)
        by1 = max(0, y - pad_y)
        bx2 = min(img_w, x + w + pad_x)
        by2 = min(img_h, y + h + pad_y)
        y_fit = 1.0 - min(abs(center_y - 0.84) / 0.10, 0.85)
        x_fit = 1.0 - min(abs(center_x - 0.50) / 0.14, 0.85)
        score = (area_ratio * 50000 + y_fit * 2600 + x_fit * 2200 + aspect_ratio * 250) * 8.0
        candidates.append({
            "box": (bx1, by1, bx2 - bx1, by2 - by1),
            "score": score,
            "source": "truck_plate"
        })
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 170, 140], dtype=np.uint8))
    dark[:int(img_h * 0.72), :] = 0
    dark[:, :int(img_w * 0.18)] = 0
    dark[:, int(img_w * 0.82):] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7)))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        area_ratio = (w * h) / max(img_area, 1)
        if area_ratio < 0.00035 or area_ratio > 0.012:
            continue
        if aspect_ratio < 3.0 or aspect_ratio > 8.5:
            continue
        if center_x < 0.34 or center_x > 0.66:
            continue
        if center_y < 0.76 or center_y > 0.90:
            continue
        pad_x = max(8, int(w * 0.55))
        pad_y = max(5, int(h * 3.50))
        bx1 = max(0, x - pad_x)
        by1 = max(0, y - pad_y)
        bx2 = min(img_w, x + w + pad_x)
        by2 = min(img_h, y + h + pad_y)
        roi = color_image[by1:by2, bx1:bx2]
        if roi.size == 0:
            continue
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 170, 155])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 95], [180, 120, 255])
        y_fit = 1.0 - min(abs(center_y - 0.65) / 0.20, 0.85)
        x_fit = 1.0 - min(abs(center_x - 0.50) / 0.22, 0.85)
        aspect_fit = 1.0 - min(abs(aspect_ratio - 6.0) / 4.5, 0.80)
        score = (
            dark_ratio * 2200 +
            bright_ratio * 900 +
            y_fit * 1800 +
            x_fit * 1500 +
            aspect_fit * 900
        ) * 6.0
        candidates.append({
            "box": (bx1, by1, bx2 - bx1, by2 - by1),
            "score": score,
            "source": "truck_plate"
        })
    return candidates


def refine_truck_plate_crop(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    text_bounds, _, text_count = police_plate_text_bounds(plate_crop)
    if text_bounds is None or text_count < 4:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    x1, y1, x2, y2 = text_bounds
    text_w = x2 - x1
    text_h = y2 - y1
    pad_x = max(10, int(text_w * 0.45))
    pad_y = max(7, int(text_h * 1.20))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_x)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0:
        return plate_crop
    return refined


# =============================================================================
# Vehicle-Specific Plate Crops: Police
# =============================================================================


def find_police_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 180, 70], dtype=np.uint8))
    dark[:int(img_h * 0.35), :] = 0
    dark[int(img_h * 0.95):, :] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (35, 7)))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        area_ratio = area / max(img_area, 1)
        if 0.08 <= area_ratio <= 0.20 and center_x < 0.45 and 0.42 <= center_y <= 0.62:
            sx = max(0, x + int(w * 0.42))
            sy = max(0, y + int(h * 0.40))
            sx2 = min(img_w, x + int(w * 0.96))
            sy2 = min(img_h, y + int(h * 0.82))
            sub_roi = color_image[sy:sy2, sx:sx2]
            text_bounds, text_score, text_count = police_plate_text_bounds(sub_roi)
            if text_bounds is not None and text_count >= 3:
                candidates.append({
                    "box": (sx, sy, sx2 - sx, sy2 - sy),
                    "score": (text_score * 20 + 15000) * 5.0,
                    "source": "police_plate"
                })
        if area_ratio < 0.00025 or area_ratio > 0.20:
            continue
        if aspect_ratio < 1.4 or aspect_ratio > 9.8:
            continue
        if center_y < 0.42 or center_y > 0.93:
            continue
        if center_x < 0.06 or center_x > 0.92:
            continue
        roi = color_image[y:y + h, x:x + w]
        text_bounds, text_score, text_count = police_plate_text_bounds(roi)
        if text_bounds is None or text_count < 3:
            continue
        refined = refine_police_plate_crop(roi)
        if refined is None or refined.size == 0:
            continue
        refined_h, refined_w = refined.shape[:2]
        refined_ar = refined_w / max(refined_h, 1)
        if refined_ar < 1.6 or refined_ar > 8.5:
            continue
        refined_hsv = cv2.cvtColor(refined, cv2.COLOR_BGR2HSV)
        dark_ratio = color_ratio(refined_hsv, [0, 0, 0], [180, 180, 125])
        bright_ratio = color_ratio(refined_hsv, [0, 0, 70], [180, 190, 255])
        if dark_ratio < 0.22 or bright_ratio < 0.08:
            continue
        front_fit = max(0.2, 1.0 - abs(center_y - 0.56) / 0.28)
        rear_fit = max(0.2, 1.0 - abs(center_y - 0.84) / 0.20)
        y_fit = max(front_fit, rear_fit)
        size_fit = max(0.25, 1.0 - min(abs(refined_ar - 3.8) / 3.8, 0.9))
        score = (
            dark_ratio * 1800 +
            bright_ratio * 2600 +
            y_fit * 1400 +
            size_fit * 900 +
            text_score * 12
        ) * 5.0
        candidates.append({
            "box": (x, y, w, h),
            "score": score,
            "source": "police_plate"
        })
    return candidates


def refine_police_plate_crop(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 12 or crop_w < 35:
        return plate_crop
    best_group, _, _ = police_plate_text_bounds(plate_crop)
    if best_group is None:
        return plate_crop
    x1, y1, x2, y2 = best_group
    text_w = x2 - x1
    text_h = y2 - y1
    pad_x = max(8, int(text_w * 0.35))
    pad_y = max(5, int(text_h * 0.75))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_x)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0:
        return plate_crop
    return refined


def police_plate_text_bounds(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return None, 0.0, 0
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 12 or crop_w < 35:
        return None, 0.0, 0
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(gray, np.array(65, dtype=np.uint8), np.array(215, dtype=np.uint8))
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 180, 120], dtype=np.uint8))
    dark_near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    bright = cv2.bitwise_and(bright, dark_near)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_y = (y + h / 2) / max(crop_h, 1)
        if area < max(12, crop_h * crop_w * 0.00025):
            continue
        if h < max(5, int(crop_h * 0.035)) or h > crop_h * 0.55:
            continue
        if w < 2 or w > crop_w * 0.28:
            continue
        if aspect_ratio < 0.12 or aspect_ratio > 1.8:
            continue
        if center_y < 0.12 or center_y > 0.88:
            continue
        components.append((x, y, w, h))
    if len(components) < 3:
        return None, 0.0, 0
    best_group = None
    best_score = 0.0
    best_count = 0
    for anchor in components:
        ax, ay, aw, ah = anchor
        anchor_center_y = ay + ah / 2
        group = []
        for comp in components:
            x, y, w, h = comp
            center_y = y + h / 2
            if abs(center_y - anchor_center_y) <= max(8, ah * 0.75, h * 0.75):
                group.append(comp)
        if len(group) < 3:
            continue
        x1 = min(x for x, _, _, _ in group)
        y1 = min(y for _, y, _, _ in group)
        x2 = max(x + w for x, _, w, _ in group)
        y2 = max(y + h for _, y, _, h in group)
        group_w = x2 - x1
        group_h = y2 - y1
        group_ar = group_w / max(group_h, 1)
        if group_ar < 1.4 or group_ar > 9.0:
            continue
        y_center = (y1 + y2) / 2 / max(crop_h, 1)
        if y_center < 0.18:
            continue
        center_fit = 1.0 - min(abs(y_center - 0.50) / 0.45, 0.9)
        group_center_x = (x1 + x2) / 2 / max(crop_w, 1)
        x_fit = 1.0 - min(abs(group_center_x - 0.52) / 0.52, 0.9)
        edge_penalty = 0.25 if x1 < crop_w * 0.08 or x2 > crop_w * 0.96 else 1.0
        score = (
            len(group) * 140 +
            group_ar * 30 +
            center_fit * 90 +
            x_fit * 160 +
            group_w / max(crop_w, 1) * 120
        ) * edge_penalty
        if score > best_score:
            best_score = score
            best_group = (x1, y1, x2, y2)
            best_count = len(group)
    if best_group is None:
        return None, 0.0, 0
    return best_group, best_score, best_count


# =============================================================================
# Vehicle-Specific Detection: Motorcycle
# =============================================================================


def refined_motorcycle_display_box(box, color_image, mode="rear_center"):
    x, y, w, h = box
    img_h, img_w = color_image.shape[:2]
    if mode == "front":
        nx = x + int(w * 0.30)
        ny = y + int(h * 0.03)
        nw = int(w * 0.62)
        nh = int(h * 0.56)
    elif mode == "rear_center":
        nx = x - int(w * 0.06)
        ny = y + int(h * 0.55)
        nw = int(w * 0.54)
        nh = int(h * 0.38)
    else:
        nx = x + int(w * 0.45)
        ny = y + int(h * 0.08)
        nw = int(w * 0.60)
        nh = int(h * 0.84)
    nx = max(0, min(img_w - 1, nx))
    ny = max(0, min(img_h - 1, ny))
    nw = max(1, min(img_w - nx, nw))
    nh = max(1, min(img_h - ny, nh))
    return (nx, ny, nw, nh)


def refine_motorcycle_two_line_crop(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 20 or crop_w < 24:
        return plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, np.array([0, 0, 125], dtype=np.uint8),
                         np.array([180, 150, 255], dtype=np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        center_x = (x + w / 2) / max(crop_w, 1)
        center_y = (y + h / 2) / max(crop_h, 1)
        if area < 6 or area > crop_h * crop_w * 0.12:
            continue
        if h < 2 or w < 2:
            continue
        if center_y < 0.25:
            continue
        components.append((x, y, w, h, center_x, center_y))
    if len(components) < 4:
        return plate_crop
    best_group = None
    best_score = 0.0
    for seed in components:
        seed_x = seed[4]
        seed_y = seed[5]
        group = [
            item for item in components
            if abs(item[4] - seed_x) < 0.36 and abs(item[5] - seed_y) < 0.34
        ]
        if len(group) < 4:
            continue
        row_span = max(item[5] for item in group) - min(item[5] for item in group)
        if row_span < 0.10:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        w = x2 - x1
        h = y2 - y1
        aspect_ratio = w / float(h) if h > 0 else 0
        if aspect_ratio < 0.25 or aspect_ratio > 2.6:
            continue
        score = len(group) * 1000 + row_span * 2200
        score -= abs(aspect_ratio - 1.05) * 350
        score += ((x1 + x2) / 2 / max(crop_w, 1)) * 250
        if score > best_score:
            best_score = score
            best_group = (x1, y1, x2, y2)
    if best_group is None:
        if crop_h > crop_w * 1.25:
            x1 = int(crop_w * 0.40)
            right_roi = plate_crop[:, x1:crop_w]
            right_hsv = cv2.cvtColor(right_roi, cv2.COLOR_BGR2HSV)
            dark_ratio = color_ratio(right_hsv, [0, 0, 0], [180, 190, 150])
            bright_ratio = color_ratio(right_hsv, [0, 0, 120], [180, 150, 255])
            if dark_ratio > 0.28 and bright_ratio > 0.035:
                y1 = int(crop_h * 0.08)
                y2 = int(crop_h * 0.88)
                refined = plate_crop[y1:y2, x1:crop_w]
                if refined.size != 0:
                    return refined
        return plate_crop
    x1, y1, x2, y2 = best_group
    w = x2 - x1
    h = y2 - y1
    pad_x = max(2, int(w * 0.32))
    pad_y = max(2, int(h * 0.35))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_x)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0 or refined.shape[0] * refined.shape[1] < crop_h * crop_w * 0.08:
        return plate_crop
    return refined


def refine_side_motorcycle_plate(plate_crop, return_bounds=False):
    if plate_crop is None or plate_crop.size == 0:
        return (plate_crop, None) if return_bounds else plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 24 or crop_w < 34:
        return (plate_crop, None) if return_bounds else plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    if crop_h > crop_w * 0.90:
        x1 = int(crop_w * 0.40)
        left_probe = hsv[:, int(crop_w * 0.18):x1]
        if left_probe.size != 0:
            left_dark = color_ratio(left_probe, [0, 0, 0], [180, 190, 150])
            left_bright = color_ratio(left_probe, [0, 0, 120], [180, 150, 255])
            if left_dark > 0.24 and left_bright > 0.025:
                x1 = int(crop_w * 0.20)
        right_hsv = hsv[:, x1:crop_w]
        dark_ratio = color_ratio(right_hsv, [0, 0, 0], [180, 190, 150])
        bright_ratio = color_ratio(right_hsv, [0, 0, 120], [180, 150, 255])
        if dark_ratio > 0.28 and bright_ratio > 0.035:
            y1 = int(crop_h * 0.08)
            y2 = int(crop_h * 0.90)
            refined = plate_crop[y1:y2, x1:crop_w]
            if refined.size != 0:
                bounds = (x1, y1, crop_w, y2)
                return (refined, bounds) if return_bounds else refined
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 190, 150], dtype=np.uint8))
    dark_near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)),
                           iterations=1)
    bright = cv2.inRange(hsv, np.array([0, 0, 120], dtype=np.uint8),
                         np.array([180, 150, 255], dtype=np.uint8))
    bright = cv2.bitwise_and(bright, dark_near)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        center_x = x + w / 2
        center_y = y + h / 2
        if area < 5 or area > crop_h * crop_w * 0.16:
            continue
        if w < 2 or h < 3:
            continue
        if center_x < crop_w * 0.35:
            continue
        components.append((x, y, w, h, center_x, center_y))
    if len(components) < 3:
        return (plate_crop, None) if return_bounds else plate_crop
    best_group = None
    best_score = 0.0
    for seed in components:
        seed_x = seed[4]
        seed_y = seed[5]
        group = [
            item for item in components
            if abs(item[4] - seed_x) < crop_w * 0.30 and
            abs(item[5] - seed_y) < crop_h * 0.40
        ]
        if len(group) < 3:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        w = x2 - x1
        h = y2 - y1
        aspect_ratio = w / float(h) if h > 0 else 0
        if aspect_ratio < 0.45 or aspect_ratio > 2.8:
            continue
        right_bonus = (x1 + x2) / 2 / max(crop_w, 1)
        vertical_span = (max(item[5] for item in group) - min(item[5] for item in group)) / max(crop_h, 1)
        score = len(group) * 1000 + right_bonus * 1100 + vertical_span * 700
        if score > best_score:
            best_score = score
            best_group = (x1, y1, x2, y2)
    if best_group is None:
        return (plate_crop, None) if return_bounds else plate_crop
    x1, y1, x2, y2 = best_group
    w = x2 - x1
    h = y2 - y1
    pad_x = max(4, int(w * 0.60))
    pad_y = max(4, int(h * 0.35))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_x)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0 or refined.shape[0] * refined.shape[1] < crop_h * crop_w * 0.08:
        return (plate_crop, None) if return_bounds else plate_crop
    bounds = (x1, y1, x2, y2)
    return (refined, bounds) if return_bounds else refined


def refine_rear_motorcycle_plate(plate_crop, return_bounds=False):
    if plate_crop is None or plate_crop.size == 0:
        return (plate_crop, None) if return_bounds else plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 28 or crop_w < 40:
        return (plate_crop, None) if return_bounds else plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 210, 150], dtype=np.uint8))
    bright = cv2.inRange(hsv, np.array([0, 0, 105], dtype=np.uint8),
                         np.array([180, 170, 255], dtype=np.uint8))
    dark_near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
    bright = cv2.bitwise_and(bright, dark_near)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        center_x = x + w / 2
        center_y = y + h / 2
        if area < 5 or area > crop_h * crop_w * 0.14:
            continue
        if w < 2 or h < 3:
            continue
        if center_y < crop_h * 0.48 or center_y > crop_h * 0.92:
            continue
        if center_x > crop_w * 0.68:
            continue
        components.append((x, y, w, h, center_x, center_y))
    if len(components) < 4:
        return (plate_crop, None) if return_bounds else plate_crop
    row_groups = []
    for comp in sorted(components, key=lambda item: item[5]):
        placed = False
        for row in row_groups:
            row_center = sum(item[5] for item in row) / len(row)
            if abs(comp[5] - row_center) <= max(8, crop_h * 0.055):
                row.append(comp)
                placed = True
                break
        if not placed:
            row_groups.append([comp])
    row_groups = [row for row in row_groups if len(row) >= 2]
    best_rows = None
    best_row_score = 0.0
    for i, row_a in enumerate(row_groups):
        for row_b in row_groups[i + 1:]:
            group = row_a + row_b
            if len(group) < 5:
                continue
            clusters = []
            current = []
            for item in sorted(group, key=lambda comp: comp[0]):
                if not current:
                    current = [item]
                    continue
                previous = current[-1]
                gap = item[0] - (previous[0] + previous[2])
                if gap > max(16, crop_w * 0.08):
                    clusters.append(current)
                    current = [item]
                else:
                    current.append(item)
            if current:
                clusters.append(current)
            compact_group = max(clusters, key=len)
            if len(compact_group) >= 5:
                group = compact_group
            y_a = sum(item[5] for item in row_a) / len(row_a)
            y_b = sum(item[5] for item in row_b) / len(row_b)
            row_gap = abs(y_b - y_a) / max(crop_h, 1)
            if row_gap < 0.08 or row_gap > 0.28:
                continue
            x1 = min(item[0] for item in group)
            y1 = min(item[1] for item in group)
            x2 = max(item[0] + item[2] for item in group)
            y2 = max(item[1] + item[3] for item in group)
            group_w = x2 - x1
            group_h = y2 - y1
            aspect_ratio = group_w / float(group_h) if group_h > 0 else 0
            x_center = (x1 + x2) / 2 / max(crop_w, 1)
            if aspect_ratio < 0.55 or aspect_ratio > 2.2:
                continue
            if x_center < 0.18 or x_center > 0.72:
                continue
            score = len(group) * 1300
            score -= abs(aspect_ratio - 0.95) * 350
            score -= abs(x_center - 0.38) * 250
            if score > best_row_score:
                best_row_score = score
                best_rows = (x1, y1, x2, y2)
    if best_rows is not None:
        x1, y1, x2, y2 = best_rows
        group_w = x2 - x1
        group_h = y2 - y1
        pad_x = max(9, int(group_w * 0.32))
        pad_y = max(6, int(group_h * 0.28))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(crop_w, x2 + pad_x)
        y2 = min(crop_h, y2 + pad_y)
        refined = plate_crop[y1:y2, x1:x2]
        if refined.size != 0:
            bounds = (x1, y1, x2, y2)
            return (refined, bounds) if return_bounds else refined
    best_group = None
    best_score = 0.0
    for seed in components:
        seed_x = seed[4]
        group = [
            item for item in components
            if abs(item[4] - seed_x) < crop_w * 0.46
        ]
        if len(group) < 4:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        group_w = x2 - x1
        group_h = y2 - y1
        aspect_ratio = group_w / float(group_h) if group_h > 0 else 0
        row_span = (max(item[5] for item in group) - min(item[5] for item in group)) / max(crop_h, 1)
        x_center = (x1 + x2) / 2 / max(crop_w, 1)
        if aspect_ratio < 0.45 or aspect_ratio > 2.4:
            continue
        if row_span < 0.18:
            continue
        if x_center < 0.18 or x_center > 0.78:
            continue
        score = len(group) * 1100 + row_span * 1600
        score -= abs(aspect_ratio - 0.85) * 400
        score -= abs(x_center - 0.42) * 300
        if score > best_score:
            best_score = score
            best_group = (x1, y1, x2, y2)
    if best_group is None:
        return (plate_crop, None) if return_bounds else plate_crop
    x1, y1, x2, y2 = best_group
    group_w = x2 - x1
    group_h = y2 - y1
    pad_left = max(8, int(group_w * 0.55))
    pad_right = max(7, int(group_w * 0.45))
    pad_y = max(5, int(group_h * 0.28))
    x1 = max(0, x1 - pad_left)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_right)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0 or refined.shape[0] * refined.shape[1] < crop_h * crop_w * 0.07:
        return (plate_crop, None) if return_bounds else plate_crop
    bounds = (x1, y1, x2, y2)
    return (refined, bounds) if return_bounds else refined


def tighten_rear_motorcycle_text_crop(plate_crop, return_bounds=False):
    if plate_crop is None or plate_crop.size == 0:
        return (plate_crop, None) if return_bounds else plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 35 or crop_w < 45:
        return (plate_crop, None) if return_bounds else plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, np.array([0, 0, 105], dtype=np.uint8),
                         np.array([180, 170, 255], dtype=np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        center_x = x + w / 2
        center_y = y + h / 2
        if area < 5 or area > crop_h * crop_w * 0.14:
            continue
        if w < 2 or h < 3:
            continue
        if center_y < crop_h * 0.28 or center_y > crop_h * 0.92:
            continue
        if center_x > crop_w * 0.58:
            continue
        components.append((x, y, w, h, center_x, center_y))
    if len(components) < 5:
        return (plate_crop, None) if return_bounds else plate_crop
    clusters = []
    current = []
    for item in sorted(components, key=lambda comp: comp[0]):
        if not current:
            current = [item]
            continue
        previous = current[-1]
        gap = item[0] - (previous[0] + previous[2])
        if gap > max(16, crop_w * 0.10):
            clusters.append(current)
            current = [item]
        else:
            current.append(item)
    if current:
        clusters.append(current)
    group = max(clusters, key=len)
    if len(group) < 5:
        return (plate_crop, None) if return_bounds else plate_crop
    x1 = min(item[0] for item in group)
    y1 = min(item[1] for item in group)
    x2 = max(item[0] + item[2] for item in group)
    y2 = max(item[1] + item[3] for item in group)
    group_w = x2 - x1
    group_h = y2 - y1
    if group_w <= 0 or group_h <= 0:
        return (plate_crop, None) if return_bounds else plate_crop
    pad_left = max(12, int(group_w * 0.42))
    pad_right = max(8, int(group_w * 0.22))
    pad_y = max(7, int(group_h * 0.30))
    x1 = max(0, x1 - pad_left)
    y1 = max(0, y1 - pad_y)
    x2 = min(crop_w, x2 + pad_right)
    y2 = min(crop_h, y2 + pad_y)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0:
        return (plate_crop, None) if return_bounds else plate_crop
    bounds = (x1, y1, x2, y2)
    return (refined, bounds) if return_bounds else refined


def refine_front_motorcycle_crop(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    crop_h, crop_w = plate_crop.shape[:2]
    if crop_h < 24 or crop_w < 36:
        return plate_crop
    hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, np.array([0, 0, 115], dtype=np.uint8),
                         np.array([180, 165, 255], dtype=np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 7 or area > crop_h * crop_w * 0.10:
            continue
        if h < 3 or w < 2:
            continue
        center_x = x + w / 2
        center_y = y + h / 2
        if not (0.04 < center_x / crop_w < 0.96 and 0.08 < center_y / crop_h < 0.94):
            continue
        components.append((x, y, w, h, center_x, center_y))
    if len(components) < 4:
        return plate_crop
    best_group = None
    best_score = 0.0
    for seed in components:
        seed_y = seed[5]
        y_tol = max(12, crop_h * 0.11)
        row_items = sorted(
            [item for item in components if abs(item[5] - seed_y) < y_tol],
            key=lambda item: item[0]
        )
        if len(row_items) < 4:
            continue
        clusters = []
        current = [row_items[0]]
        for item in row_items[1:]:
            previous = current[-1]
            gap = item[0] - (previous[0] + previous[2])
            if gap > max(16, crop_w * 0.12):
                clusters.append(current)
                current = [item]
            else:
                current.append(item)
        clusters.append(current)
        for group in clusters:
            if len(group) < 4:
                continue
            x1 = min(item[0] for item in group)
            y1 = min(item[1] for item in group)
            x2 = max(item[0] + item[2] for item in group)
            y2 = max(item[1] + item[3] for item in group)
            w = x2 - x1
            h = y2 - y1
            aspect_ratio = w / float(h) if h > 0 else 0
            if aspect_ratio < 2.0 or aspect_ratio > 12.0:
                continue
            score = len(group) * 1000 + aspect_ratio * 120
            score -= abs((y1 + y2) / 2 / crop_h - 0.50) * 350
            if score > best_score:
                best_score = score
                best_group = (x1, y1, x2, y2, False)
    for seed in components:
        seed_x = seed[4]
        seed_y = seed[5]
        group = [
            item for item in components
            if abs(item[4] - seed_x) < crop_w * 0.46 and
            abs(item[5] - seed_y) < crop_h * 0.34
        ]
        if len(group) < 5:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        w = x2 - x1
        h = y2 - y1
        aspect_ratio = w / float(h) if h > 0 else 0
        row_span = max(item[5] for item in group) - min(item[5] for item in group)
        if row_span < crop_h * 0.13 or aspect_ratio < 0.45 or aspect_ratio > 4.5:
            continue
        score = len(group) * 950 + row_span * 10
        score -= abs(aspect_ratio - 1.35) * 180
        if score > best_score:
            best_score = score
            best_group = (x1, y1, x2, y2, True)
    if best_group is None:
        return plate_crop
    x1, y1, x2, y2, two_line = best_group
    w = x2 - x1
    h = y2 - y1
    if two_line:
        pad_x = max(4, int(w * 0.38))
        pad_y_top = max(3, int(h * 0.28))
        pad_y_bottom = max(5, int(h * 0.85))
    else:
        pad_x = max(4, int(w * 0.16))
        pad_y_top = max(4, int(h * 0.55))
        pad_y_bottom = max(5, int(h * 1.20))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y_top)
    x2 = min(crop_w, x2 + pad_x)
    y2 = min(crop_h, y2 + pad_y_bottom)
    refined = plate_crop[y1:y2, x1:x2]
    if refined.size == 0 or refined.shape[0] * refined.shape[1] < crop_h * crop_w * 0.025:
        return plate_crop
    return refined


def find_motorcycle_two_line_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 180, 165], dtype=np.uint8))
    dark_near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
                           iterations=1)
    bright = cv2.inRange(hsv, np.array([0, 0, 115], dtype=np.uint8),
                         np.array([180, 150, 255], dtype=np.uint8))
    bright[:int(img_h * 0.42), :] = 0
    bright = cv2.bitwise_and(bright, dark_near)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        center_x = x + w / 2
        center_y = y + h / 2
        if area < 6 or area > 800:
            continue
        if h < 2 or w < 2:
            continue
        if not (0.12 < center_x / img_w < 0.78 and 0.45 < center_y / img_h < 0.90):
            continue
        components.append((x, y, w, h, center_x, center_y))
    best = None
    for seed in components:
        seed_x, seed_y = seed[4], seed[5]
        group = [
            item for item in components
            if abs(item[4] - seed_x) < 32 and abs(item[5] - seed_y) < 32
        ]
        if len(group) < 4:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        w = x2 - x1
        h = y2 - y1
        aspect_ratio = w / float(h) if h > 0 else 0
        has_two_rows = (max(item[5] for item in group) - min(item[5] for item in group)) > 9
        if not has_two_rows or not (0.55 < aspect_ratio < 2.8):
            continue
        pad_x = int(w * 0.25)
        pad_y = int(h * 0.30)
        bx = max(0, x1 - pad_x)
        by = max(0, y1 - pad_y)
        bw = min(img_w, x2 + pad_x) - bx
        bh = min(img_h, y2 + pad_y) - by
        if bw <= 0 or bh <= 0:
            continue
        if (bx + bw / 2) / max(img_w, 1) < 0.24:
            continue
        box_area = bw * bh
        if box_area < img_area * 0.004 or box_area > img_area * 0.12:
            continue
        roi = color_image[by:by + bh, bx:bx + bw]
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 180, 165])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 110], [180, 150, 255])
        if dark_ratio < 0.35 or bright_ratio < 0.05:
            continue
        center_y = (by + bh / 2) / max(img_h, 1)
        box_area_ratio = box_area / max(img_area, 1)
        score = (
            len(group) * 850 +
            dark_ratio * 1000 +
            bright_ratio * 2400 +
            max(0.0, center_y - 0.55) * 4500 -
            abs(aspect_ratio - 1.2) * 1200 -
            box_area_ratio * 4500
        )
        candidate = {
            "box": (bx, by, bw, bh),
            "score": score,
            "source": "motorcycle_two_line"
        }
        if best is None or score > best["score"]:
            best = candidate
    if best is None or best["score"] < 6800:
        return []
    return [best]


def find_front_motorcycle_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8),
                       np.array([180, 170, 150], dtype=np.uint8))
    dark_near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 11)),
                           iterations=1)
    bright = cv2.inRange(hsv, np.array([0, 0, 125], dtype=np.uint8),
                         np.array([180, 135, 255], dtype=np.uint8))
    bright = cv2.bitwise_and(bright, dark_near)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        center_x = x + w / 2
        center_y = y + h / 2
        if area < 20 or area > 4000:
            continue
        if h < 4 or w < 3:
            continue
        if not (0.15 < center_x / img_w < 0.85 and 0.12 < center_y / img_h < 0.72):
            continue
        components.append((x, y, w, h, center_x, center_y))
    best = None
    front_text_best = find_front_fairing_text_candidate(color_image, components)
    if front_text_best is not None:
        return [front_text_best]
    for seed in components:
        seed_y = seed[5]
        row_items = sorted(
            [item for item in components if abs(item[5] - seed_y) < 18],
            key=lambda item: item[0]
        )
        if len(row_items) < 4:
            continue
        clusters = []
        current = [row_items[0]]
        for item in row_items[1:]:
            previous = current[-1]
            gap = item[0] - (previous[0] + previous[2])
            if gap > max(28, img_w * 0.08):
                clusters.append(current)
                current = [item]
            else:
                current.append(item)
        clusters.append(current)
        for group in clusters:
            if len(group) < 4:
                continue
            x1 = min(item[0] for item in group)
            y1 = min(item[1] for item in group)
            x2 = max(item[0] + item[2] for item in group)
            y2 = max(item[1] + item[3] for item in group)
            w = x2 - x1
            h = y2 - y1
            aspect_ratio = w / float(h) if h > 0 else 0
            if aspect_ratio < 2.0 or aspect_ratio > 9.5:
                continue
            candidate = _build_front_motorcycle_candidate(
                color_image, x1, y1, x2, y2, len(group), aspect_ratio, two_line=False
            )
            if candidate is not None and (best is None or candidate["score"] > best["score"]):
                best = candidate
    for seed in components:
        seed_x = seed[4]
        seed_y = seed[5]
        group = [
            item for item in components
            if abs(item[4] - seed_x) < 115 and abs(item[5] - seed_y) < 90
        ]
        if len(group) < 6:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        w = x2 - x1
        h = y2 - y1
        aspect_ratio = w / float(h) if h > 0 else 0
        row_span = max(item[5] for item in group) - min(item[5] for item in group)
        if row_span < 35 or aspect_ratio < 0.75 or aspect_ratio > 4.0:
            continue
        candidate = _build_front_motorcycle_candidate(
            color_image, x1, y1, x2, y2, len(group), aspect_ratio, two_line=True
        )
        if candidate is not None and (best is None or candidate["score"] > best["score"]):
            best = candidate
    if best is None or best["score"] < 6500:
        return []
    return [best]


def find_front_fairing_text_candidate(color_image, components):
    img_h, img_w = color_image.shape[:2]
    sig = _extract_color_signals(color_image)
    if sig["red_body"] < 0.12 or img_w / max(img_h, 1) > 0.90:
        return None
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    focused = [
        item for item in components
        if 0.34 < item[4] / max(img_w, 1) < 0.56 and
        0.30 < item[5] / max(img_h, 1) < 0.46
    ]
    if len(focused) < 5:
        return None
    best = None
    best_score = 0.0
    for seed in focused:
        seed_x = seed[4]
        seed_y = seed[5]
        group = [
            item for item in focused
            if abs(item[4] - seed_x) < img_w * 0.11 and
            abs(item[5] - seed_y) < img_h * 0.075
        ]
        if len(group) < 5:
            continue
        x1 = min(item[0] for item in group)
        y1 = min(item[1] for item in group)
        x2 = max(item[0] + item[2] for item in group)
        y2 = max(item[1] + item[3] for item in group)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        aspect_ratio = w / float(h)
        row_span = max(item[5] for item in group) - min(item[5] for item in group)
        center_x = (x1 + x2) / 2 / max(img_w, 1)
        center_y = (y1 + y2) / 2 / max(img_h, 1)
        if row_span < img_h * 0.035:
            continue
        if aspect_ratio < 0.65 or aspect_ratio > 4.2:
            continue
        if not (0.34 < center_x < 0.62 and 0.28 < center_y < 0.46):
            continue
        pad_x = max(8, int(w * 0.10))
        pad_y = max(6, int(h * 0.16))
        bx = max(0, x1 - pad_x)
        by = max(0, y1 - pad_y)
        bx2 = min(img_w, x2 + pad_x)
        by2 = min(img_h, y2 + pad_y)
        bw = bx2 - bx
        bh = by2 - by
        if bw <= 0 or bh <= 0:
            continue
        roi_hsv = hsv[by:by2, bx:bx2]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 170, 150])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 115], [180, 165, 255])
        if dark_ratio < 0.32 or bright_ratio < 0.055:
            continue
        score = (
            len(group) * 1700 +
            row_span * 18 +
            dark_ratio * 1800 +
            bright_ratio * 3400 -
            abs(center_x - 0.48) * 1600 -
            abs(center_y - 0.37) * 1600
        )
        if score > best_score:
            best_score = score
            best = {
                "box": (bx, by, bw, bh),
                "score": score,
                "source": "motorcycle_front_text"
            }
    return best


def _build_front_motorcycle_candidate(color_image, x1, y1, x2, y2, component_count,
                                      aspect_ratio, two_line):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    if two_line:
        pad_x = int(w * 0.24)
        pad_y = int(h * 0.35)
    else:
        pad_x = int(w * 0.18)
        pad_y = int(h * 0.90)
    bx = max(0, x1 - pad_x)
    by = max(0, y1 - pad_y)
    bw = min(img_w, x2 + pad_x) - bx
    bh = min(img_h, y2 + pad_y) - by
    if bw <= 0 or bh <= 0:
        return None
    if bx < img_w * 0.05 or by < img_h * 0.05:
        return None
    box_area_ratio = (bw * bh) / max(img_area, 1)
    if box_area_ratio < 0.006 or box_area_ratio > 0.32:
        return None
    roi = color_image[by:by + bh, bx:bx + bw]
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 170, 150])
    bright_ratio = color_ratio(roi_hsv, [0, 0, 120], [180, 145, 255])
    if dark_ratio < 0.40 or bright_ratio < 0.055:
        return None
    center_x = (bx + bw / 2) / max(img_w, 1)
    center_y = (by + bh / 2) / max(img_h, 1)
    if center_y < 0.16 or center_y > 0.62:
        return None
    center_bonus = 1.20 if 0.25 < center_x < 0.72 else 0.85
    vertical_bonus = 1.12 if 0.18 < center_y < 0.62 else 0.90
    shape_target = 1.7 if two_line else 4.5
    score = (
        component_count * 900 +
        dark_ratio * 1200 +
        bright_ratio * 2600 -
        abs(aspect_ratio - shape_target) * 250 -
        box_area_ratio * 1800
    ) * center_bonus * vertical_bonus
    return {
        "box": (bx, by, bw, bh),
        "score": score,
        "source": "motorcycle_front"
    }


# =============================================================================
# Vehicle-Specific Detection: Emergency and Ambulance
# =============================================================================


def looks_like_emergency_vehicle(image_bgr):
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    body = hsv[int(h * 0.20):int(h * 0.72), int(w * 0.10):int(w * 0.90)]
    roof = hsv[int(h * 0.03):int(h * 0.30), int(w * 0.15):int(w * 0.85)]
    red_body = color_ratio(body, [0, 60, 40], [12, 255, 255]) + \
               color_ratio(body, [168, 60, 40], [180, 255, 255])
    red_roof = color_ratio(roof, [0, 60, 40], [12, 255, 255]) + \
               color_ratio(roof, [168, 60, 40], [180, 255, 255])
    orange_body = color_ratio(body, [8, 100, 80], [18, 255, 255])
    return red_body > 0.14 or (red_body > 0.08 and red_roof > 0.08) or orange_body > 0.05


def find_emergency_text_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, np.array([0, 0, 120], dtype=np.uint8),
                         np.array([180, 100, 255], dtype=np.uint8))
    bright[:int(img_h * 0.55), :] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    bright = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)),
                        iterations=1)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        if area < img_area * 0.00015 or area > img_area * 0.035:
            continue
        if aspect_ratio < 0.30 or aspect_ratio > 7.0:
            continue
        if center_x < 0.10 or center_x > 0.72:
            continue
        if center_y < 0.58:
            continue
        pad_x = int(w * 0.35)
        pad_y = int(h * 0.65)
        bx = max(0, x - pad_x)
        by = max(0, y - pad_y)
        bw = min(img_w, x + w + pad_x) - bx
        bh = min(img_h, y + h + pad_y) - by
        if bw <= 0 or bh <= 0:
            continue
        roi = color_image[by:by + bh, bx:bx + bw]
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 150, 150])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 115], [180, 110, 255])
        if dark_ratio < 0.22 or bright_ratio < 0.035:
            continue
        lower_bonus = 1.0 + max(0.0, center_y - 0.62) * 2.5
        center_bonus = 1.25 if 0.25 <= center_x <= 0.70 else 0.75
        vertical_bonus = 2.4 if bh > bw * 1.25 else 1.0
        size_fit = max(0.30, 1.0 - min(abs((bw * bh / (img_area + 1)) - 0.006) / 0.006, 0.9))
        score = (
            dark_ratio * 1800 +
            bright_ratio * 2200 +
            size_fit * 900
        ) * lower_bonus * center_bonus * vertical_bonus
        candidates.append({
            "box": (bx, by, bw, bh),
            "score": score,
            "source": "emergency_text"
        })
    return candidates


def ambulance_text_evidence(image_bgr):
    img_h, img_w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 55, 70], dtype=np.uint8),
                       np.array([12, 255, 255], dtype=np.uint8))
    red2 = cv2.inRange(hsv, np.array([168, 55, 70], dtype=np.uint8),
                       np.array([180, 255, 255], dtype=np.uint8))
    red = cv2.bitwise_or(red1, red2)
    red[:int(img_h * 0.06), :] = 0
    red[int(img_h * 0.76):, :] = 0
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    word_mask = cv2.morphologyEx(red, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (31, 5)))
    contours, _ = cv2.findContours(word_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    upper_word = False
    front_word = False
    best_score = 0.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        if area < img_h * img_w * 0.00055 or area > img_h * img_w * 0.080:
            continue
        if aspect_ratio < 4.0 or aspect_ratio > 16.0:
            continue
        if h < 9:
            continue
        if center_x < 0.22 or center_x > 0.88:
            continue
        roi = red[y:y + h, x:x + w]
        red_density = cv2.countNonZero(roi) / float(area + 1e-6)
        if red_density < 0.12:
            continue
        band_score = aspect_ratio * red_density * (area / max(img_h * img_w, 1)) * 1000
        best_score = max(best_score, band_score)
        if 0.08 <= center_y <= 0.30 and 0.28 <= center_x <= 0.72:
            upper_word = True
        if 0.34 <= center_y <= 0.58 and 0.35 <= center_x <= 0.84:
            front_word = True
    return {
        "upper_word": upper_word,
        "front_word": front_word,
        "score": best_score,
        "has_ambulance_text": upper_word and front_word
    }


def looks_like_ambulance_context(image_bgr):
    sig = _extract_color_signals(image_bgr)
    text = ambulance_text_evidence(image_bgr)
    van_like = (
        0.86 < sig["aspect_ratio"] < 1.45 and
        sig["white_body"] > 0.34 and
        0.015 < sig["red_body"] < 0.12 and
        sig["yellow_body"] < 0.06 and
        sig["orange_body"] < 0.04 and
        sig["green_body"] < 0.08
    )
    return van_like and text["has_ambulance_text"]


def find_ambulance_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, np.array([0, 0, 125], dtype=np.uint8),
                         np.array([180, 90, 255], dtype=np.uint8))
    bright[:int(img_h * 0.64), :] = 0
    bright[:, :int(img_w * 0.10)] = 0
    bright[:, int(img_w * 0.92):] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        if area < img_area * 0.00045 or area > img_area * 0.030:
            continue
        if aspect_ratio < 2.0 or aspect_ratio > 8.5:
            continue
        if center_x < 0.22 or center_x > 0.90:
            continue
        if center_y < 0.70 or center_y > 0.94:
            continue
        if center_y > 0.86 and center_x < 0.55:
            continue
        pad_x = max(8, int(w * 0.42))
        pad_y = max(5, int(h * 0.70))
        bx = max(0, x - pad_x)
        by = max(0, y - pad_y)
        bx2 = min(img_w, x + w + pad_x)
        by2 = min(img_h, y + h + pad_y)
        bw = bx2 - bx
        bh = by2 - by
        if bw <= 0 or bh <= 0:
            continue
        if bw / float(max(bh, 1)) < 1.55 or bw / float(max(bh, 1)) > 7.5:
            continue
        roi_hsv = hsv[by:by2, bx:bx2]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 150, 125])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 120], [180, 110, 255])
        if dark_ratio < 0.24 or bright_ratio < 0.08:
            continue
        y_fit = max(0.35, 1.0 - abs(center_y - 0.78) / 0.20)
        score = (
            bright_ratio * 3600 +
            dark_ratio * 1600 +
            aspect_ratio * 250 +
            y_fit * 900
        ) * 4.0
        candidates.append({
            "box": (bx, by, bw, bh),
            "score": score * 2.0,
            "source": "ambulance_plate"
        })
    return candidates


# =============================================================================
# Vehicle-Specific Detection: Military and Tank
# =============================================================================


def looks_like_tank_context(image_bgr):
    sig = _extract_color_signals(image_bgr)
    ar = sig["aspect_ratio"]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    def ratio(region, lower, upper):
        roi = safe_crop(hsv, *region)
        if roi is None:
            return 0.0
        return color_ratio(roi, lower, upper)
    body_region = (0.20, 0.72, 0.10, 0.90)
    right_body_region = (0.35, 0.75, 0.55, 0.90)
    lower_mid_region = (0.45, 0.82, 0.18, 0.82)
    body_olive = ratio(body_region, [35, 20, 35], [95, 180, 210])
    right_olive = ratio(right_body_region, [35, 20, 35], [95, 180, 210])
    lower_olive = ratio(lower_mid_region, [35, 20, 35], [95, 180, 210])
    body_gray_green = ratio(body_region, [35, 10, 45], [105, 120, 220])
    strong_green_armor = (
        ar > 1.55 and
        sig["green_body"] > 0.20 and
        sig["green_full"] > 0.14 and
        sig["black_lower"] > 0.18 and
        sig["red_body"] < 0.08
    )
    dark_front_armor = (
        1.05 < ar < 1.55 and
        sig["black_body"] > 0.28 and
        sig["black_lower"] > 0.50 and
        sig["white_body"] < 0.08 and
        sig["red_body"] < 0.09 and
        sig["orange_body"] < 0.07
    )
    armored_utility = (
        1.10 < ar < 1.48 and
        sig["green_body"] > 0.18 and
        sig["green_full"] > 0.12 and
        sig["black_body"] > 0.20 and
        sig["black_lower"] > 0.30 and
        sig["red_body"] < 0.08 and
        sig["orange_body"] < 0.03 and
        sig["yellow_body"] < 0.04
    )
    light_camouflage_utility = (
        1.18 < ar < 1.48 and
        body_olive > 0.10 and
        right_olive > 0.15 and
        lower_olive > 0.05 and
        body_gray_green > 0.20 and
        sig["red_body"] < 0.07 and
        sig["orange_body"] < 0.02 and
        sig["yellow_body"] < 0.03
    )
    return strong_green_armor or dark_front_armor or armored_utility or light_camouflage_utility


def find_tank_plate_candidates(color_image):
    img_h, img_w = color_image.shape[:2]
    img_area = img_h * img_w
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, np.array([0, 0, 125], dtype=np.uint8),
                         np.array([180, 155, 255], dtype=np.uint8))
    bright[:int(img_h * 0.50), :] = 0
    bright[:, :int(img_w * 0.04)] = 0
    bright[:, int(img_w * 0.96):] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (7, 2)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        center_x = (x + w / 2) / max(img_w, 1)
        center_y = (y + h / 2) / max(img_h, 1)
        if (
            area >= 20 and
            0.26 <= center_x <= 0.56 and
            0.70 <= center_y <= 0.82 and
            4 <= h <= img_h * 0.06
        ):
            components.append((x, y, w, h))
        if area < 18 or area > img_area * 0.010:
            continue
        if w < 7 or h < 3:
            continue
        if aspect_ratio < 1.6 or aspect_ratio > 8.0:
            continue
        if center_x < 0.08 or center_x > 0.76:
            continue
        if center_y < 0.62 or center_y > 0.88:
            continue
        pad_x = max(5, int(w * 0.35))
        pad_y = max(3, int(h * 0.60))
        bx = max(0, x - pad_x)
        by = max(0, y - pad_y)
        bx2 = min(img_w, x + w + pad_x)
        by2 = min(img_h, y + h + pad_y)
        if (
            img_w / max(img_h, 1) < 1.55 and
            0.38 <= center_x <= 0.48 and
            0.66 <= center_y <= 0.72
        ):
            bx = max(0, bx - int(w * 1.8))
            bx2 = min(img_w, bx2 + int(w * 0.8))
            by = max(0, by - max(1, int(h * 0.25)))
            by2 = min(img_h, by2 + max(1, int(h * 0.25)))
        if center_x < 0.36:
            bx2 = min(img_w, bx2 + int((bx2 - bx) * 0.55))
        bw = bx2 - bx
        bh = by2 - by
        if bw <= 0 or bh <= 0:
            continue
        if bw / float(max(bh, 1)) < 1.8:
            continue
        if bh > img_h * 0.18:
            continue
        box_area_ratio = (bw * bh) / max(img_area, 1)
        if box_area_ratio > 0.035:
            continue
        roi_hsv = hsv[by:by2, bx:bx2]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 190, 115])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 115], [180, 155, 255])
        if dark_ratio < 0.16 or bright_ratio < 0.020:
            continue
        y_fit = max(0.25, 1.0 - abs(center_y - 0.78) / 0.32)
        center_fit = 1.15 if 0.15 <= center_x <= 0.62 else 0.85
        small_fit = max(0.35, 1.0 - box_area_ratio / 0.035)
        score = (
            bright_ratio * 3800 +
            dark_ratio * 1200 +
            area * 4 +
            y_fit * 700 +
            small_fit * 500
        ) * center_fit
        candidates.append({
            "box": (bx, by, bw, bh),
            "score": score * 3.0,
            "source": "tank_plate"
        })
    components = sorted(components, key=lambda box: (box[1], box[0]))
    for i, first in enumerate(components):
        group = [first]
        fx, fy, fw, fh = first
        first_cy = fy + fh / 2
        last_x2 = fx + fw
        for other in components[i + 1:]:
            ox, oy, ow, oh = other
            other_cy = oy + oh / 2
            gap = ox - last_x2
            if abs(other_cy - first_cy) > max(10, fh * 0.9, oh * 0.9):
                continue
            if gap < -8:
                continue
            if gap > img_w * 0.055:
                break
            group.append(other)
            last_x2 = max(last_x2, ox + ow)
        if len(group) < 2:
            continue
        x1 = min(box[0] for box in group)
        y1 = min(box[1] for box in group)
        x2 = max(box[0] + box[2] for box in group)
        y2 = max(box[1] + box[3] for box in group)
        gw = x2 - x1
        gh = y2 - y1
        group_aspect = gw / float(max(gh, 1))
        group_center_x = (x1 + gw / 2) / max(img_w, 1)
        group_center_y = (y1 + gh / 2) / max(img_h, 1)
        if gw < img_w * 0.055 or gw > img_w * 0.20:
            continue
        if gh < 8 or gh > img_h * 0.08:
            continue
        if group_aspect < 2.2 or group_aspect > 7.0:
            continue
        if not (0.30 <= group_center_x <= 0.50 and 0.72 <= group_center_y <= 0.82):
            continue
        pad_x = max(7, int(gw * 0.15))
        pad_y = max(4, int(gh * 0.35))
        bx = max(0, x1 - pad_x)
        by = max(0, y1 - pad_y)
        bx2 = min(img_w, x2 + pad_x)
        by2 = min(img_h, y2 + pad_y)
        bw = bx2 - bx
        bh = by2 - by
        if bw <= 0 or bh <= 0:
            continue
        roi_hsv = hsv[by:by2, bx:bx2]
        dark_ratio = color_ratio(roi_hsv, [0, 0, 0], [180, 190, 115])
        bright_ratio = color_ratio(roi_hsv, [0, 0, 115], [180, 155, 255])
        if dark_ratio < 0.25 or bright_ratio < 0.04:
            continue
        center_fit = max(0.45, 1.0 - abs(group_center_x - 0.40) / 0.22)
        y_fit = max(0.45, 1.0 - abs(group_center_y - 0.77) / 0.20)
        score = (
            bright_ratio * 5200 +
            dark_ratio * 1800 +
            gw * gh * 5 +
            len(group) * 700 +
            center_fit * 1200 +
            y_fit * 900
        )
        candidates.append({
            "box": (bx, by, bw, bh),
            "score": score * 4.0,
            "source": "tank_plate"
        })
    return candidates


# =============================================================================
# Plate Type and Image Signal Extraction
# =============================================================================


def classify_plate_type(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return "unknown"
    hsv  = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    h, w = hsv.shape[:2]
    center_start_y = max(0, h // 3)
    center_end_y = min(h, (2 * h) // 3)
    center_start_x = max(0, w // 3)
    center_end_x = min(w, (2 * w) // 3)
    center_hsv = hsv[center_start_y:center_end_y, center_start_x:center_end_x]
    red1 = color_ratio(center_hsv, [0,  70, 50], [10,  255, 255])
    red2 = color_ratio(center_hsv, [170, 70, 50], [180, 255, 255])
    red_ratio = red1 + red2
    center_gray = gray[center_start_y:center_end_y, center_start_x:center_end_x]
    mean_brightness = float(np.mean(center_gray))
    if red_ratio > 0.45 and mean_brightness < 130: # Extremely high threshold - almost all red needed
        return "diplomatic_red_background"
    if mean_brightness > 140:  # Also stricter
        return "taxi_white_background"
    return "standard_black_background"


def _extract_color_signals(image_bgr):
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    roof  = safe_crop(hsv, 0.03, 0.30, 0.15, 0.85)
    body  = safe_crop(hsv, 0.20, 0.72, 0.10, 0.90)
    lower = safe_crop(hsv, 0.55, 0.85, 0.10, 0.90)
    full  = hsv
    def r(roi, lo, hi):
        if roi is None:
            return 0.0
        return color_ratio(roi, lo, hi)
    signals = {}
    for zone_name, zone in [("roof", roof), ("body", body), ("lower", lower), ("full", full)]:
        lo_r1, hi_r1 = [0,  60, 40], [12,  255, 255]
        lo_r2, hi_r2 = [168, 60, 40], [180, 255, 255]
        signals[f"red_{zone_name}"]   = r(zone, lo_r1, hi_r1) + r(zone, lo_r2, hi_r2)
    for zone_name, zone in [("roof", roof), ("body", body), ("full", full)]:
        signals[f"blue_{zone_name}"]  = r(zone, [90, 50, 40], [130, 255, 255])
    for zone_name, zone in [("body", body), ("full", full)]:
        signals[f"green_{zone_name}"] = r(zone, [35, 40, 30], [90, 255, 200])
    for zone_name, zone in [("body", body), ("full", full)]:
        signals[f"white_{zone_name}"] = r(zone, [0, 0, 160], [180, 40, 255])
    signals["yellow_body"]  = r(body, [18, 80, 80], [35, 255, 255])
    signals["yellow_lower"] = r(lower, [18, 80, 60], [35, 255, 255])
    signals["black_body"]   = r(body, [0, 0, 0], [180, 255, 55])
    signals["black_lower"]  = r(lower, [0, 0, 0], [180, 255, 55])
    signals["cyan_roof"]    = r(roof, [85, 50, 100], [100, 255, 255])
    signals["orange_body"]  = r(body, [8, 100, 80], [18, 255, 255])
    signals["bright_red_roof"] = r(roof, [0, 150, 100], [12, 255, 255]) + \
                                 r(roof, [168, 150, 100], [180, 255, 255])
    if body is not None:
        h_channel = body[:, :, 0]
        signals["hue_variance"] = np.std(h_channel) / 255.0
    else:
        signals["hue_variance"] = 0.0
    signals["aspect_ratio"] = w / max(h, 1)
    return signals


def _shape_signals(image_bgr, plate_box):
    h, w = image_bgr.shape[:2]
    img_area = h * w
    if plate_box is None:
        return {
            "relative_plate_area": 0.0,
            "plate_y_fraction": 0.5,
            "image_area_px": img_area,
            "image_aspect_ratio": w / max(h, 1),
            "plate_aspect_ratio": 1.0,
            "plate_vertical_position": 0.5,
            "vehicle_height_estimate": h,
            "vehicle_width_estimate": w,
        }
    px, py, pw, ph = plate_box
    plate_area = pw * ph
    plate_cy   = py + ph / 2
    image_aspect_ratio = w / max(h, 1)
    plate_aspect_ratio = pw / max(ph, 1)
    plate_vertical_position = plate_cy / max(h, 1)
    estimated_vehicle_height = h
    estimated_vehicle_width = w
    return {
        "relative_plate_area": plate_area / (img_area + 1e-6),
        "plate_y_fraction": plate_cy / max(h, 1),
        "image_area_px": img_area,
        "image_aspect_ratio": image_aspect_ratio,
        "plate_aspect_ratio": plate_aspect_ratio,
        "plate_vertical_position": plate_vertical_position,
        "vehicle_height_estimate": estimated_vehicle_height,
        "vehicle_width_estimate": estimated_vehicle_width,
    }


# =============================================================================
# Vehicle Type Classification
# =============================================================================


def classify_vehicle(image_bgr, plate_type, plate_box):
    sig   = _extract_color_signals(image_bgr)
    shape = _shape_signals(image_bgr, plate_box)
    scores = {t: 0.0 for t in ALLOWED_TYPES}
    scores["car"] += 1.0          # small prior so it's never zero
    if plate_type == "taxi_white_background":
        scores["car"]        += 14.0      # Enhanced: taxis are almost always cars
        scores["van"]        +=  2.5      # Secondary possibility
        scores["van"]        +=  0.5      # Very rare
        plate_area_ratio = shape["relative_plate_area"]
        if plate_area_ratio < 0.020 and plate_area_ratio > 0:  # Relaxed to 0.020
            scores["motorcycle"] += 8.0  # Strong boost for small white plate = motorcycle
            scores["car"] -= 5.0  # Suppress taxi/car
    elif plate_type == "diplomatic_red_background":
        scores["car"] += 10.0             # Enhanced: diplomatic -> executive car
        scores["van"] += 1.0              # Rare but possible
        plate_area_ratio = shape["relative_plate_area"]
        if plate_area_ratio < 0.012 and plate_area_ratio > 0:
            scores["motorcycle"] += 6.0  # Boost motorcycle for false-positive red
            scores["car"] -= 3.0  # Suppress car
    elif plate_type == "standard_black_background":
        plate_area_ratio = shape["relative_plate_area"]
        img_aspect = shape["image_aspect_ratio"]  # width/height ratio
        if plate_area_ratio < 0.0065:
            if img_aspect < 0.85:  # Narrow = motorcycle
                scores["motorcycle"]              += 9.0  # STRONG boost
                scores["car"]                     += 0.5
                scores["van"]                     += 0.2
            else:  # Wide image = likely a car with distant/small plate
                scores["car"]                     += 4.0
                scores["motorcycle"]              += 1.0
                scores["van"]                     += 0.5
        elif plate_area_ratio < 0.015:
            if img_aspect < 0.85:
                scores["motorcycle"]              += 6.0
                scores["car"]                     += 1.0
            else:
                scores["car"]                     += 3.0
                scores["motorcycle"]              += 0.8
        elif plate_area_ratio < 0.030:
            scores["car"]                     += 2.5
            scores["motorcycle"]              += 1.0
            scores["van"]                     += 1.0
        else:
            scores["car"]                     += 2.5
            scores["van"]                     += 1.5
            scores["motorcycle"]              += 0.5
            scores["ladder truck fire fighter"] += 0.8
            scores["military vehicle"]        += 0.5
    red_intensity = sig["red_body"] * 0.7 + sig["red_roof"] * 0.3  # Weighted red
    if sig["red_body"] > 0.40:  # Very intense red
        scores["ladder truck fire fighter"] += 12.0
    elif sig["red_body"] > 0.28:
        scores["ladder truck fire fighter"] += 8.0
    elif sig["red_body"] > 0.15:
        scores["ladder truck fire fighter"] += 4.0
    elif sig["red_body"] > 0.08:
        scores["ladder truck fire fighter"] += 1.5
    if sig["red_roof"] > 0.10:
        scores["van"] += 2.0  # Reduced - roof color alone doesn't determine vehicle
    elif sig["red_roof"] > 0.06:
        scores["van"] += 1.0  # Further reduced
    if sig["red_body"] > 0.06 and sig["red_body"] < 0.18:  # Moderate red body
        scores["van"] += 1.0  # Reduced - red isn't strong van indicator
    if sig["white_body"] > 0.20 and sig["red_roof"] > 0.02:
        scores["van"] *= 0.7  # Reduce van confidence
        scores["car"]  += 1.5  # Boost car - typical car with red roof
    if sig["white_body"] > 0.50:
        scores["van"]       += 6.0
        scores["car"]       += 1.5  # Only light boost - cars rarely this white
    elif sig["white_body"] > 0.45:
        if sig["red_body"] < 0.10 and sig["orange_body"] < 0.02:
            scores["van"]   += 5.5  # Very strong van indicator
        else:
            scores["van"]   += 2.5
        scores["car"]       += 1.0  # Reduced car boost
    elif sig["white_body"] > 0.35:
        if sig["red_body"] < 0.08 and sig["orange_body"] < 0.01:
            scores["van"]   += 4.5  # Strong van signal
        else:
            scores["van"]   += 1.5
        scores["car"]       += 0.8  # Minimal car boost for high white
    elif sig["white_body"] > 0.28:
        scores["van"]       += 1.5
        scores["car"]       += 1.2
    elif sig["white_body"] > 0.15:
        scores["van"]       += 0.8
        scores["car"]       += 0.8
    if sig["blue_body"] > 0.20 or sig["blue_roof"] > 0.25:
        scores["van"] += 3.0
        scores["car"]  += 1.0  # But cars can be blue too
    elif sig["blue_body"] > 0.15 or sig["blue_roof"] > 0.20:
        scores["van"] += 1.5
        scores["car"]  += 0.8
    elif sig["blue_body"] > 0.10 or sig["blue_roof"] > 0.15:
        scores["car"]  += 0.5  # Actually favor car slightly
    elif sig["blue_body"] > 0.05 or sig["blue_roof"] > 0.08:
        scores["car"]  += 0.5
    if (sig["blue_body"] > 0.10 or sig["blue_roof"] > 0.10) and sig["white_body"] > 0.22:
        scores["car"]  += 2.0  # Boost car for blue car with white walls
    if sig["green_body"] > 0.30:
        scores["military vehicle"] += 10.0
    elif sig["green_body"] > 0.20:
        scores["military vehicle"] += 6.0
    elif sig["green_body"] > 0.12:
        scores["military vehicle"] += 3.0
    elif sig["green_body"] > 0.06:
        scores["military vehicle"] += 1.0
    if sig["white_body"] > 0.35 or sig["white_full"] > 0.40:
        scores["military vehicle"] *= 0.2
    if sig["yellow_body"] > 0.15:
        scores["ladder truck fire fighter"] += 15.0  # strong - yellow is ladder truck signature
        scores["van"] *= 0.5  # Suppress van when strong yellow present
    elif sig["yellow_body"] > 0.10:
        scores["ladder truck fire fighter"] += 10.0  # Strong yellow indicator
        scores["van"] *= 0.6
    elif sig["yellow_body"] > 0.08:
        scores["ladder truck fire fighter"] += 6.0
        scores["van"] *= 0.7
    elif sig["yellow_body"] > 0.05:
        scores["ladder truck fire fighter"] += 3.5
    elif sig["yellow_body"] > 0.03:
        scores["ladder truck fire fighter"] += 1.5
    if sig["orange_body"] > 0.08:
        scores["ladder truck fire fighter"] += 12.0  # Strong orange indicator
        scores["van"] *= 0.5
    elif sig["orange_body"] > 0.05:
        scores["ladder truck fire fighter"] += 8.0
        scores["van"] *= 0.6
    elif sig["orange_body"] > 0.03:
        scores["ladder truck fire fighter"] += 5.0
        scores["van"] *= 0.75
    elif sig["orange_body"] > 0.01:
        scores["ladder truck fire fighter"] += 2.0
    if sig["yellow_body"] > 0.20 and sig["red_body"] < 0.06:
        scores["van"] += 12.0
        scores["motorcycle"] *= 0.45
        scores["ladder truck fire fighter"] *= 0.30
    ar = sig["aspect_ratio"]          # image width / height
    plate_area_ratio = shape["relative_plate_area"]
    img_area = shape["image_area_px"]
    if ar < 0.80:
        scores["motorcycle"] += 7.0
    elif ar < 0.95:
        scores["motorcycle"] += 4.5
    elif ar < 1.15:
        scores["motorcycle"] += 2.5
    if plate_area_ratio < 0.005:
        scores["motorcycle"] += 4.0
        scores["car"]        += 1.0
    elif plate_area_ratio < 0.0065:
        scores["motorcycle"] += 2.0
        scores["car"]        += 1.5
    elif plate_area_ratio < 0.015:
        scores["car"]        += 1.5
        scores["motorcycle"] += 0.5
    elif plate_area_ratio < 0.025:
        scores["car"]        += 2.0
        scores["van"]        += 0.5
    elif plate_area_ratio > 0.035:
        scores["van"]        += 2.0
        scores["ladder truck fire fighter"] += 2.0
        scores["motorcycle"] *= 0.3  # Large plates rule out motorcycles
    if ar > 1.40 and sig["white_body"] > 0.40:
        scores["van"] += 6.0
    elif ar > 1.35 and sig["white_body"] > 0.38:
        scores["van"] += 5.0
    elif ar > 1.25 and sig["white_body"] > 0.32:
        scores["van"] += 3.0
    if (
        1.25 < ar < 1.75 and
        sig["black_body"] > 0.35 and
        sig["white_body"] < 0.08 and
        sig["red_body"] < 0.04 and
        sig["yellow_body"] < 0.03 and
        sig["orange_body"] < 0.02
    ):
        scores["van"] += 5.0
        scores["car"] *= 0.65
    if looks_like_ambulance_context(image_bgr):
        scores["ambulance"] += 18.0
        scores["van"] += 4.0
        scores["car"] *= 0.35
        scores["ladder truck fire fighter"] *= 0.35
    if looks_like_taxi_context(image_bgr):
        scores["taxi"] += 24.0
        scores["car"] += 2.0
        scores["ladder truck fire fighter"] *= 0.25
        scores["van"] *= 0.45
        scores["motorcycle"] *= 0.35
    if looks_like_police_context(image_bgr):
        scores["police"] += 28.0
        scores["car"] += 2.0
        scores["van"] *= 0.35
        scores["taxi"] *= 0.30
        scores["ambulance"] *= 0.25
        scores["ladder truck fire fighter"] *= 0.20
        scores["motorcycle"] *= 0.25
    if looks_like_bus_context(image_bgr):
        scores["bus"] += 34.0
        scores["truck"] *= 0.25
        scores["van"] *= 0.30
        scores["car"] *= 0.25
        scores["motorcycle"] *= 0.12
        scores["ladder truck fire fighter"] *= 0.12
        scores["police"] *= 0.20
        scores["ambulance"] *= 0.20
    if looks_like_truck_context(image_bgr):
        scores["truck"] += 30.0
        scores["van"] *= 0.35
        scores["car"] *= 0.45
        scores["motorcycle"] *= 0.20
        scores["ladder truck fire fighter"] *= 0.15
        scores["police"] *= 0.20
        scores["ambulance"] *= 0.20
    if ar > 1.5 and sig["red_body"] > 0.18:
        scores["ladder truck fire fighter"] += 4.0
    elif ar > 1.4 and sig["red_body"] > 0.15:
        scores["ladder truck fire fighter"] += 3.0
    if ar > 1.7 and img_area > 600_000:
        scores["motorcycle"] *= 0.3      # Wide + large = not motorcycle
    if plate_area_ratio > 0.025:
        scores["motorcycle"] *= 0.4      # Large plate = not motorcycle
    if sig["red_body"] < 0.06 and sig["red_full"] < 0.06:
        scores["ladder truck fire fighter"] *= 0.15  # Not red enough
    if looks_like_red_passenger_car(image_bgr):
        scores["car"] += 7.0
        scores["ladder truck fire fighter"] *= 0.30
    if (sig["red_body"] > 0.16 or sig["orange_body"] > 0.03) and ar > 0.92:
        scores["ladder truck fire fighter"] += 5.0
        scores["motorcycle"] *= 0.55
    if plate_type == "taxi_white_background":
        scores["military vehicle"] *= 0.05
    if sig["white_body"] > 0.40:
        scores["military vehicle"] *= 0.25
    if sig["yellow_body"] > 0.20 and sig["red_body"] < 0.06:
        scores["motorcycle"] *= 0.60
        scores["van"] = max(scores["van"], scores["motorcycle"] + 2.0)
    for vtype in scores:
        scores[vtype] = max(0.1, scores[vtype])
    max_score = max(scores.values())
    if max_score > 30:
        for vtype in scores:
            scores[vtype] = 5 + np.log1p(scores[vtype]) * 5
    best = max(scores, key=scores.__getitem__)
    return best, scores
