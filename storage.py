import os
import json
import cv2  # type: ignore

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(PROJECT_ROOT, "data")
PLATE_FOLDER = os.path.join(DATA_FOLDER, "extracted_plates")
JSON_PATH = os.path.join(DATA_FOLDER, "vehicle_data.json")


def project_path(*parts):
    """Return an absolute path inside this project folder."""
    return os.path.join(PROJECT_ROOT, *parts)


def display_path(path):
    """Store paths relative to the project when possible."""
    abs_path = os.path.abspath(path)

    try:
        rel_path = os.path.relpath(abs_path, PROJECT_ROOT)
    except ValueError:
        return path.replace("\\", "/")

    if rel_path.startswith(".."):
        return path.replace("\\", "/")

    return rel_path.replace("\\", "/")


def resolve_project_path(path):
    """Resolve saved project-relative paths after the folder is moved."""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


def setup_folders():
    os.makedirs(DATA_FOLDER, exist_ok=True)
    os.makedirs(PLATE_FOLDER, exist_ok=True)

    if not os.path.exists(JSON_PATH):
        with open(JSON_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, indent=4)


def load_vehicle_data():
    setup_folders()

    if not os.path.exists(JSON_PATH) or os.path.getsize(JSON_PATH) == 0:
        save_vehicle_data([])
        return []

    try:
        with open(JSON_PATH, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        save_vehicle_data([])
        return []

    if not isinstance(data, list):
        save_vehicle_data([])
        return []

    return data


def save_vehicle_data(data):
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def generate_vehicle_id():
    data = load_vehicle_data()
    return f"V{len(data)+1:03d}"


def stored_source_image_path(source_image_path):
    """Store project-relative source image paths when possible."""
    return display_path(source_image_path)


def save_trusted_record(source_image_path, plate_image, vehicle_type):
    setup_folders()

    vehicle_id = generate_vehicle_id()

    plate_path = os.path.join(PLATE_FOLDER, f"{vehicle_id}_plate.jpg")

    cv2.imwrite(plate_path, plate_image)

    record = {
        "v_num": vehicle_id,
        "v_image": stored_source_image_path(source_image_path),
        "v_plate_image": display_path(plate_path),
        "v_type": vehicle_type,
        "v_plate_type": "",
        "v_extracted_char": "",
        "v_plate_segment": "",
        "v_plate_state": ""
    }

    data = load_vehicle_data()
    data.append(record)
    save_vehicle_data(data)

    return record


# =============================================================================
# SIS STORAGE FUNCTIONS
# =============================================================================

def load_all_plates_for_sis():
    """
    Read vehicle_data.json and return a list of all records that have a
    v_plate_image path saved (i.e. LPR has already processed them).

    Returns:
        List of vehicle records (dicts). Each dict has at minimum:
        v_num, v_image, v_plate_image, v_type,
        v_plate_type, v_extracted_char, v_plate_segment, v_plate_state
    """
    data = load_vehicle_data()
    # Only return records that have a plate image saved
    plates = [record for record in data if record.get("v_plate_image", "").strip()]
    return plates


def update_sis_record(vehicle_num, plate_type, extracted_char, plate_segment, plate_state):
    """
    Find the record with v_num == vehicle_num in vehicle_data.json and
    update its four SIS fields, then save the file.

    Args:
        vehicle_num:     e.g. "V001"
        plate_type:      e.g. "standard_black_background"
        extracted_char:  e.g. "WVL713"
        plate_segment:   e.g. "WVL 713"
        plate_state:     e.g. "Kuala Lumpur"
    """
    data = load_vehicle_data()
    updated = False

    for record in data:
        if record.get("v_num") == vehicle_num:
            record["v_plate_type"]     = plate_type
            record["v_extracted_char"] = extracted_char
            record["v_plate_segment"]  = plate_segment
            record["v_plate_state"]    = plate_state
            updated = True
            break

    if updated:
        save_vehicle_data(data)

    return updated
