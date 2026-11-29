# Malaysian Licence Plate Recognition (LPR + SIS)

A desktop application that takes a photo of a Malaysian vehicle and:

1. **finds the licence plate** and works out **what kind of vehicle** it is (LPR)
2. works out **what kind of plate** it is, **reads the characters** and finds the **state** the plate was registered in (SIS)

Built with classical image processing (OpenCV) and Tesseract OCR, with a Tkinter GUI. Group assignment for the Image Processing and Pattern Recognition (IPPR) module at Asia Pacific University (APU), Malaysia.

## Features

**LPR: Licence Plate Recognition and vehicle type detection**

Detects the plate region and classifies the vehicle into one of 10 types:

| | | | | |
|---|---|---|---|---|
| Car | Taxi | Police car | Bus | Truck |
| Van | Ambulance | Motorcycle | Fire ladder truck | Military vehicle |

**SIS: State Identification System**

- Classifies the plate into one of 5 types:
  - Standard (black background)
  - Taxi (white background)
  - Diplomatic (red background)
  - Military (starts with Z)
  - Two-row plates
- Reads the plate characters with Tesseract OCR. Each plate is tried with several preprocessing variants and page-segmentation modes, and the best candidate is chosen by scoring it against Malaysian plate patterns.
- Maps the plate prefix to its Malaysian state (for example `B` → Selangor, `J` → Johor).

**Image processing techniques used**

- Grayscale conversion and CLAHE contrast enhancement
- Gaussian blur and unsharp-mask sharpening
- Otsu and adaptive thresholding
- Morphological operations (opening and closing)
- Canny edge detection, contour detection and aspect-ratio filtering for plate candidates
- Colour analysis (HSV) for background-colour plate types
- Auto-inversion for dark plates and border padding for better OCR

**Results**

Each result can be saved: the cropped plate image goes to `data/extracted_plates/`, and the details go to `data/vehicle_data.json` (vehicle type, plate type, characters, formatted plate and state).

## Project structure

```
malaysia_license_plate_recognition_proj/
├── main.py          # entry point: run this
├── GUI.py           # Tkinter interface for LPR and SIS
├── lpr_core.py      # plate detection and vehicle type classification
├── sis_core.py      # plate type, OCR and state identification
├── storage.py       # saves results to the JSON file
├── images_to_test/  # 20 sample vehicle photos (2 per vehicle type)
└── data/
    ├── vehicle_data.json    # saved results
    └── extracted_plates/    # saved plate crops
```

## Requirements

- Python 3.12
- [Tesseract OCR 5](https://github.com/UB-Mannheim/tesseract/wiki) installed on the computer
- Python packages: `opencv-python`, `numpy`, `pillow`, `pytesseract`

The program finds Tesseract automatically if it's on your `PATH` or installed in `C:\Program Files\Tesseract-OCR\`. Otherwise, set the `TESSERACT_CMD` environment variable to the full path of `tesseract.exe`.

## How to run (Windows)

```powershell
git clone https://github.com/mhasanain19/malaysia_license_plate_recognition_proj.git
cd malaysia_license_plate_recognition_proj

# create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# install the packages
pip install opencv-python numpy pillow pytesseract

# start the app
python -u main.py
```

**Using the app:**
1. Pick a vehicle photo from the list on the left (the photos come from `images_to_test/`).
2. Click **RUN LPR + SIS** to detect the plate, the vehicle type, the plate type, the characters and the state.
3. Click **SAVE** to store the result in `data/vehicle_data.json`, or **RESET** to clear the screen.

To test your own photos, put them in `images_to_test/`.

## Team and contributions

| Member | LPR: vehicle type detection | SIS: plate type |
|---|---|---|
| Mohammed Ashraf | Military vehicle, motorcycle | Military plates (starting with Z) |
| Abdelrahman Ashraf | Car (general), ambulance | Diplomatic plates (red background) |
| Mohanad | Van, taxi | Taxi plates (white background) |
| Osama | Truck, police car | Two-row plates |
| Wesam | Bus, fire ladder truck | Standard plates (black background) |
