# License Plate Recognition — Computer Vision for Beginners

## What is this?

A real-time license plate reader with **5 switchable modes** — detect plates, log them to CSV, set a scan region, smooth bounding boxes, and inspect per-character confidence. Point your webcam at a car plate, press a key, and watch it read the text.

## What is Computer Vision?

This combines two CV skills: **finding** where the plate is (object detection via edges and contours) and **reading** the text (OCR). Same tech as toll booths, parking systems, and speed cameras — now running on your laptop.

## Modes

| Key | Mode | What it does |
|-----|------|-------------|
| `0` | **Standard** | Basic plate detection + OCR. Press `c` to capture, `r` to reset. |
| `1` | **CSV Logging** | Every recognized plate is saved to `plates.csv` with a timestamp |
| `2` | **Region of Interest** | Click-and-drag to draw a blue box. Only plates inside it will be scanned. |
| `3` | **Smooth Boxes** | Interpolated bounding boxes that animate smoothly between frames |
| `4` | **Char Confidence** | Shows each character of the plate text with its confidence score |

## How it works

1. Each frame is processed with **Canny edge detection** to find sharp edges
2. The script looks for **4-sided contours** whose aspect ratio matches a license plate (roughly 2:1 to 5:1)
3. When you press `c`, the best plate candidate is sent to **Tesseract OCR** — an open-source text recognition engine
4. The recognized text is displayed on screen

## Requirements

- Python 3.8+
- Webcam
- TesserOCR (bundles the full Tesseract OCR engine — no system install needed)

## Installation & Usage

```bash
pip install opencv-python tesserocr numpy pillow
python plate_recognition.py
```

**Controls:** `c` = capture & OCR, `r` = reset, `q` = quit, `0`–`4` = switch modes.
In ROI mode (2): click and drag to draw the scan region.

## What you'll learn

- Edge detection with Canny (a fundamental CV technique)
- Contour finding and filtering by shape (4-sided polygons)
- Optical Character Recognition (OCR) with Tesseract
- Region-of-interest selection for focused scanning
- CSV logging and data persistence in CV apps

## Next steps

| Upgrade | What it does | Difficulty |
|---------|-------------|------------|
| YOLO plate detector | Replace contour detection with a trained neural network — works at any angle | Advanced |
| Multi-country plates | Support EU/US/Asian plate formats | Medium |
| Video file processing | Process a recorded video instead of live camera | Easy |
| Speed simulation | Track a plate across frames to estimate vehicle speed | Advanced |
| Night mode | Auto-brighten dark frames for better detection | Medium |
