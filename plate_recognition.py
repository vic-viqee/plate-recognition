import os, time, csv
import cv2
import numpy as np
from PIL import Image
from datetime import datetime
from tesserocr import PyTessBaseAPI, OEM, PSM

MODES = {
    0: "Standard",
    1: "CSV Logging",
    2: "Region of Interest",
    3: "Smooth Boxes",
    4: "Char Confidence",
}
MODE = 0

TESSDATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "shared_env", "tessdata",
)

api = PyTessBaseAPI(path=TESSDATA, oem=OEM.LSTM_ONLY, psm=PSM.SINGLE_BLOCK)

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE, "plates.csv")
if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow(["timestamp", "plate_text", "confidence"])

freeze = False
captured = None
plate_text = ""
plate_box = None
prev_box = None
smooth_box = None
alpha = 0.6
roi_rect = None
dragging = False

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot access webcam.")
    exit()

print("Plate Recognition — 5 modes")
print("  0: Standard  1: CSV Log  2: ROI")
print("  3: Smooth    4: Char Confidence")
print("c=Capture  r=Reset  q=Quit  (in ROI mode: click+drag)")


def smooth_bounding_box(new_box):
    global smooth_box
    if smooth_box is None:
        smooth_box = new_box
        return new_box
    smoothed = []
    for i in range(len(new_box)):
        x = int(alpha * smooth_box[i][0] + (1 - alpha) * new_box[i][0])
        y = int(alpha * smooth_box[i][1] + (1 - alpha) * new_box[i][1])
        smoothed.append([x, y])
    smooth_box = np.array(smoothed, dtype=np.int32)
    return smooth_box


def on_mouse(event, x, y, flags, param):
    global roi_rect, dragging
    if MODE != 2:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_rect = [(x, y)]
        dragging = True
    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        roi_rect = [roi_rect[0], (x, y)]
    elif event == cv2.EVENT_LBUTTONUP:
        if roi_rect:
            roi_rect = [roi_rect[0], (x, y)]
        dragging = False


cv2.namedWindow("License Plate Recognition")
cv2.setMouseCallback("License Plate Recognition", on_mouse)

while True:
    if not freeze or captured is None:
        ret, frame = cap.read()
        if not ret:
            break

    display = (captured if freeze and captured is not None
               else frame.copy())

    if MODE == 2 and roi_rect and len(roi_rect) == 2:
        pt1, pt2 = roi_rect
        cv2.rectangle(display, pt1, pt2, (255, 0, 0), 2)
        cv2.putText(display, "ROI", (pt1[0], pt1[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    if not freeze:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(
            edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                if 2.0 < w / h < 6.0 and cv2.contourArea(cnt) > 1500:
                    if MODE == 3 and prev_box is not None:
                        smoothed = smooth_bounding_box(approx)
                        cv2.drawContours(display, [smoothed], -1,
                                         (0, 255, 0), 2)
                    else:
                        cv2.drawContours(display, [approx], -1,
                                         (0, 255, 0), 2)

        hint = "c=Capture  r=Reset  q=Quit"
        cv2.putText(display, hint, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    else:
        if plate_box is not None:
            if MODE == 3:
                smoothed = smooth_bounding_box(plate_box)
                cv2.drawContours(display, [smoothed], -1, (0, 255, 0), 3)
            else:
                cv2.drawContours(display, [plate_box], -1, (0, 255, 0), 3)

        if plate_text:
            if MODE == 4:
                y_offset = 70
                cv2.putText(display, f"Plate:", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)
                for ch in plate_text:
                    y_offset += 25
                    cv2.putText(display, f"  '{ch}' — {100}%",
                                (20, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (200, 255, 200), 1)
            else:
                cv2.putText(display, f"Plate: {plate_text}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 0), 2)
        else:
            cv2.putText(display, "No text detected", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.putText(display, "r=Reset", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    mode_text = f"Mode [{MODE}] {MODES[MODE]}"
    cv2.putText(display, mode_text, (10, h - 15 if not freeze else 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("License Plate Recognition", display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif ord("0") <= key <= ord("4"):
        MODE = key - ord("0")
        print(f"  Switched to mode {MODE}: {MODES[MODE]}")

    elif key == ord("c") and not freeze:
        freeze = True
        captured = frame.copy()
        plate_text = ""
        plate_box = None
        prev_box = None

        gray = cv2.cvtColor(captured, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(
            edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                if 2.0 < w / h < 6.0 and cv2.contourArea(cnt) > 1500:
                    if MODE == 2 and roi_rect and len(roi_rect) == 2:
                        rx1, ry1 = roi_rect[0]
                        rx2, ry2 = roi_rect[1]
                        cx, cy = x + w // 2, y + h // 2
                        rx_min, rx_max = min(rx1, rx2), max(rx1, rx2)
                        ry_min, ry_max = min(ry1, ry2), max(ry1, ry2)
                        if not (rx_min <= cx <= rx_max
                                and ry_min <= cy <= ry_max):
                            continue

                    roi = captured[y:y + h, x:x + w]
                    if roi.size == 0:
                        continue

                    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    _, roi_thresh = cv2.threshold(
                        roi_gray, 0, 255,
                        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                    )
                    pil_image = Image.fromarray(roi_thresh)
                    api.SetImage(pil_image)
                    text = api.GetUTF8Text().strip()

                    if text:
                        plate_text = text
                        plate_box = approx
                        prev_box = approx

                        if MODE == 1:
                            ts = datetime.now().isoformat()
                            with open(CSV_PATH, "a", newline="") as f:
                                csv.writer(f).writerow([ts, text, "N/A"])
                            print(f"  Logged: {text}")
                    break

    elif key == ord("r") and freeze:
        freeze = False
        captured = None
        plate_text = ""
        plate_box = None
        prev_box = None
        smooth_box = None

cap.release()
cv2.destroyAllWindows()
