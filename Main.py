import cv2
import numpy as np
import time
from datetime import datetime
from ultralytics import YOLO

# ── Config ──────────────────────────────────────────────────────────────────
WEBCAM_INDEX   = 1             # Iriun Webcam index
CAPTURE_EVERY  = 5        # seconds between each detection snapshot
YOLO_MODEL     = "yolov8n.pt"
CONF_THRESHOLD = 0.35     # lowered slightly so partially visible vehicles count

# Vehicle scoring weights
VEHICLE_WEIGHTS = {
    "car":        2,
    "motorcycle": 1,
    "bus":        3,
    "truck":      3,
}

# ── Emergency color thresholds (HSV) ────────────────────────────────────────
# Red in HSV wraps around 0° and 180°, so we need two ranges
RED_LOWER1  = np.array([  0, 120,  80], dtype=np.uint8)
RED_UPPER1  = np.array([ 10, 255, 255], dtype=np.uint8)
RED_LOWER2  = np.array([160, 120,  80], dtype=np.uint8)
RED_UPPER2  = np.array([180, 255, 255], dtype=np.uint8)

# Blue (police / ambulance beacons)
BLUE_LOWER  = np.array([100, 130,  80], dtype=np.uint8)
BLUE_UPPER  = np.array([135, 255, 255], dtype=np.uint8)

# What fraction of the crop must be red/blue to call it an emergency vehicle
EMERGENCY_COLOR_RATIO = 0.18   # 18% — tunable

# Terminal colour codes
C_RESET  = "\033[0m"
C_BOLD   = "\033[1m"
C_RED    = "\033[91m"
C_GREEN  = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN   = "\033[96m"
C_DIM    = "\033[2m"
C_MAGENTA= "\033[95m"

# ── Load YOLO ────────────────────────────────────────────────────────────────
print(f"{C_CYAN}[YOLO]{C_RESET} Loading {YOLO_MODEL} …")
model = YOLO(YOLO_MODEL)
print(f"{C_GREEN}[YOLO]{C_RESET} Model ready.\n")

# ── Open webcam ──────────────────────────────────────────────────────────────
print(f"{C_CYAN}[CAM]{C_RESET}  Opening Iriun Webcam (index {WEBCAM_INDEX}) …")
cap = cv2.VideoCapture(WEBCAM_INDEX)

if not cap.isOpened():
    print(f"{C_RED}[ERROR]{C_RESET} Could not open webcam index {WEBCAM_INDEX}.")
    print("        Make sure Iriun is running on your phone AND PC, then retry.")
    exit(1)

print(f"{C_GREEN}[CAM]{C_RESET}  Webcam opened successfully.")
print(f"{C_DIM}        Detecting every {CAPTURE_EVERY}s  |  Press Q to quit{C_RESET}\n")
print("=" * 60)


# ── Emergency color check ─────────────────────────────────────────────────────
def is_emergency_vehicle(frame, x1, y1, x2, y2) -> tuple[bool, str]:
    """
    Crop the bounding box from the frame, convert to HSV,
    and check whether red or blue dominates.

    Returns (is_emergency, type_string)
    type_string is 'AMBULANCE/FIRETRUCK' or 'POLICE/AMBULANCE' or ''
    """
    # Guard: clamp to frame bounds
    h_fr, w_fr = frame.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w_fr, x2); y2 = min(h_fr, y2)
    if x2 <= x1 or y2 <= y1:
        return False, ""

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False, ""

    hsv        = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    total_px   = hsv.shape[0] * hsv.shape[1]

    # Red mask (two ranges)
    mask_r1    = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
    mask_r2    = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
    red_ratio  = (cv2.countNonZero(mask_r1) + cv2.countNonZero(mask_r2)) / total_px

    # Blue mask
    mask_b     = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
    blue_ratio = cv2.countNonZero(mask_b) / total_px

    if red_ratio >= EMERGENCY_COLOR_RATIO and blue_ratio >= EMERGENCY_COLOR_RATIO:
        return True, "POLICE/AMBULANCE"
    elif red_ratio >= EMERGENCY_COLOR_RATIO:
        return True, "AMBULANCE/FIRETRUCK"
    elif blue_ratio >= EMERGENCY_COLOR_RATIO:
        return True, "POLICE/AMBULANCE"

    return False, ""


# ── Main detection function ───────────────────────────────────────────────────
def run_detection(frame):
    """
    Run YOLO + emergency color check on frame.

    Returns:
        counts         – {car, motorcycle, bus, truck}
        score          – weighted traffic score
        emergency      – True if any emergency vehicle found
        emg_type       – type string e.g. 'AMBULANCE/FIRETRUCK'
        emg_count      – how many emergency vehicles spotted
        annotated      – frame with all boxes drawn
    """
    results    = model(frame, conf=CONF_THRESHOLD, verbose=False)
    counts     = {k: 0 for k in VEHICLE_WEIGHTS}
    score      = 0
    emergency  = False
    emg_type   = ""
    emg_count  = 0
    annotated  = frame.copy()

    for r in results:
        for box in r.boxes:
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id].lower()
            conf     = float(box.conf[0])

            # Only process vehicle classes
            if cls_name not in VEHICLE_WEIGHTS:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ── Emergency color check on this vehicle crop ────────────────
            is_emg, etype = is_emergency_vehicle(annotated, x1, y1, x2, y2)

            if is_emg:
                emergency  = True
                emg_type   = etype
                emg_count += 1
                score     += 100
                box_color  = (0, 0, 255)      # bright red box
                label      = f"⚑ {etype} ({conf:.2f})"
                # Flashing red fill on the box
                overlay = annotated.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 200), -1)
                cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)
            else:
                counts[cls_name] += 1
                score += VEHICLE_WEIGHTS[cls_name]
                box_color = {
                    "car":        (0, 200, 255),
                    "motorcycle": (0, 255, 100),
                    "bus":        (255, 120,   0),
                    "truck":      (160,   0, 255),
                }.get(cls_name, (200, 200, 200))
                label = f"{cls_name} {conf:.2f}"

            # Draw box + label
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(annotated, label,
                        (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2)

    # ── HUD overlay ──────────────────────────────────────────────────────────
    h, w = annotated.shape[:2]
    cv2.rectangle(annotated, (0, h - 60), (w, h), (0, 0, 0), -1)

    emg_txt = f"  ⚑ {emg_type}!" if emergency else ""
    hud_col = (0, 60, 220) if emergency else (0, 255, 180)
    cv2.putText(annotated, f"SCORE: {score}{emg_txt}",
                (10, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, hud_col, 2)
    cv2.putText(annotated,
                f"Car:{counts['car']}  Bike:{counts['motorcycle']}  "
                f"Bus:{counts['bus']}  Truck:{counts['truck']}  "
                f"Emergency:{emg_count}",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    return counts, score, emergency, emg_type, emg_count, annotated


# ── Terminal report ───────────────────────────────────────────────────────────
def print_report(counts, score, emergency, emg_type, emg_count, frame_num):
    ts        = datetime.now().strftime("%H:%M:%S")
    total_veh = sum(counts.values()) + emg_count

    sc_col = C_RED if score >= 20 else (C_YELLOW if score >= 10 else C_GREEN)

    print(f"\n{C_BOLD}── Frame #{frame_num}  [{ts}] {'─' * 32}{C_RESET}")
    print(f"  {'Total vehicles':25s}: {C_BOLD}{total_veh}{C_RESET}")
    print(f"  {'Cars         (score ×2)':25s}: {counts['car']}")
    print(f"  {'Motorcycles  (score ×1)':25s}: {counts['motorcycle']}")
    print(f"  {'Buses        (score ×3)':25s}: {counts['bus']}")
    print(f"  {'Trucks       (score ×3)':25s}: {counts['truck']}")

    if emergency:
        print(f"  {C_RED}{C_BOLD}{'⚑ Emergency vehicle':25s}: {emg_count}x {emg_type}  (+{emg_count * 100} pts){C_RESET}")
    else:
        print(f"  {C_DIM}{'Emergency vehicle':25s}: none detected{C_RESET}")

    print(f"  {'Traffic score':25s}: {sc_col}{C_BOLD}{score}{C_RESET}")

    if score == 0:
        label, col = "CLEAR",    C_GREEN
    elif score < 8:
        label, col = "LIGHT",    C_GREEN
    elif score < 18:
        label, col = "MODERATE", C_YELLOW
    else:
        label, col = "HEAVY",    C_RED

    if emergency:
        label = f"{label} + EMERGENCY OVERRIDE"
        col   = C_RED

    print(f"  {'Congestion':25s}: {col}{C_BOLD}{label}{C_RESET}")
    print(f"  {C_DIM}Detection method: YOLO (vehicles) + HSV color (emergency){C_RESET}")
    print(f"{'─' * 50}")


# ── Main loop ─────────────────────────────────────────────────────────────────
frame_num = 0
last_snap = time.time() - CAPTURE_EVERY   # fire immediately on first tick

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"{C_YELLOW}[WARN]{C_RESET}  Frame grab failed — retrying …")
            time.sleep(0.5)
            continue

        now = time.time()

        if now - last_snap >= CAPTURE_EVERY:
            last_snap  = now
            frame_num += 1

            counts, score, emergency, emg_type, emg_count, annotated = run_detection(frame)
            print_report(counts, score, emergency, emg_type, emg_count, frame_num)
            display = annotated

        else:
            display   = frame.copy()
            remaining = CAPTURE_EVERY - (now - last_snap)
            cv2.putText(display, f"Next scan in {remaining:.1f}s",
                        (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 200, 255), 2)

        cv2.imshow("Iriun Webcam — YOLO Vehicle Detector", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print(f"\n{C_CYAN}[INFO]{C_RESET}  Q pressed — exiting.")
            break

except KeyboardInterrupt:
    print(f"\n{C_CYAN}[INFO]{C_RESET}  Ctrl+C — exiting.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"{C_DIM}[INFO]  Camera released. Goodbye.{C_RESET}\n")