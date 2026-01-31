from ultralytics import YOLO
import cv2
import time
import datetime
import os
from collections import Counter, deque

from gate_control import GateController, load_authorized_plates
from plate_logger import PlateLogger
from plate_stabilizer import PlateStabilizer
import json

# =========================
# CONFIG
# =========================

# Paths to your models
CAR_PLATE_MODEL_PATH = r"./models/weights/best.pt"
CHAR_MODEL_PATH      = r"./models/weights/best_char.pt"

# Default test video
VIDEO_SOURCE = r"./testvideos/ParkingCarVid.mp4"

# Output folder
OUTPUT_DIR = "output"

SAVE_ANNOTATED_VIDEO = False    # <-- IMPORTANT: don't write MP4s 24/7 
SHOW_WINDOW = True              # set False if running headless
LOG_DIR = "logs"

# Detection thresholds
CAR_PLATE_CONF = 0.6
CHAR_CONF      = 0.4

# car + plate model
classnames = ["car", "plate"]

# character model class names
charclassnames = [
    '0',      # 0 -> zero
    '9',      # 1 -> nine
    'Be',      # 2 -> ب
    'De',      # 3 -> د
    'Ein',    # 4 -> ع
    'Zhe',     # 5 -> ژ
    'Jim',      # 6 -> ج
    'Ghe',     # 7 -> ق
    'He',      # 8 -> ه
    'Le',      # 9 -> ل
    'Mim',      # 10 -> م
    '1',      # 11 -> digit 1
    'malul',  # 12 -> معلول
    'Ne',      # 13 -> ن
    'Se',      # 14 -> س
    'Sad',    # 15 -> ص
    'Te',      # 16 -> ت
    'Ta',     # 17 -> ط
    'Ve',      # 18 -> و
    'Ye',      # 19 -> ی
    '2',      # 20 -> digit 2
    '3',      # 21 -> digit 3
    '4',      # 22 -> digit 4
    '5',      # 23 -> digit 5
    '6',      # 24 -> digit 6
    '7',      # 25 -> digit 7
    '8',      # 26 -> digit 8
]

DIGIT_TOKENS  = set(['0','1','2','3','4','5','6','7','8','9'])
LETTER_TOKENS = set(ch for ch in charclassnames if ch not in DIGIT_TOKENS)

# Minimum plate size to bother running OCR on
MIN_PLATE_H = 20
MIN_PLATE_W = 60

PLATE_RELOAD_INTERVAL = 30  # seconds
last_plate_reload = 0

# =========================
# HELPER FUNCTIONS
# =========================

def ensure_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def draw_label(img, text, x1, y1):
    """
    Draw a filled rectangle and put text on top.
    """
    font = cv2.FONT_HERSHEY_TRIPLEX
    font_scale = 0.7
    thickness = 1

    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    y1 = max(20, y1)
    x1 = max(20, x1)

    cv2.rectangle(img, (x1 - 5, y1 - th - 8),
                  (x1 + tw + 5, y1), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (x1, y1 - 5), font, font_scale,
                (10, 220, 255), thickness, lineType=cv2.LINE_AA)


def run_char_detector(char_model, plate_img):
    """
    Run character model on a cropped plate image and return:
      tokens: ['7', '1', 'g', '2', '2', '5', '2', '0']
      text:   '71g22520'
    """
    results = char_model(plate_img, conf=CHAR_CONF, verbose=False)
    if len(results) == 0:
        return [], ""

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return [], ""

    chars = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_idx = int(box.cls[0])
        conf = float(box.conf[0])

        if conf < CHAR_CONF:
            continue

        x_center = (x1 + x2) / 2.0

        if 0 <= cls_idx < len(charclassnames):
            ch = charclassnames[cls_idx]
        else:
            ch = "?"  # should not happen

        chars.append((x_center, ch))

    if not chars:
        return [], ""

    chars = sorted(chars, key=lambda c: c[0])
    tokens = [ch for _, ch in chars]
    text = "".join(tokens)
    return tokens, text


def open_video_capture():
    """
    Simple interactive chooser: default video, webcam, or custom path.
    Returns (cap, is_camera, description).
    """
    print("\nSelect input source:")
    print(f"  [1] Default video file: {VIDEO_SOURCE}")
    print("  [2] Webcam (index 0)")
    print("  [3] Custom video file path")
    print("  [4] IP camera (RTSP/HTTP)")

    choice = input("Enter 1 / 2 / 3 / 4 (default 1): ").strip()

    if choice == "2":
        cap = cv2.VideoCapture(0)
        is_camera = True
        desc = "camera 0"

    elif choice == "3":
        path = input("Enter full video path: ").strip()
        cap = cv2.VideoCapture(path)
        is_camera = False
        desc = path
    
    elif choice == "4":
        url = input("Enter IP camera URL (RTSP/HTTP): ").strip()
        cap = cv2.VideoCapture(url)
        # reduce buffering a bit for RTSP (may or may not be useful)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        is_camera = False
        desc = url

    else:
        cap = cv2.VideoCapture(VIDEO_SOURCE)
        is_camera = False
        desc = VIDEO_SOURCE

    if not cap.isOpened():
        print("Could not open source:", desc)
        return None, False, desc

    print("Opened source:", desc)
    return cap, is_camera, desc


def load_runtime_config(path="config.json"):
    # safe defaults if config.json missing
    cfg = {
        "source": {"type": "video", "path": VIDEO_SOURCE},
        "ui": {"show_window": SHOW_WINDOW},
        "video": {"save_annonated": SAVE_ANNOTATED_VIDEO},
    }
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        
        # shallow merge
        cfg.update(user_cfg)
        cfg["source"] = {**cfg.get("source", {}), **user_cfg.get("source", {})}
        cfg["ui"] = {**cfg.get("ui", {}), **user_cfg.get("ui", {})}
        cfg["video"] = {**cfg.get("video", {}), **user_cfg.get("video", {})}
    
    return cfg


def open_capture_from_config(cfg):
    src = cfg.get("source", {}) or {}
    stype = (src.get("type") or "video").lower()

    if stype == "webcam":
        idx = int(src.get("index", 0))
        cap = cv2.VideoCapture(idx)
        desc = f"webcam:{idx}"

    elif stype == "ip":
        url = src.get("url", "").strip()
        cap = cv2.VideoCapture(url)
        # reduce buffering a bit for RTSP (best-effort)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        desc = url
    
    elif stype == "video":
        path = src.get("path", VIDEO_SOURCE)
        cap = cv2.VideoCapture(path)
        desc = path

    else:
        raise ValueError(f"Unknown source. type='{stype}' in config.json")
    
    if not cap.isOpened():
        return None, desc
    
    return cap, desc

# =========================
# MAIN
# =========================

def main():
    ensure_output_dir()

    print("Loading car+plate model:", CAR_PLATE_MODEL_PATH)
    car_plate_model = YOLO(CAR_PLATE_MODEL_PATH)

    print("Loading character model:", CHAR_MODEL_PATH)
    char_model = YOLO(CHAR_MODEL_PATH)
    #print("Char model names:", char_model.model.names)

    # For Log in Json
    logger = PlateLogger(log_dir="logs")
    last_plate_reload = time.time()

    # choose camera or video
    cfg = load_runtime_config("config.json")
    global SHOW_WINDOW, SAVE_ANNOTATED_VIDEO
    SHOW_WINDOW = bool(cfg.get("ui", {}).get("show_window", SHOW_WINDOW))
    SAVE_ANNOTATED_VIDEO = bool(cfg.get("video", {}).get("save_annotated", SAVE_ANNOTATED_VIDEO))
    cap, src_desc = open_capture_from_config(cfg)
    if cap is None:
        print("Could not open source:", src_desc)
        return
    print("Opened source:", src_desc)

    # output video writer
    out_writer = None
    out_video_path = None
    if SAVE_ANNOTATED_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        out_video_path = os.path.join(OUTPUT_DIR, f"output_{timestamp}.mp4")
        out_writer = cv2.VideoWriter(out_video_path, fourcc, fps, (w, h))

        print("Writing annotated video to:", out_video_path)
    else:
        print("Video saving disabled (SAVE_ANNONATED_VIDEO=False).")

    # --- temporal memory / smoothing ---
    STICKY_FRAMES = 5
    last_plate_bbox = None  # (x1, y1, x2, y2)
    last_plate_text = ""
    frames_since_seen = 0

    HISTORY_LEN = 30
    MIN_TOKENS = 6
    MAX_TOKENS = 8

    history_tokens = deque(maxlen=HISTORY_LEN)
    locked_letter = None  # once we trust middle letter, keep it

    # --- gate controller setup ---
    authorized_plates = load_authorized_plates()

    gate = GateController(
        authorized_plates=authorized_plates,
        on_open=lambda plate: logger.add_plate(plate, event="gate_open")
    )
    
    now = time.time()
    if now - last_plate_reload > PLATE_RELOAD_INTERVAL:
        gate.authorized_plates = load_authorized_plates()
        last_plate_reload = now

    while True:
        success, frame = cap.read()
        if not success:
            break

        start_t = time.time()

        # 1) detect cars and plates
        results = car_plate_model(frame, conf=CAR_PLATE_CONF, verbose=False)
        if len(results) == 0:
            cv2.imshow("detection", frame)
            if out_writer is not None:
                out_writer.write(frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        boxes = results[0].boxes
        plates_to_process = []

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            conf = float(box.conf[0])
            cls_idx = int(box.cls[0])

            color = (255, 0, 0) if cls_idx == 0 else (0, 0, 255)  # car / plate
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = classnames[cls_idx] if 0 <= cls_idx < len(classnames) else f"id{cls_idx}"
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (max(0, x1), max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                        lineType=cv2.LINE_AA)

            if label == "plate":
                plates_to_process.append((x1, y1, x2, y2))

        current_plate_bbox = None
        current_plate_text = ""

        if plates_to_process:
            current_plate_bbox = max(
                plates_to_process,
                key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
            )
            px1, py1, px2, py2 = current_plate_bbox

            plate_h = py2 - py1
            plate_w = px2 - px1

            if plate_h >= MIN_PLATE_H and plate_w >= MIN_PLATE_W:
                plate_crop = frame[py1:py2, px1:px2].copy()
                tokens = []
                current_plate_text = ""
                if plate_crop.size != 0:
                    tokens, current_plate_text = run_char_detector(char_model, plate_crop)

                if tokens and len(tokens) >= MIN_TOKENS:
                    if len(tokens) > 2 and tokens[2] in LETTER_TOKENS:
                        clipped = tokens[:MAX_TOKENS]
                        history_tokens.append(clipped)

        # update short-term memory for bbox
        if current_plate_bbox is not None:
            last_plate_bbox = current_plate_bbox
            last_plate_text = current_plate_text or last_plate_text
            frames_since_seen = 0
        else:
            frames_since_seen += 1

        # reset history if plate disappeared for a while
        if frames_since_seen > STICKY_FRAMES:
            history_tokens.clear()
            locked_letter = None

        # build stable plate from history
        stable_tokens = []
        if history_tokens:
            len_counts = Counter(len(toks) for toks in history_tokens)
            target_len = max(len_counts.items(), key=lambda kv: kv[1])[0]
            filtered = [toks for toks in history_tokens if len(toks) == target_len]

            for pos in range(target_len):
                counter = Counter()
                for toks in filtered:
                    counter[toks[pos]] += 1
                tok, _ = counter.most_common(1)[0]

                if pos == 2:
                    if locked_letter is None and tok in LETTER_TOKENS:
                        locked_letter = tok
                    elif locked_letter is not None:
                        tok = locked_letter
                stable_tokens.append(tok)

        stable_text = "".join(stable_tokens)

        # choose what to display
        if stable_text:
            display_text = stable_text
        elif current_plate_text:
            display_text = current_plate_text
        else:
            display_text = last_plate_text

        # gate logic: one clean line
        gate.update(display_text)

        # draw from memory (sticky effect)
        if last_plate_bbox is not None and frames_since_seen <= STICKY_FRAMES:
            px1, py1, px2, py2 = last_plate_bbox
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
            if display_text:
                draw_label(frame, "Plate:" + display_text, px1, py1)

        # FPS info
        dt = time.time() - start_t
        fps_txt = f"FPS: {1.0 / dt:.1f}" if dt > 0 else "FPS: ?"
        cv2.putText(frame, fps_txt, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


        if SHOW_WINDOW:
            cv2.imshow("detection", frame)
        
        if out_writer is not None:
            out_writer.write(frame)

        if SHOW_WINDOW and (cv2.waitKey(1) & 0xFF == ord("q")):
            break

    cap.release()
    if out_writer is not None:
        out_writer.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    logger.close()
    print("Finished.")
    if out_video_path:
        print("Output saved to:", out_video_path)


if __name__ == "__main__":
    main()
