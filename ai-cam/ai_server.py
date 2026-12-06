import cv2
import requests
import numpy as np
import time
from ultralytics import YOLO

ESP32_IP = "192.168.232.208"
CAPTURE_URL = f"http://{ESP32_IP}/"
CMD_URL = f"http://{ESP32_IP}/cmd"
ROTATE_180 = True

model = YOLO("best.pt")
session = requests.Session()

AVOID_CLASSES = {"rag", "wire", "money", "big trash", "scissors", "lighter", "bottle"}
TRASH_CLASS = "trash"
STATION_CLASS = "station"

docking_mode = False
last_cmd_time = 0
last_avoid_time = 0
last_sent_cmd = "NONE"


def send_cmd(cmd_char, reason=""):
    global last_cmd_time, last_sent_cmd
    try:
        r = session.get(f"{CMD_URL}?c={cmd_char}", timeout=1)
        last_cmd_time = time.time()
        last_sent_cmd = cmd_char
        print(f"[AI] {reason} -> Gui '{cmd_char}' | ESP32: {r.text}")
    except Exception as e:
        print(f"[LOI] Khong gui duoc '{cmd_char}': {e}")


print("Phim [D]: Bat/Tat che do ve tram sac | Phim [Q]: Thoat")

while True:
    start_time = time.time()
    try:
        resp = session.get(CAPTURE_URL, timeout=2)

        dock_hdr = resp.headers.get("X-Docking")
        if dock_hdr == "1":
            docking_mode = True
        elif dock_hdr == "0":
            if docking_mode and last_sent_cmd != "X":
                print("[AI] DA TOI TRAM SAC (Cam bien sieu am) -> Robot da dung!")
            docking_mode = False

        img_arr = np.frombuffer(resp.content, dtype=np.uint8)
        frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        if ROTATE_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        h, w, _ = frame.shape
        mid_x = w // 2
        left_bound = int(w * 0.36)
        right_bound = int(w * 0.64)

        cv2.line(frame, (left_bound, 0), (left_bound, h), (100, 100, 100), 1)
        cv2.line(frame, (right_bound, 0), (right_bound, h), (100, 100, 100), 1)
        cv2.line(frame, (mid_x, 0), (mid_x, h), (60, 60, 140), 1)

        results = model(frame, conf=0.45, verbose=False)[0]

        avoid_left = False
        avoid_right = False
        best_trash = None
        best_station = None

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            area = (x2 - x1) * (y2 - y1)
            cx = (x1 + x2) // 2

            if label in AVOID_CLASSES:
                color = (0, 0, 255)
                if x1 < left_bound and x2 > right_bound:
                    avoid_left = True
                    avoid_right = True
                elif cx < mid_x:
                    avoid_left = True
                else:
                    avoid_right = True
            elif label == TRASH_CLASS:
                color = (0, 255, 0)
                if best_trash is None or area > best_trash[1]:
                    best_trash = (cx, area)
            elif label == STATION_CLASS:
                color = (255, 255, 0)
                if best_station is None or area > best_station[1]:
                    best_station = (cx, x2 - x1)
            else:
                color = (255, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        now = time.time()

        if docking_mode:
            if best_station is not None and (now - last_cmd_time >= 0.25):
                cx, box_w = best_station
                if box_w >= w * 0.70:
                    send_cmd("X", "DA TOI TRAM SAC")
                    docking_mode = False
                elif cx < left_bound:
                    send_cmd("L", "VE TRAM - NHICH TRAI")
                elif cx > right_bound:
                    send_cmd("R", "VE TRAM - NHICH PHAI")
                else:
                    send_cmd("F", "VE TRAM - DI THANG")
        else:
            if (avoid_left or avoid_right) and (now - last_avoid_time >= 2.2):
                if avoid_left and avoid_right:
                    send_cmd("H", "VAT CAN 2 BEN -> QUAY DAU 180")
                elif avoid_left:
                    send_cmd("J", "VAT CAN TRAI -> LUI NE PHAI")
                else:
                    send_cmd("K", "VAT CAN PHAI -> LUI NE TRAI")
                last_avoid_time = now
            elif not (avoid_left or avoid_right) and best_trash is not None and (now - last_cmd_time >= 0.25):
                cx, _ = best_trash
                if cx < left_bound:
                    send_cmd("L", "HUT RAC - NHICH TRAI")
                elif cx > right_bound:
                    send_cmd("R", "HUT RAC - NHICH PHAI")
                else:
                    send_cmd("F", "HUT RAC - DI THANG")

        fps = 1.0 / max(0.001, time.time() - start_time)
        mode_text = "MODE: DOCKING" if docking_mode else "MODE: CLEAN"
        cv2.putText(
            frame,
            f"{mode_text} | CMD: {last_sent_cmd} | FPS: {fps:.1f}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )

        cv2.imshow("AI Server - Robot View", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            docking_mode = not docking_mode
            send_cmd("D" if docking_mode else "d", "CHUYEN CHE DO TRAM")

        time.sleep(0.12)
    except Exception as e:
        print(f"Mat ket noi: {e}")
        time.sleep(0.5)

session.close()
cv2.destroyAllWindows()