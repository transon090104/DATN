import cv2
import requests
import numpy as np
import os
import time

ESP32_URL = "http://192.168.232.208"  # Đảm bảo có http:// và đúng endpoint ảnh tĩnh (ví dụ /capture)
SAVE_DIR = "dataset_raw"
os.makedirs(SAVE_DIR, exist_ok=True)

# Tuy chọn đảo ngược camera:
# "180"   : Xoay 180 do (lap nguoc cam)
# "v"     : Lat doc (tren <-> duoi)
# "h"     : Lat ngang (trai <-> phai, kieu guong)
# "hv"    : Lat ca ngang va doc
# "none"  : Khong dao
FLIP_MODE = "180"

def apply_flip(img, mode):
    if mode == "180":
        return cv2.rotate(img, cv2.ROTATE_180)
    elif mode == "v":
        return cv2.flip(img, 0)
    elif mode == "h":
        return cv2.flip(img, 1)
    elif mode == "hv":
        return cv2.flip(img, -1)
    return img

auto_capture = False
last_save_time = 0
img_count = len(os.listdir(SAVE_DIR))

print("Phim [SPACE]: Chup 1 anh | Phim [A]: Bat/Tat tu dong chup (1s/anh) | Phim [F]: Doi kieu dao cam | Phim [Q]: Thoat")

modes = ["none", "180", "v", "h", "hv"]

while True:
    try:
        resp = requests.get(ESP32_URL, timeout=3)
        resp.raise_for_status()
        img_arr = np.frombuffer(resp.content, dtype=np.uint8)
        frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

        if frame is not None:
            frame = apply_flip(frame, FLIP_MODE)

            display = frame.copy()
            status = "AUTO: ON" if auto_capture else "AUTO: OFF"
            cv2.putText(display, f"{status} | Flip: {FLIP_MODE} | Saved: {img_count}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("ESP32-CAM Collector", display)

            if auto_capture and (time.time() - last_save_time >= 1.0):
                filename = os.path.join(SAVE_DIR, f"img_{int(time.time())}_{img_count}.jpg")
                cv2.imwrite(filename, frame)
                img_count += 1
                last_save_time = time.time()

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if frame is not None:
                filename = os.path.join(SAVE_DIR, f"img_{int(time.time())}_{img_count}.jpg")
                cv2.imwrite(filename, frame)
                img_count += 1
        elif key == ord('a'):
            auto_capture = not auto_capture
        elif key == ord('f'):
            FLIP_MODE = modes[(modes.index(FLIP_MODE) + 1) % len(modes)]
            print(f"Da chuyen Flip mode sang: {FLIP_MODE}")
        elif key == ord('q'):
            break
    except Exception as e:
        print(f"Loi ket noi: {e}")
        time.sleep(1)

cv2.destroyAllWindows()