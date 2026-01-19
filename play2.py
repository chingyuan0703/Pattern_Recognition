import time
from LOBOROBOT2 import LOBOROBOT  # 載入驅動智慧小車的基本運動庫函數
import cv2
import threading
import libcamera
from picamera2 import Picamera2
from flask import Flask, Response, render_template_string, jsonify

# ------------------------------------------------------------------
INDEX_HTML = """
<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <title>MJPEG from Directory</title>
  <style>
    img { border-radius:8px; border:1px solid #333; }
  </style>
</head>
<body align=center>
  <h3>Motion JPEG from Pi 小車影像</p>
  <img src="/live" alt="MJPEG Stream">
  <hr width='70%'>
  <button onclick="fetch('/api/turn_left', {method:'POST'})">鏡頭左轉</button>
  <button onclick="fetch('/api/turn_right',{method:'POST'})">鏡頭右轉</button>
  <button onclick="fetch('/api/turn_up',  {method:'POST'})">鏡頭上轉</button>
  <button onclick="fetch('/api/turn_down',{method:'POST'})">鏡頭下轉</button>
</body>
</html>
"""

ww, hh, angle, updown, Cam_X, Cam_Y = 320, 240, 90, 15, 10, 9
MIN_ANGLE = 20     # 為保守起見，別打到機械限位；你可改成 0
MAX_ANGLE = 150    # 同上；你可改成 180
MIN_UPDOWN = -2.5  # 為保守起見，別打到機械限位；你可改成 0
MAX_UPDOWN = 40    # 同上；你可改成 50
STEP_ANGLE = 5

# ------------------------------------------------------------------
# ---------------------- Picamera2 初始化 ---------------------------
picamera = Picamera2()
config = picamera.create_preview_configuration(
            main={"format": "RGB888", "size": (ww, hh)},
            raw={"format": "SRGGB12", "size": (ww, hh)},
)
config["transform"] = libcamera.Transform(hflip=1, vflip=1)
picamera.configure(config)
picamera.start()

clbrobot = LOBOROBOT()
clbrobot.t_stop(0.1)

# ------------------------------------------------------------------
# -- 鏡頭部分，使用執行緒(threading) 一種在單一程式內同時執行多個任務的技術 --
running = True
latest_frame = None
frame_lock = threading.Lock()       # 準備一個 Lock
angle_lock = threading.Lock()       

def capture_loop():                 # 另一個任務的執行緒
    global picamera, latest_frame, running
    target_fps = 20
    interval = 1.0 / target_fps
    while running:
        frame = picamera.capture_array()  # RGB
        with frame_lock:            # 只能有一個 thread 存取 latest_frame
            latest_frame = frame
        time.sleep(interval)

t = threading.Thread(target=capture_loop, daemon=True)  # capture_loop 執行緒
t.start()

# ------------------------------------------------------------------
# ------------------------- Flask 初始化 ----------------------------        
app = Flask(__name__)

def mjpeg_generator():
    while True:
        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(0.01)
            continue
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               jpeg.tobytes() +
               b"\r\n")

@app.route("/")
def index():
    return render_template_string(INDEX_HTML)
    #return render_template('index.html')

@app.route("/live")
def video_feed():
    return Response(mjpeg_generator(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/turn_left", methods=["POST"])
def turn_left():
    global angle
    with angle_lock:
        angle = min(MAX_ANGLE, angle + STEP_ANGLE)
    print(">>", angle)
    clbrobot.set_servo_angle(Cam_X, angle, 1)
    return jsonify({"ok": True, "angle": angle})

@app.route("/api/turn_right", methods=["POST"])
def turn_right():
    global angle
    with angle_lock:
        angle = max(MIN_ANGLE, angle - STEP_ANGLE)
    print(">>", angle)
    clbrobot.set_servo_angle(Cam_X, angle, 1)
    return jsonify({"ok": True, "angle": angle})

@app.route("/api/turn_up", methods=["POST"])
def turn_up():
    global updown
    with angle_lock:
        updown = max(MIN_UPDOWN, updown - STEP_ANGLE/2)
    print(">>", updown)
    clbrobot.set_servo_angle(Cam_Y, updown, 1)
    return jsonify({"ok": True, "updown": updown})

@app.route("/api/turn_down", methods=["POST"])
def turn_down():
    global updown
    with angle_lock:
        updown = min(MAX_UPDOWN, updown + STEP_ANGLE/2)
    print(">>", updown)
    clbrobot.set_servo_angle(Cam_Y, updown, 1)
    return jsonify({"ok": True, "updown": updown})

def cleanup():
    global running
    running = False
    clbrobot.t_stop(0.1)
    try:
        t.join(timeout=1.0)
    except Exception:
        pass
    try:
        picamera.stop()
    except Exception:
        pass

if __name__ == "__main__":
    
    clbrobot.set_servo_angle(Cam_X, angle, 1)   # 開機置中
    clbrobot.set_servo_angle(Cam_Y, updown, 1)   # 開機置中
    """
    clbrobot.set_servo_angle(Cam_X, 70, 1)  # 左右
    clbrobot.set_servo_angle(Cam_Y, 30, 1)  # 上下
    """
    try:
        # threaded=True 讓影像串流與 API 控制並行
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    finally:
        cleanup()