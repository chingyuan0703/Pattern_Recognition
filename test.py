import cv2
import time
import threading
import numpy as np
from flask import Flask, Response, render_template_string, jsonify

# 引入硬體驅動
from LOBOROBOT2 import LOBOROBOT
import libcamera
from picamera2 import Picamera2

# ==========================================
# 參數設定區 (可依現場環境微調)
# ==========================================
WW, HH = 320, 240         # 影像解析度
SCAN_Y = HH - 60          # 掃描線高度
IDEAL_DIST = 110          # 單線模式下的理想距離 (線離畫面中心的距離)

# 鏡頭角度 (這裡設定為朝下，專注看線)
CAM_ANGLE_X = 90          # 水平置中
CAM_ANGLE_Y = 20          # 垂直朝下 (數值越大越往下，視機構而定)

DEFAULT_SPEED = 15        # 預設速度
GAIN = 0.35               # 轉向靈敏度

# Canny 邊緣偵測閾值 (過濾雜訊的關鍵)
CANNY_MIN = 70
CANNY_MAX = 140

# ==========================================
# 網頁介面 HTML (極簡版)
# ==========================================
INDEX_HTML = """
<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <title>Auto Lane (Mask View)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: sans-serif; text-align: center; background: #111; color: #eee; margin:0; padding:20px; }
    h2 { margin-bottom: 10px; color: #00d2ff; }
    img { border: 2px solid #555; border-radius: 8px; max-width: 100%; }
    .btn-container { margin-top: 20px; display: flex; justify-content: center; gap: 15px; flex-wrap: wrap; }
    button { 
      padding: 15px 30px; font-size: 18px; border: none; border-radius: 50px; cursor: pointer; color: white;
      font-weight: bold; transition: 0.2s;
    }
    button:active { transform: scale(0.95); }
    .btn-start { background-color: #28a745; }
    .btn-stop { background-color: #dc3545; }
    .btn-adj { background-color: #007bff; padding: 10px 20px; font-size: 16px; border-radius: 8px;}
    .status { margin-top: 15px; font-size: 1.2em; color: #ffc107; }
    .note { font-size: 0.9em; color: #aaa; margin-top: 5px; }
  </style>
</head>
<body>
  <h2>Pi 視覺循跡 (遮罩模式)</h2>
  
  <img src="/video_feed" alt="Mask View">
  <div class="note">畫面為電腦視覺邊緣圖 (黑底白線)</div>
  
  <div class="status" id="status_text">狀態: 待機中</div>

  <div class="btn-container">
    <button class="btn-start" onclick="sendCommand('start')">GO 啟動</button>
    <button class="btn-stop" onclick="sendCommand('stop')">STOP 停止</button>
  </div>
  
  <div class="btn-container">
    <button class="btn-adj" onclick="sendCommand('speed_down')">速度 -</button>
    <span id="spd_disp" style="font-size: 20px; padding-top: 8px;">15</span>
    <button class="btn-adj" onclick="sendCommand('speed_up')">速度 +</button>
  </div>

  <script>
    function sendCommand(cmd) {
      fetch('/api/' + cmd, {method: 'POST'})
        .then(r => r.json())
        .then(data => {
            if(data.speed) document.getElementById('spd_disp').innerText = data.speed;
            if(data.status) document.getElementById('status_text').innerText = "狀態: " + data.status;
        });
    }
    window.addEventListener('keydown', (e) => {
      if (e.key === ' ') sendCommand('stop');
    });
  </script>
</body>
</html>
"""

# ==========================================
# 初始化全域變數
# ==========================================
global_speed = DEFAULT_SPEED
is_running = False        
processed_frame = None    
frame_lock = threading.Lock()
l_ofs, r_ofs = 0, 0       

# 硬體物件
clbrobot = LOBOROBOT()
picamera = Picamera2()

# ==========================================
# 核心功能：影像處理與邏輯
# ==========================================
def get_canny(img):
    """ 將影像轉為灰階並取邊緣，並進行膨脹處理 """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 高斯模糊，去除噪點
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 1. 取得邊緣 (使用上方設定的較寬鬆閾值)
    canny = cv2.Canny(blurred, CANNY_MIN, CANNY_MAX) 
    
    # 2. 【新增】膨脹處理 (Dilation)
    # 這一步會把斷斷續續的白點「連起來」並變粗，大幅增加偵測成功率
    kernel = np.ones((5, 5), np.uint8)
    canny = cv2.dilate(canny, kernel, iterations=1) 
    return canny

def process_lane_logic(img):
    """
    邏輯核心：
    1. 取得邊緣遮罩
    2. 在遮罩上畫圖 (除錯用)
    3. 計算轉向
    4. 回傳「遮罩圖」供網頁顯示
    """
    global is_running, l_ofs, r_ofs
    
    # 1. 取得黑白邊緣圖
    canny = get_canny(img)
    
    # 2. 轉回 BGR 格式，這樣我們才能在黑底上畫出 彩色 的點
    debug_view = cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR)
    
    center_x = WW // 2
    left_x, right_x = -1, -1
    
    # 3. 掃描左線 (從中間往左找白點)
    for x in range(center_x, 0, -1):
        if canny[SCAN_Y, x] > 127:
            left_x = x
            break
            
    # 4. 掃描右線 (從中間往右找白點)
    for x in range(center_x, WW):
        if canny[SCAN_Y, x] > 127:
            right_x = x
            break

    steering = 0
    detected_type = "None"

    # === 判斷邏輯 ===
    
    # A. 雙線模式 (看到左右兩邊)
    if left_x != -1 and right_x != -1:
        lane_center = (left_x + right_x) // 2
        steering = lane_center - center_x
        detected_type = "Dual"
        
        # 在黑底上畫綠點
        cv2.circle(debug_view, (left_x, SCAN_Y), 5, (0, 255, 0), -1)
        cv2.circle(debug_view, (right_x, SCAN_Y), 5, (0, 255, 0), -1)
        cv2.circle(debug_view, (lane_center, SCAN_Y), 4, (0, 0, 255), -1) # 紅色目標點

    # B. 僅左線
    elif left_x != -1:
        current_dist = center_x - left_x
        steering = IDEAL_DIST - current_dist
        detected_type = "Left Only"
        
        # 畫青色點
        cv2.circle(debug_view, (left_x, SCAN_Y), 5, (255, 255, 0), -1)

    # C. 僅右線
    elif right_x != -1:
        current_dist = right_x - center_x
        steering = -(IDEAL_DIST - current_dist)
        detected_type = "Right Only"
        
        # 畫紫色點
        cv2.circle(debug_view, (right_x, SCAN_Y), 5, (255, 0, 255), -1)

    # D. 無線條
    else:
        steering = 0
        detected_type = "LOST"
        cv2.putText(debug_view, "LOST TRACK", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # === 計算馬達差速 ===
    # steering > 0: 向右轉, steering < 0: 向左轉
    delta = int(steering * GAIN)
    
    limit = global_speed + 20
    delta = max(min(delta, limit), -limit)
    
    l_ofs = delta
    r_ofs = -delta
    
    # === 畫輔助線 (方便除錯) ===
    # 灰色掃描線
    cv2.line(debug_view, (0, SCAN_Y), (WW, SCAN_Y), (100, 100, 100), 1)
    # 白色中心線
    cv2.line(debug_view, (center_x, SCAN_Y-10), (center_x, SCAN_Y+10), (255, 255, 255), 1)
    # 資訊文字
    cv2.putText(debug_view, f"Mode:{detected_type} Str:{int(steering)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    # 回傳「遮罩視圖」
    return debug_view

# ==========================================
# 主循環
# ==========================================
def main_loop():
    global processed_frame, is_running
    
    # 設定相機
    config = picamera.create_preview_configuration(
        main={"format": "RGB888", "size": (WW, HH)},
        raw={"format": "SRGGB12", "size": (WW, HH)},
    )
    config["transform"] = libcamera.Transform(hflip=1, vflip=1) # 如果畫面上下顛倒，請移除或修改這裡
    picamera.configure(config)
    picamera.start()
    
    print("Camera Started (Mask Mode).")

    while True:
        # 1. 擷取
        frame = picamera.capture_array()
        
        # 2. 處理 (取得遮罩圖)
        try:
            mask_view = process_lane_logic(frame.copy())
        except Exception as e:
            print(f"Error: {e}")
            mask_view = frame # 出錯時回傳原圖
        
        # 3. 更新全域變數
        with frame_lock:
            processed_frame = mask_view
        
        # 4. 馬達控制
        if is_running:
            clbrobot.move_with_offset(global_speed, l_ofs, r_ofs, 0.05)
        else:
            pass # 待機中

        time.sleep(0.03)

t = threading.Thread(target=main_loop, daemon=True)
t.start()

# ==========================================
# Flask 伺服器
# ==========================================
app = Flask(__name__)

def generate_mjpeg():
    while True:
        with frame_lock:
            if processed_frame is None:
                time.sleep(0.01)
                continue
            # 編碼
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR), 
                                  [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
        time.sleep(0.05)

@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

# API
@app.route("/api/start", methods=["POST"])
def api_start():
    global is_running
    is_running = True
    return jsonify({"status": "RUNNING", "speed": global_speed})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    global is_running
    is_running = False
    clbrobot.t_stop(0.1)
    return jsonify({"status": "STOPPED", "speed": global_speed})

@app.route("/api/speed_up", methods=["POST"])
def api_speed_up():
    global global_speed
    global_speed = min(global_speed + 5, 80)
    return jsonify({"speed": global_speed})

@app.route("/api/speed_down", methods=["POST"])
def api_speed_down():
    global global_speed
    global_speed = max(global_speed - 5, 10)
    return jsonify({"speed": global_speed})

# ==========================================
# 程式入口
# ==========================================
def cleanup():
    print("Exiting...")
    clbrobot.t_stop(0.1)
    try:
        picamera.stop()
    except:
        pass

if __name__ == "__main__":
    # 強制鏡頭歸位
    clbrobot.set_servo_angle(10, CAM_ANGLE_X, 0.5)
    clbrobot.set_servo_angle(9, CAM_ANGLE_Y, 0.5)
    time.sleep(1)

    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        cleanup()