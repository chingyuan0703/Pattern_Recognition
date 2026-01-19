
import cv2
import time
from collections import deque
from datetime import datetime

# ==== 參數 ====
CAM_INDEX = 0                # 攝影機編號（內建鏡頭通常是 0）
OUT_PATH  = "output.mp4"     # 輸出檔名
MARGIN    = 12               # 文字邊距
FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE= 0.7
THICKNESS = 2

# ==== 開啟攝影機 ====
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)  # Windows 可加 CAP_DSHOW 加速開啟
if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機，請確認裝置或權限。")

# 解析度
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1280
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

# 影片輸出（MP4）
# 若系統未安裝 H.264，使用 'mp4v' 最通用
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
# 寫檔 fps 需固定：以相機回報值為主，取不到則用 30
writer_fps = cap.get(cv2.CAP_PROP_FPS)
if writer_fps is None or writer_fps <= 0:
    writer_fps = 30.0
out = cv2.VideoWriter(OUT_PATH, fourcc, writer_fps, (w, h))

# ==== 即時計算 FPS（移動視窗平均）====
# 用最近 50 幀的時間戳計算更穩定的 fps
ts_queue = deque(maxlen=50)
ts_queue.append(time.time())

def compute_fps(now: float) -> float:
    ts_queue.append(now)
    if len(ts_queue) < 2:
        return 0.0
    # 以整個窗口的總時間與幀數估算
    elapsed = ts_queue[-1] - ts_queue[0]
    frames  = len(ts_queue) - 1
    return frames / elapsed if elapsed > 0 else 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        print("讀取影像失敗，結束。")
        break

    now = time.time()
    fps = compute_fps(now)

    # ---- 準備要貼的文字 ----
    left_text  = f"fps={fps:.1f}"
    # 右上角時間：YYYY/MM/DD HH:MM:SS
    right_text = datetime.now().strftime("%Y/%m/%d %H:%M:%S")

    # ---- 左上角：fps ----
    (lt_w, lt_h), _ = cv2.getTextSize(left_text, FONT, FONT_SCALE, THICKNESS)
    org_left = (MARGIN, MARGIN + lt_h)  # 文字 baseline 落點
    cv2.putText(frame, left_text, org_left, FONT, FONT_SCALE, (255, 255, 255), THICKNESS, cv2.LINE_AA)

    # ---- 右上角：時間（先算寬度，再把起點往左推）----
    (rt_w, rt_h), _ = cv2.getTextSize(right_text, FONT, FONT_SCALE, THICKNESS)
    org_right = (w - MARGIN - rt_w, MARGIN + rt_h)
    cv2.putText(frame, right_text, org_right, FONT, FONT_SCALE, (255, 255, 255), THICKNESS, cv2.LINE_AA)

    # 寫入檔案 + 顯示
    out.write(frame)
    cv2.imshow("Webcam (press q to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==== 收尾 ====
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"已儲存：{OUT_PATH}")
