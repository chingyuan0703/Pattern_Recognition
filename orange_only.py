# green_only_nofps.py
import cv2
import numpy as np
import os

CAM_INDEX = 0
OUT_PATH  = "green_only.mp4"
FPS_OUT   = 20.0

WIN_PREVIEW = "Preview: 綠色 only"
WIN_TUNE    = "HSV Tuning (Green)"
WIN_MASK    = "Mask"

print("目前工作目錄：", os.getcwd())

def nothing(x): pass

# 綠色的一般起始範圍：H 35–85；S、V 視光線調
cv2.namedWindow(WIN_TUNE)
for name, init, maxv in [
    ("H_min", 35, 179), ("H_max", 85, 179),   # 綠（含偏黃綠到青綠）
    ("S_min",  60, 255), ("S_max",255, 255),  # 飽和度：60 起跳較能避開灰/白
    ("V_min",  40, 255), ("V_max",255, 255),  # 亮度：放到 255 接受亮綠
    ("Open",    1, 10),
    ("Close",   1, 10),
]:
    cv2.createTrackbar(name, WIN_TUNE, init, maxv, nothing)

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

ok, frame0 = cap.read()
if not ok:
    raise RuntimeError("Cannot read first frame")

h, w = frame0.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUT_PATH, fourcc, FPS_OUT, (w, h))

cv2.namedWindow(WIN_PREVIEW)
show_mask = False
mask_window_open = False

while True:
    ok, frame = cap.read()
    if not ok:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    H_min = cv2.getTrackbarPos("H_min", WIN_TUNE)
    H_max = cv2.getTrackbarPos("H_max", WIN_TUNE)
    S_min = cv2.getTrackbarPos("S_min", WIN_TUNE)
    S_max = cv2.getTrackbarPos("S_max", WIN_TUNE)
    V_min = cv2.getTrackbarPos("V_min", WIN_TUNE)
    V_max = cv2.getTrackbarPos("V_max", WIN_TUNE)
    open_iter  = cv2.getTrackbarPos("Open",  WIN_TUNE)
    close_iter = cv2.getTrackbarPos("Close", WIN_TUNE)

    lower = np.array([H_min, S_min, V_min], dtype=np.uint8)
    upper = np.array([H_max, S_max, V_max], dtype=np.uint8)
    mask  = cv2.inRange(hsv, lower, upper)

    k = np.ones((3,3), np.uint8)
    if open_iter  > 0: mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=open_iter)
    if close_iter > 0: mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iter)

    result = cv2.bitwise_and(frame, frame, mask=mask)

    cv2.imshow(WIN_PREVIEW, result)

    # 安全管理遮罩視窗
    if show_mask:
        if not mask_window_open:
            cv2.namedWindow(WIN_MASK)
            mask_window_open = True
        cv2.imshow(WIN_MASK, mask)
    else:
        if mask_window_open:
            cv2.destroyWindow(WIN_MASK)
            mask_window_open = False

    out.write(result)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('m'):          # 切換遮罩視窗
        show_mask = not show_mask
    elif key == ord('r'):          # 重置到預設綠色
        for (kname, val, _) in [
            ("H_min",35,0),("H_max",85,0),
            ("S_min",60,0),("S_max",255,0),
            ("V_min",40,0),("V_max",255,0),
            ("Open",1,0),("Close",1,0),
        ]:
            cv2.setTrackbarPos(kname, WIN_TUNE, val)

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"已輸出：{OUT_PATH}")
