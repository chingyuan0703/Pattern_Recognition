# -*- coding: utf-8 -*-
"""
Lane detection (final integrated)
- 灰階 → GaussianBlur → (close) → Dynamic Canny
- HLS 只保留白/黃線 + 抑制近水平紋理（護欄）
- 梯形 ROI（右下角內收，避免吃到護欄）
- HoughLinesP → 依角度分左右 → 端點最小平方法擬合
- 車道寬度 sanity check + 歷史回退
- EMA 平滑 (s, b)
- 左：疊半透明綠區與中心紅線；右：Canny（可選只顯示 ROI）
- 以比例化參數配合解析度
"""

import cv2
import numpy as np

# ===== 影像尺寸與路徑 =====
WW, HH = 640, 400            # 縮放後寬高
RH, R  = 0.60, 3             # ROI 高度比例、底邊內縮像素
VIDEO_PATH = 'LaneVideo.mp4'  # ← 換成你的影片路徑

# ===== Hough（比例化）=====
HOUGH_THRESHOLD = 40
HOUGH_MIN_LINE_LENGTH_RATIO = 0.08
HOUGH_MAX_LINE_GAP_RATIO   = 0.15

# ===== 額外選項 =====
EDGES_USE_ROI = False       # True: 右側只顯示 ROI 內的 Canny
SHOW_OVERLAY  = True        # True: 左側疊合綠區/中心線

# ===== 角度與平滑 =====
ANGLE_LEFT  = (-85, -25)    # 左線角度範圍（度）
ANGLE_RIGHT = (25, 85)      # 右線角度範圍（度）
EMA_ALPHA   = 0.7           # 0~1；越大越穩但反應慢

# ===== 防跑掉：車道寬度＆ROI =====
LANE_W_MIN_RATIO = 0.28     # 常見 0.25~0.35，依鏡頭調
LANE_W_MAX_RATIO = 0.62     # 常見 0.55~0.70
ROI_RIGHT_BOTTOM_RATIO = 0.96  # 右下角往左收，避免護欄

# ===== 狀態快取 =====
_prev_left  = None   # (s, b)
_prev_right = None   # (s, b)
_roi_cache  = None   # ROI mask


# ---------- 工具函式 ----------
def dynamic_canny(img_gray_blurred, mask=None, sigma=0.33):
    """
    在 mask (ROI) 範圍內算中位數；如果樣本太少或 hi<=lo，就用保底門檻。
    回傳 (edges, (lo, hi, v))
    """
    if mask is not None:
        vals = img_gray_blurred[mask > 0]
        v = float(np.median(vals)) if vals.size > 100 else float(np.median(img_gray_blurred))
    else:
        v = float(np.median(img_gray_blurred))

    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    # 差距太小會「全黑」，強制拉開
    if hi - lo < 25:
        lo = max(0, lo - 15)
        hi = min(255, hi + 15)
    if hi <= lo:
        lo, hi = 50, 150   # 絕對保底

    edges = cv2.Canny(img_gray_blurred, lo, hi)
    return edges, (lo, hi, v)


def color_lane_mask(bgr: np.ndarray) -> np.ndarray:
    """HLS 取白/黃線，壓掉護欄與柏油紋理。"""
    hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
    # 白線：高亮；黃線：H 約 15~35
    white  = cv2.inRange(hls, (0, 200,   0), (180, 255,  95))
    yellow = cv2.inRange(hls, (15,  90, 100), ( 35, 255, 255))
    mask = cv2.bitwise_or(white, yellow)
    mask = cv2.medianBlur(mask, 5)
    return mask

def suppress_horizontal(edge: np.ndarray) -> np.ndarray:
    """抑制近水平的邊緣（護欄/路肩）。"""
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    horiz = cv2.morphologyEx(edge, cv2.MORPH_OPEN, h_kernel, iterations=1)
    return cv2.subtract(edge, horiz)

def build_roi_mask(width: int, height: int, rh: float, margin: int) -> np.ndarray:
    """梯形 ROI；同尺寸只建一次並快取。"""
    global _roi_cache
    if _roi_cache is not None:
        return _roi_cache

    # 上邊略收窄；右下角往左收，避免吃到護欄
    xx1, yy1 = int(width * 0.42), int(height * rh)
    xx2, yy2 = int(width * 0.58), int(height * rh)
    p1 = (margin, height - margin)
    p2 = (int(width * ROI_RIGHT_BOTTOM_RATIO), height - margin)
    p3 = (xx2, yy2)
    p4 = (xx1, yy2)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([p1, p2, p3, p4], np.int32)], 255)
    _roi_cache = mask
    return mask

def split_and_fit_lines(lines: np.ndarray, width: int, height: int):
    """
    Hough 直線 → 依角度分左右 → 收集端點做最小平方法擬合 y = s*x + b
    回傳: (done, (sL, bL), (sR, bR))；done: bit1=左, bit2=右
    """
    left_pts, right_pts = [], []
    if lines is None:
        return 0, (0.0, 0.0), (0.0, 0.0)

    for x1, y1, x2, y2 in lines[:, 0]:
        if x2 == x1:  # 垂直線跳過
            continue
        dx, dy = (x2 - x1), (y2 - y1)
        ang = np.degrees(np.arctan2(dy, dx))
        length = np.hypot(dx, dy)
        # 過濾太靠邊/太短
        if min(x1, x2) < 20 or max(x1, x2) > width - 20 or length < 10:
            continue
        if ANGLE_LEFT[0] <= ang <= ANGLE_LEFT[1]:
            left_pts.extend([(x1, y1), (x2, y2)])
        elif ANGLE_RIGHT[0] <= ang <= ANGLE_RIGHT[1]:
            right_pts.extend([(x1, y1), (x2, y2)])

    def fit(points):
        if len(points) < 4:
            return None
        xs = np.array([p[0] for p in points], dtype=np.float32)
        ys = np.array([p[1] for p in points], dtype=np.float32)
        A = np.vstack([xs, np.ones_like(xs)]).T
        s, b = np.linalg.lstsq(A, ys, rcond=None)[0]
        return float(s), float(b)

    L = fit(left_pts)
    R = fit(right_pts)
    done = (1 if L is not None else 0) | (2 if R is not None else 0)
    return done, (L if L else (0.0, 0.0)), (R if R else (0.0, 0.0))

def ema(prev, cur):
    """(s, b) 的指數移動平均。"""
    if prev is None:
        return cur
    p = np.array(prev, dtype=np.float32)
    c = np.array(cur,  dtype=np.float32)
    return (EMA_ALPHA * p + (1 - EMA_ALPHA) * c).tolist()


# ---------- 單幀處理 ----------
def process_frame(frame: np.ndarray) -> np.ndarray:
    global _prev_left, _prev_right

    # 縮放
    img1 = cv2.resize(frame, (WW, HH))

    # 前處理：灰階 → Blur → (close)
    gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    blur  = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, kernel, iterations=1)  # 可視情況註解

    # 色彩遮罩 + 動態 Canny + 水平抑制
    mask_color    = color_lane_mask(img1)
    edge_intensity = dynamic_canny(blur)
    edge = cv2.bitwise_and(edge_intensity, mask_color)
    edge = suppress_horizontal(edge)

    # ROI 遮罩
    roi_mask = build_roi_mask(WW, HH, RH, R)
    edge_roi = cv2.bitwise_and(edge, roi_mask)

    # Hough（比例化參數）
    min_len = int(HH * HOUGH_MIN_LINE_LENGTH_RATIO)
    max_gap = int(HH * HOUGH_MAX_LINE_GAP_RATIO)
    lines = cv2.HoughLinesP(edge_roi, 1, np.pi/180,
                            HOUGH_THRESHOLD, None, min_len, max_gap)

    # 擬合左右線
    done, (s1, b1), (s2, b2) = split_and_fit_lines(lines, WW, HH)

    # ---- Sanity check：車道寬與方向 ----
    def lane_width_at(y, sL, bL, sR, bR):
        if abs(sL) < 1e-3 or abs(sR) < 1e-3:
            return None
        xL = (y - bL) / sL
        xR = (y - bR) / sR
        return xR - xL

    valid = False
    if done == 3 and s1 < 0 and s2 > 0:
        yb = HH - R
        w = lane_width_at(yb, s1, b1, s2, b2)
        if w is not None:
            w_min = LANE_W_MIN_RATIO * WW
            w_max = LANE_W_MAX_RATIO * WW
            valid = (w_min <= w <= w_max)

    # 不合理：用上一幀結果（防止中心線「跑掉」）
    if not valid:
        if _prev_left  is not None:  s1, b1 = _prev_left
        if _prev_right is not None:  s2, b2 = _prev_right
        done = (1 if _prev_left  is not None else 0) | (2 if _prev_right is not None else 0)

    # 影格間平滑（用目前結果更新）
    if done & 1: _prev_left  = ema(_prev_left,  (s1, b1))
    if done & 2: _prev_right = ema(_prev_right, (s2, b2))
    if not (done & 1) and _prev_left  is not None:  s1, b1 = _prev_left
    if not (done & 2) and _prev_right is not None:  s2, b2 = _prev_right

    # 左側疊圖
    left = img1.copy()
    if SHOW_OVERLAY:
        cx, cy = int(WW / 2) - 1, HH - R
        cv2.line(left, (cx, cy), (cx, cy - 12), (255, 0, 0), 2)
        for i in range(1, 10):
            cv2.line(left, (cx - i * 15, cy), (cx - i * 15, cy - 3), (0, 255, 0), 2)
            cv2.line(left, (cx + i * 15, cy), (cx + i * 15, cy - 3), (0, 255, 0), 2)

        if (done & 3) and abs(s1) > 1e-3 and abs(s2) > 1e-3:
            y_bottom = HH - R
            y_top    = int(HH - HH * 0.175)

            xl_b = (y_bottom - b1) / s1
            xr_b = (y_bottom - b2) / s2
            xl_t = (y_top    - b1) / s1
            xr_t = (y_top    - b2) / s2

            poly = np.array([
                (int(xl_b), y_bottom),
                (int(xr_b), y_bottom),
                (int(xr_t), y_top),
                (int(xl_t), y_top)
            ], dtype=np.int32)
            shade = np.zeros_like(left)
            cv2.fillPoly(shade, [poly], (0, 80, 0))
            left = cv2.addWeighted(left, 1.0, shade, 0.35, 0.0)

            x_center_b = int((xl_b + xr_b) / 2)
            x_center_t = int((xl_t + xr_t) / 2)
            cv2.line(left, (x_center_b, y_bottom), (x_center_t, y_top), (0, 0, 255), 3)

            offset_px = int(x_center_b - (WW / 2))
            cv2.putText(left, f"offset: {offset_px:+d}px", (12, HH - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    # 右側：Canny 畫面
    edges_to_show = edge_roi if EDGES_USE_ROI else edge
    right = cv2.cvtColor(edges_to_show, cv2.COLOR_GRAY2BGR)

    # 標題
    cv2.putText(left,  "Original / Overlay", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, "Canny Edges" + (" (ROI)" if EDGES_USE_ROI else ""),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    return np.hstack([left, right])


# ---------- 主程式 ----------
def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f'無法開啟影片：{VIDEO_PATH}')

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError('讀取影片第一幀失敗')

    out_size = (WW * 2, HH)  # 並排寬度 ×2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = cv2.VideoWriter('output_side_by_side.mp4', fourcc, fps, out_size)

    out.write(process_frame(frame))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = process_frame(frame)
        out.write(result)
        cv2.imshow('lane (left: overlay, right: canny)', result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print('完成：output_side_by_side.mp4')

if __name__ == '__main__':
    main()
