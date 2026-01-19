import cv2
from datetime import datetime

# 1) 打開來源（0 是攝影機；或改成影片路徑 "input.mp4"）
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機或影片！")

# 2) 讀一張影格，讓我們用滑鼠框選 ROI
ok, frame = cap.read()
if not ok:
    raise RuntimeError("無法讀取影格！")

# 視窗名稱
win = "Multi Object Tracker - q 離開 / r 重選"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)

# 3) 多選 ROI（連按數次滑鼠左鍵拖曳；選完按 Enter，重選按 c 取消）
bboxes = cv2.selectROIs(win, frame, showCrosshair=True, fromCenter=False)

# 4) 建立 MultiTracker（CSRT 較穩定；也可改 KCF、MOSSE…）
multi_tracker = cv2.legacy.MultiTracker_create()
for bbox in bboxes:
    tracker = cv2.legacy.TrackerCSRT_create()
    multi_tracker.add(tracker, frame, tuple(bbox))

# 5) 準備輸出影片
h, w = frame.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out_name = f"tracking_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
out = cv2.VideoWriter(out_name, fourcc, 30.0, (w, h))

# 6) 追蹤主迴圈
while True:
    ok, frame = cap.read()
    if not ok:
        break

    ok, boxes = multi_tracker.update(frame)

    if ok:
        for i, newbox in enumerate(boxes):
            x, y, w, h = [int(v) for v in newbox]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {i}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Tracking failure!", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    # 寫入輸出影片 & 顯示
    out.write(frame)
    cv2.imshow(win, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):          # q 離開
        break
    elif key == ord('r'):        # r 重新選取目標
        cv2.destroyWindow(win)
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        bboxes = cv2.selectROIs(win, frame, showCrosshair=True, fromCenter=False)
        multi_tracker = cv2.legacy.MultiTracker_create()
        for bbox in bboxes:
            tracker = cv2.legacy.TrackerCSRT_create()
            multi_tracker.add(tracker, frame, tuple(bbox))

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"已輸出：{out_name}")
