import cv2
import numpy as np
from pathlib import Path

def grid_indices(h, w, rows, cols):
    """
    將每個像素 (y, x) 映射到網格座標 (ri, ci)。
    用 linspace 平均切分：即使 h、w 不能整除 rows、cols 也能平均分配。
    """
    y_to_row = np.floor(np.linspace(0, rows, h, endpoint=False)).astype(np.int32)
    x_to_col = np.floor(np.linspace(0, cols, w, endpoint=False)).astype(np.int32)
    ri = y_to_row[:, None]        # shape: (h,1)
    ci = x_to_col[None, :]        # shape: (1,w)
    return ri, ci

def make_checkerboard(h, w, rows, cols, white_value=255, black_value=0):
    """
    產生灰階棋盤圖，大小為 (h, w)。
    (ri + ci) % 2 == 0 為白格，其餘為黑格。
    """
    ri, ci = grid_indices(h, w, rows, cols)
    pattern = (ri + ci) % 2
    img = np.where(pattern == 0, white_value, black_value).astype(np.uint8)
    return img  # shape: (h, w) 單通道

def make_checkerboard_rgba(h, w, rows, cols, visible_rgb=(0, 0, 0)):
    """
    產生 RGBA 棋盤（白格透明、黑格可見）。
    - 白格 = 透明（看不到）
    - 黑格 = 可見（預設黑色，可改 visible_rgb）
    回傳 shape: (h, w, 4)，通道順序 RGBA
    """
    ri, ci = grid_indices(h, w, rows, cols)
    pattern = (ri + ci) % 2  # 0=白, 1=黑

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 3] = 0  # 先全部透明

    # 對「黑格」(pattern == 1) 設定可見顏色與不透明
    mask_black = (pattern == 1)
    rgba[mask_black, 0] = visible_rgb[0]  # R
    rgba[mask_black, 1] = visible_rgb[1]  # G
    rgba[mask_black, 2] = visible_rgb[2]  # B
    rgba[mask_black, 3] = 255             # Alpha 不透明

    return rgba

def alpha_composite_bgra_underlay(under_bgr, over_rgba):
    """
    將 RGBA（over）覆蓋到底圖 BGR（under）上，回傳合成後的 BGR。
    over 的 Alpha=0 完全透明；Alpha=255 完全覆蓋。
    """
    h0, w0 = under_bgr.shape[:2]
    h1, w1 = over_rgba.shape[:2]
    assert (h0, w0) == (h1, w1), "底圖與覆蓋層尺寸不同！"

    under = under_bgr.astype(np.float32) / 255.0
    over_rgb = over_rgba[..., :3].astype(np.float32) / 255.0
    alpha = (over_rgba[..., 3:4].astype(np.float32)) / 255.0  # shape (h,w,1)

    out = over_rgb * alpha + under * (1.0 - alpha)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return out

def main(
    img_path="after.png",
    out_dir="output",
    rows=8,
    cols=8,
    visible_rgb=(0, 0, 0),   # 可見格子的顏色（黑格）
    save_gray_checker=True,  # 要不要另外輸出灰階純棋盤
):
    # 讀取手機照片（BGR）
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"讀不到圖片：{img_path}")
    h, w = img.shape[:2]

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # （可選）輸出灰階純棋盤：銳利建議用 PNG
    if save_gray_checker:
        gray_name = f"checker_{rows}x{cols}_gray.png"
        cb_gray = make_checkerboard(h, w, rows=rows, cols=cols, white_value=255, black_value=0)
        cv2.imwrite(str(Path(out_dir) / gray_name), cb_gray)

    # 8×8 覆蓋層：白格透明、黑格可見（RGBA PNG）
    overlay_name = f"checker_{rows}x{cols}_overlay.png"
    cb_rgba = make_checkerboard_rgba(h, w, rows=rows, cols=cols, visible_rgb=visible_rgb)
    cv2.imwrite(str(Path(out_dir) / overlay_name), cb_rgba)

    # 覆蓋到原照片（只看到黑格；白格完全透明）
    composite_name = f"composite_{rows}x{cols}_on_photo.jpg"
    composite = alpha_composite_bgra_underlay(img, cb_rgba)
    cv2.imwrite(str(Path(out_dir) / composite_name), composite)

    print("完成 ✅")
    if save_gray_checker:
        print(f"- 灰階棋盤：{Path(out_dir) / gray_name}")
    print(f"- 透明覆蓋層（白透明、黑可見）：{Path(out_dir) / overlay_name}")
    print(f"- 合成結果：{Path(out_dir) / composite_name}")

if __name__ == "__main__":
    
    main(
        img_path="after.png",
        out_dir="output",
        rows=8,
        cols=8,
        visible_rgb=(0, 0, 0), 
        save_gray_checker=True,
    )
