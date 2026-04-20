import cv2
import numpy as np
import os
from rembg import remove
from PIL import Image
import io


def extract_logo(image_path, output_path):
    """从黑色衣服图片中提取印花图案。

    策略：
    1. rembg 去背景
    2. 找衣服区域（前景中的深色像素），侵蚀得到衣服内部
    3. 在衣服内部找非黑色像素 = 印花
    4. 结合边缘密度验证
    """
    if not os.path.isfile(image_path):
        print(f"错误: 图片文件不存在 - {image_path}")
        return

    with open(image_path, "rb") as f:
        input_data = f.read()

    # 1. rembg 去背景
    output_data = remove(input_data)
    pil_img = Image.open(io.BytesIO(output_data)).convert("RGBA")
    img_rgba = np.array(pil_img)

    h, w = img_rgba.shape[:2]
    alpha = img_rgba[:, :, 3]
    foreground = alpha > 128

    img_bgr = cv2.cvtColor(img_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_ch = hsv[:, :, 2]
    s_ch = hsv[:, :, 1]

    # 2. 找衣服区域：前景中的深色像素
    dark_on_person = (foreground & (v_ch < 85)).astype(np.uint8) * 255

    # 形态学闭合连接衣服区域
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    garment = cv2.morphologyEx(dark_on_person, cv2.MORPH_CLOSE, kernel_large, iterations=3)

    # 填充轮廓内部
    contours, _ = cv2.findContours(garment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    garment_filled = np.zeros((h, w), dtype=np.uint8)
    for c in contours:
        if cv2.contourArea(c) > h * w * 0.02:
            cv2.drawContours(garment_filled, [c], -1, 255, cv2.FILLED)

    # 侵蚀衣服区域 → 衣服内部（排除边缘处的皮肤）
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    garment_interior = cv2.erode(garment_filled, kernel_erode, iterations=3)

    # 3. 在衣服内部找非黑色像素 = 印花
    interior_bool = garment_interior > 0
    non_black = (v_ch >= 70) | (s_ch >= 45)

    # 排除头发区域（低饱和度 + 中等亮度 + 图片上部）
    hair_zone = np.zeros((h, w), dtype=bool)
    hair_zone[:int(h * 0.45), :] = True
    is_hair = (s_ch < 40) & (v_ch > 30) & (v_ch < 180) & hair_zone

    logo_mask = (interior_bool & non_black & ~is_hair).astype(np.uint8) * 255

    # 4. 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    logo_mask = cv2.morphologyEx(logo_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    logo_mask = cv2.morphologyEx(logo_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 4b. 临时侵蚀以断开细小连接（如头发通过领口连接到印花）
    kernel_break = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    temp_eroded = cv2.erode(logo_mask, kernel_break, iterations=2)

    # 5. 在侵蚀后的掩码上做连通区域分析（断开细小连接后）
    min_area = h * w * 0.003  # 侵蚀后面积变小，阈值降低
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(temp_eroded, connectivity=8)

    # 收集候选区域，按面积排序
    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = centroids[i]
        in_print_zone = (w * 0.15 < cx < w * 0.85) and (h * 0.05 < cy < h * 0.6)
        if area >= min_area and in_print_zone:
            # 色彩多样性
            component_pixels_h = hsv[labels == i, 0]
            hue_std = np.std(component_pixels_h)
            mean_v_comp = np.mean(v_ch[labels == i])
            mean_s_comp = np.mean(s_ch[labels == i])
            is_colorful = (mean_s_comp >= 30 or mean_v_comp >= 120) and hue_std >= 15
            if is_colorful:
                candidates.append((area, i))

    if not candidates:
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            cx, cy = centroids[i]
            if area >= min_area and cy < h * 0.75:
                candidates.append((area, i))

    # 用选中的侵蚀后区域作为种子，恢复原始掩码中的对应区域
    seed_mask = np.zeros_like(logo_mask)
    if candidates:
        candidates.sort(reverse=True)
        _, largest_idx = candidates[0]
        seed_mask[labels == largest_idx] = 255
        # 保留与最大块bbox重叠的
        lx = stats[largest_idx, cv2.CC_STAT_LEFT]
        ly = stats[largest_idx, cv2.CC_STAT_TOP]
        lw = stats[largest_idx, cv2.CC_STAT_WIDTH]
        lh_stat = stats[largest_idx, cv2.CC_STAT_HEIGHT]
        expand = 30
        bbox_x1, bbox_y1 = max(0, lx - expand), max(0, ly - expand)
        bbox_x2, bbox_y2 = min(w, lx + lw + expand), min(h, ly + lh_stat + expand)
        for area, idx in candidates[1:]:
            ix, iy = stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP]
            iw, ih = stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT]
            overlap = not (ix + iw < bbox_x1 or ix > bbox_x2 or
                          iy + ih < bbox_y1 or iy > bbox_y2)
            if overlap:
                seed_mask[labels == idx] = 255

    # 膨胀种子回到原始大小，然后与原始logo_mask取交集
    seed_dilated = cv2.dilate(seed_mask, kernel_break, iterations=2)
    logo_mask = logo_mask & seed_dilated

    if cv2.countNonZero(logo_mask) == 0:
        print(f"警告: 未检测到印花区域 - {image_path}")
        return

    # 6. 填充印花内部的小洞
    kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    logo_mask = cv2.morphologyEx(logo_mask, cv2.MORPH_CLOSE, kernel_fill, iterations=3)

    # 7. 裁剪保存
    coords = cv2.findNonZero(logo_mask)
    bx, by, bw, bh = cv2.boundingRect(coords)
    pad = 15
    y1, y2 = max(0, by - pad), min(h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(w, bx + bw + pad)

    cropped_rgb = img_rgba[y1:y2, x1:x2, :3]
    cropped_mask = logo_mask[y1:y2, x1:x2]

    result = np.dstack([cropped_rgb, cropped_mask])
    result_pil = Image.fromarray(result, "RGBA")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_pil.save(output_path)
    print(f"已保存: {output_path} ({bw}x{bh})")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "output")

    images = [
        ("1.png", "1_logo.png"),
        ("2.png", "2_logo.png"),
    ]

    for src, dst in images:
        src_path = os.path.join(base_dir, src)
        dst_path = os.path.join(output_dir, dst)
        if os.path.exists(src_path):
            extract_logo(src_path, dst_path)
        else:
            print(f"跳过: {src_path} 不存在")
