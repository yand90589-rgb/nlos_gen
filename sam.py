import cv2
import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

# 1. 加载 SAM 模型
device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth")
sam.to(device)
predictor = SamPredictor(sam)

# 2. 设置路径
input_folder = ""
output_folder = ""
os.makedirs(output_folder, exist_ok=True)

# 3. 遍历所有图像
for filename in os.listdir(input_folder):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)
    if image is None:
        print(f"跳过无效图像: {filename}")
        continue

    # 灰度图用于提取亮点
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flat = gray.flatten()

    # 获取前4个最亮像素的索引
    topk_indices = np.argpartition(flat, -4)[-4:]
    topk_indices = topk_indices[np.argsort(-flat[topk_indices])]  # 降序排列

    h, w = gray.shape
    point_coords = np.array([[idx % w, idx // w] for idx in topk_indices], dtype=np.int32)
    point_labels = np.array([1] * len(point_coords))  # 全部是正向提示点

    # RGB图给SAM
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    # 预测掩码
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True
    )

    # 选最大掩码
    mask_areas = [mask.sum() for mask in masks]
    best_mask_index = np.argmax(mask_areas)
    mask = masks[best_mask_index]

    # 可视化叠加
    overlay = image_rgb.copy()
    color = np.array([255, 0, 0], dtype=np.uint8)
    alpha = 0.5
    overlay[mask] = (1 - alpha) * overlay[mask] + alpha * color
    overlay_bgr = cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR)

    # 保存结果
    save_path = os.path.join(output_folder, f"seg_{filename}")
    cv2.imwrite(save_path, overlay_bgr)
    print(f"已处理并保存：{save_path}")


