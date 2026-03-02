# test_circle_finder_fixed.py (重命名并修正参数)
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'vision_system'))

import cv2
import numpy as np
from core.algorithms.circle_finder import CircleFinder

# 1. 创建一个模拟图像，画一个圆
height, width = 480, 640
image = np.zeros((height, width, 3), dtype=np.uint8)
center = (width // 2, height // 2) # (320, 240)
radius =80
color = (255, 255, 255) # 白色圆
thickness = 5
cv2.circle(image, center, radius, color, thickness)
cv2.imshow("Test Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 2. 创建CircleFinder实例
finder = CircleFinder()

# 3. 定义查找参数 (例如，在圆的左侧开始，水平向右扫描)
start_x = center[0] - radius - 20 # 在圆左边一点点 (320 - 100 - 20 = 200)
start_y = center[1]               # 圆心Y坐标 (240)
angle_deg = 0                     # 水平向右

# 4. 调用算法
result = finder.find_circle_by_offset(
    image=image,
    start_x=start_x,
    start_y=start_y,
    angle_deg=angle_deg,
    scan_length=300, # 足够长以跨越圆直径 (100*2=200) + margin
    num_scan_lines=15,
    spacing=5.0,
    edge_polarity=False, # 黑到白
    edge_thresh=5,
    min_radius=80,
    max_radius=120,
    save_result=True
)

print("模拟图像查找圆心结果:", result)
expected_center = (float(center[0]), float(center[1]))
if result:
    found_cx, found_cy, found_r = result
    print(f"找到圆心: ({found_cx:.2f}, {found_cy:.2f}), R={found_r:.2f}")
    print(f"预期圆心: {expected_center}")
    print(f"中心误差: dx={abs(found_cx - expected_center[0]):.2f}, dy={abs(found_cy - expected_center[1]):.2f}")
else:
    print("未找到圆心")