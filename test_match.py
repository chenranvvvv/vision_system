# test_template.py (放在 vision_system 目录外)
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'vision_system'))

import cv2
from core.data.session import SessionData
from core.algorithms.template_matcher import TemplateMatcher

# 1. 创建Session和Matcher
session = SessionData()
matcher = TemplateMatcher()

# 2. 加载图像
img_path = 'C:/Users/admin/Desktop/vision_system/image.jpg' # 替换为你的图片路径
image = cv2.imread(img_path)
if image is None:
    print("无法加载图像")
    exit()

# 3. 设置Session中的当前图像
session.set_current_image(image)

# 4. 手动创建一个ROI区域 (例如，从 (100,100) 到 (200,200))
roi_rect = (10, 10, 10, 10)

# 5. 创建模板
template = matcher.create_template(image, roi_rect, canny_low=30, canny_high=100)
if template is not None:
    session.saved_templates['test_template'] = template
    session.selected_template_name = 'test_template'
    print("模板已创建并保存")

# 6. 执行匹配
current_image = session.current_image
selected_template = session.get_selected_template()
results = matcher.match_template(current_image, selected_template, min_score=0.6, max_count=5)

print("匹配结果:", results)