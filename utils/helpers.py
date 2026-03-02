# vision_system/core/helpers.py
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from PySide2.QtCore import Qt

def sample_profile_along_line(gray_img, pt1, pt2, num_samples=None):
    """
    沿线段 (pt1 -> pt2) 采样灰度值，返回一维数组。
    :param gray_img: 灰度图
    :param pt1, pt2: (x, y) 起始和结束点
    :param num_samples: 采样点数，默认按距离自适应
    :return: numpy array of gray values
    """
    x1, y1 = pt1
    x2, y2 = pt2
    length = np.hypot(x2 - x1, y2 - y1)
    if num_samples is None:
        num_samples = max(20, int(length))

    if num_samples < 2:
        return np.array([gray_img[int(y1), int(x1)]])

    xs = np.linspace(x1, x2, num_samples)
    ys = np.linspace(y1, y2, num_samples)

    # 使用双线性插值（更准）
    profile = cv2.remap(
        gray_img,
        xs.astype(np.float32).reshape(1, -1),
        ys.astype(np.float32).reshape(1, -1),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    ).flatten().astype(np.float32)

    return profile

def find_edge_in_profile(profile, white_to_black=False, threshold=10):
    """
    在一维灰度 profile 中找最强边缘位置（亚像素）。
    :param profile: 1D array
    :param white_to_black: True=找下降沿，False=找上升沿
    :param threshold: 梯度绝对值阈值
    :return: 亚像素位置 index (float)，或 None
    """
    if len(profile) < 5:
        return None

    # 高斯平滑（抗噪）
    smoothed = gaussian_filter1d(profile, sigma=1.0)

    # 计算一阶导数（梯度）
    grad = np.gradient(smoothed)

    if white_to_black:
        # 找最负的梯度（下降沿）
        candidate_idx = np.argmin(grad)
        if -grad[candidate_idx] < threshold:
            return None
    else:
        # 找最正的梯度（上升沿）
        candidate_idx = np.argmax(grad)
        if grad[candidate_idx] < threshold:
            return None

    # 亚像素：用候选点及其邻居做抛物线拟合
    i = candidate_idx
    if i <= 0 or i >= len(grad) - 1:
        return float(i)

    g_prev = grad[i - 1]
    g_curr = grad[i]
    g_next = grad[i + 1]

    # 抛物线顶点公式：x = -b/(2a)，其中 a = (g_prev - 2*g_curr + g_next)/2, b = (g_next - g_prev)/2
    denom = 2 * (g_prev - 2 * g_curr + g_next)
    if abs(denom) < 1e-6:
        return float(i)

    offset = (g_prev - g_next) / denom
    subpixel_pos = i + offset
    return subpixel_pos

def subpixel_peak_2d(response, max_loc):
    """
    对 matchTemplate 的响应图做 3x3 二次拟合，返回亚像素坐标
    """
    x, y = max_loc
    H, W = response.shape

    if x < 1 or x >= W - 1 or y < 1 or y >= H - 1:
        return float(x), float(y)

    patch = response[y - 1:y + 2, x - 1:x + 2]
    center = patch[1, 1]

    gx = (patch[1, 2] - patch[1, 0]) / 2.0
    gy = (patch[2, 1] - patch[0, 1]) / 2.0

    hxx = patch[1, 2] - 2 * center + patch[1, 0]
    hyy = patch[2, 1] - 2 * center + patch[0, 1]
    hxy = (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0]) / 4.0

    det = hxx * hyy - hxy * hxy
    if abs(det) < 1e-6 or hxx >= 0 or hyy >= 0:
        return float(x), float(y)

    H_mat = np.array([[hxx, hxy], [hxy, hyy]], dtype=np.float32)
    grad = np.array([gx, gy], dtype=np.float32)

    try:
        delta = np.linalg.solve(H_mat, -grad)
    except np.linalg.LinAlgError:
        return float(x), float(y)

    sub_x = x + delta[0]
    sub_y = y + delta[1]

    if abs(delta[0]) > 1.0 or abs(delta[1]) > 1.0:
        return float(x), float(y)

    return float(sub_x), float(sub_y)

def map_label_to_image_coords(label_x, label_y, label_size, img_size):
    """
    将 QLabel 上的坐标 (label_x, label_y) 映射回原始图像 (img_w, img_h) 的坐标。
    :param label_x, label_y: QLabel 上的坐标
    :param label_size: QSize of the QLabel
    :param img_size: QSize of the original image (before scaling)
    :return: (img_x, img_y) or None if out of bounds
    """
    label_w, label_h = label_size.width(), label_size.height()
    img_w, img_h = img_size.width(), img_size.height()

    scale = min(label_w / img_w, label_h / img_h)
    offset_x = (label_w - img_w * scale) / 2
    offset_y = (label_h - img_h * scale) / 2

    if not (offset_x <= label_x < offset_x + img_w * scale and offset_y <= label_y < offset_y + img_h * scale):
        return None

    img_x = (label_x - offset_x) / scale
    img_y = (label_y - offset_y) / scale

    return int(max(0, min(img_x, img_w - 1))), int(max(0, min(img_y, img_h - 1)))