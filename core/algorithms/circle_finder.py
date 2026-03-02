# vision_system/core/algorithms/circle_finder.py
import cv2
import numpy as np
from utils.helpers import sample_profile_along_line, find_edge_in_profile # 假设这两个函数已定义
import math

class CircleFinder:
    def __init__(self, settings):
        self.settings = settings

    def find_circle(self, image, init_cx=None, init_cy=None, roi=None,
                    r_min=None, r_max=None, edge_threshold=None, detect_white_to_black=None,
                    binary_threshold=None, use_binary=None):
        """
        在图像中查找圆心。
        :param image: 输入图像 (BGR or GRAY)
        :param init_cx, init_cy: 初始中心估计 (全局坐标，如果提供则基于此点)
        :param roi: (x, y, w, h) ROI，如果提供且 init_cx/y 未提供，则基于ROI中心
        :param r_min: 圆形半径最小值 (覆盖settings)
        :param r_max: 圆形半径最大值 (覆盖settings)
        :param edge_threshold: 边缘梯度阈值 (覆盖settings)
        :param detect_white_to_black: 是否检测白到黑边缘 (覆盖settings)
        :param binary_threshold: 二值化阈值 (覆盖settings)
        :param use_binary: 是否对卡尺法采样使用二值化图像 (覆盖settings)
        :return: {'found': bool, 'center': (cx, cy), 'debug_image': np.ndarray, 'result_text': str}
        """
        # 优先使用传入的参数，否则使用settings中的默认值
        r_min = r_min or self.settings.CIRCLE_FINDING['r_min']
        r_max = r_max or self.settings.CIRCLE_FINDING['r_max']
        edge_threshold = edge_threshold or self.settings.CIRCLE_FINDING['edge_threshold']
        detect_white_to_black = detect_white_to_black if detect_white_to_black is not None else self.settings.CIRCLE_FINDING['detect_white_to_black']
        binary_threshold = binary_threshold or self.settings.CIRCLE_FINDING['binary_threshold']
        use_binary = use_binary if use_binary is not None else self.settings.CIRCLE_FINDING['use_binary_for_ruler']

        if len(image.shape) == 3:
            gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_full = image.copy()

        h_full, w_full = gray_full.shape
        debug_img = cv2.cvtColor(gray_full, cv2.COLOR_GRAY2BGR) # Prepare debug image on the full image

        # --- NEW LOGIC: Handle ROI cropping ---
        gray_to_process = gray_full # Default to processing the full image
        roi_offset_x, roi_offset_y = 0, 0 # Offset from full image origin to ROI origin

        if roi is not None:
            x, y, w, h = roi
            # Verify ROI is within image bounds
            if not (0 <= x < w_full and 0 <= y < h_full and x + w <= w_full and y + h <= h_full):
                 print(f"Warning: ROI ({x}, {y}, {w}, {h}) is out of image bounds ({w_full}, {h_full}). Adjusting...")
                 x = max(0, min(x, w_full - 1))
                 y = max(0, min(y, h_full - 1))
                 w = min(w, w_full - x)
                 h = min(h, h_full - y)
                 if w <= 0 or h <= 0:
                      return {'found': False, 'debug_image': debug_img, 'result_text': 'Adjusted ROI has zero area'}
                 roi = (x, y, w, h) # Update roi tuple after clamping

            # Crop the image to the ROI
            gray_to_process = gray_full[y:y+h, x:x+w].copy() # Use .copy() to ensure we own the data
            roi_offset_x, roi_offset_y = x, y # Store offset for coordinate conversion
            h_roi, w_roi = gray_to_process.shape

            # Draw the ROI boundary on the debug image
            cv2.rectangle(debug_img, (x, y), (x + w, y + h), (255, 0, 0), 2)

            # Determine initial center relative to the cropped image
            if init_cx is not None and init_cy is not None:
                # Convert global init_cx/init_cy to ROI-relative coordinates
                cx_roi = init_cx - roi_offset_x + self.settings.CIRCLE_FINDING['dx_offset']
                cy_roi = init_cy - roi_offset_y + self.settings.CIRCLE_FINDING['dy_offset']
            else:
                # Use ROI center as initial estimate, relative to ROI
                cx_roi = w // 2 + self.settings.CIRCLE_FINDING['dx_offset']
                cy_roi = h // 2 + self.settings.CIRCLE_FINDING['dy_offset']

            # Verify initial center is within the cropped image bounds
            if not (0 <= cx_roi < w_roi and 0 <= cy_roi < h_roi):
                 print(f"Warning: Initial center ({cx_roi}, {cy_roi}) is out of cropped ROI bounds ({w_roi}, {h_roi}).")
                 # Optionally adjust or return failure
                 # For now, let's clamp it
                 cx_roi = max(0, min(int(cx_roi), w_roi - 1))
                 cy_roi = max(0, min(int(cy_roi), h_roi - 1))

        else: # No ROI provided, process full image
            # Determine initial center relative to the full image
            if init_cx is not None and init_cy is not None:
                cx_roi = init_cx + self.settings.CIRCLE_FINDING['dx_offset']
                cy_roi = init_cy + self.settings.CIRCLE_FINDING['dy_offset']
            else:
                cx_roi = (w_full // 2) + self.settings.CIRCLE_FINDING['dx_offset']
                cy_roi = (h_full // 2) + self.settings.CIRCLE_FINDING['dy_offset']

            # Verify initial center is within the full image bounds
            if not (0 <= cx_roi < w_full and 0 <= cy_roi < h_full):
                 return {'found': False, 'debug_image': debug_img, 'result_text': 'Initial center out of image bounds'}

            # In this case, the "ROI" is the whole image, so offset is 0,0
            roi_offset_x, roi_offset_y = 0, 0
            h_roi, w_roi = gray_to_process.shape


        # --- Apply parameters ---
        # (These were already used in the original code, but now they come from function args/settings)
        # r_min, r_max, edge_threshold, detect_white_to_black, binary_threshold, use_binary
        # are already defined above

        # Draw initial center on the debug image (convert ROI-relative coords back to full image coords)
        cv2.drawMarker(debug_img, (int(cx_roi + roi_offset_x), int(cy_roi + roi_offset_y)), (0, 255, 255), cv2.MARKER_CROSS, 15, 2)

        all_edge_points_roi_coords = [] # Store edge points relative to the ROI/cropped image
        num_angles = 36 # Number of radial lines to sample

        for i in range(num_angles):
            angle_deg = i * (360 / num_angles)
            angle_rad = math.radians(angle_deg)

            # Sample along this radial line RELATIVE TO THE CROPPED IMAGE
            # Calculate endpoints for the ruler line, considering r_min and r_max
            x_start_roi = cx_roi + r_min * math.cos(angle_rad)
            y_start_roi = cy_roi + r_min * math.sin(angle_rad)
            x_end_roi = cx_roi + r_max * math.cos(angle_rad)
            y_end_roi = cy_roi + r_max * math.sin(angle_rad)

            # Ensure endpoints are within CROPPED IMAGE bounds
            x_start_roi = max(0, min(x_start_roi, w_roi - 1))
            y_start_roi = max(0, min(y_start_roi, h_roi - 1))
            x_end_roi = max(0, min(x_end_roi, w_roi - 1))
            y_end_roi = max(0, min(y_end_roi, h_roi - 1))

            # Get the profile along the line from the CROPPED IMAGE
            if use_binary:
                img_to_sample_roi = cv2.threshold(gray_to_process, binary_threshold, 255, cv2.THRESH_BINARY)[1]
            else:
                img_to_sample_roi = gray_to_process

            profile = sample_profile_along_line(img_to_sample_roi, (x_start_roi, y_start_roi), (x_end_roi, y_end_roi))
            if profile is not None and len(profile) > 0:
                # Find edge in the profile
                edge_pos_subpix = find_edge_in_profile(profile, white_to_black=detect_white_to_black, threshold=edge_threshold)
                if edge_pos_subpix is not None:
                    # Calculate the actual position on the CROPPED IMAGE
                    t = edge_pos_subpix / (len(profile) - 1)
                    ex_roi = x_start_roi + t * (x_end_roi - x_start_roi)
                    ey_roi = y_start_roi + t * (y_end_roi - y_start_roi)
                    all_edge_points_roi_coords.append((ex_roi, ey_roi))
                    # Draw edge point on the FULL IMAGE debug (convert back to full image coords)
                    cv2.circle(debug_img, (int(ex_roi + roi_offset_x), int(ey_roi + roi_offset_y)), 2, (0, 0, 255), -1)

        # Fit a circle to all found edge points (these are relative to the ROI)
        if len(all_edge_points_roi_coords) >= 3:
            pts_roi = np.array(all_edge_points_roi_coords, dtype=np.float32)

            # Use cv2.fitEllipse to get center and axes (assuming it's a circle, major/minor axes should be similar)
            try:
                if len(pts_roi) >= 5:
                     ellipse = cv2.fitEllipse(pts_roi)
                     center_roi = ellipse[0] # (cx, cy) in ROI coordinates
                     axes = ellipse[1] # (major_axis, minor_axis)
                     # Check if the fitted shape is roughly circular (axes are similar)
                     axis_diff = abs(axes[0] - axes[1])
                     if axis_diff < min(axes) * 0.1: # Tolerance for non-circularity
                          fitted_cx_roi, fitted_cy_roi = center_roi
                          # Convert fitted center from ROI coordinates back to full image coordinates
                          fitted_cx_full = fitted_cx_roi + roi_offset_x
                          fitted_cy_full = fitted_cy_roi + roi_offset_y

                          result_text = f"Circle fitted: ({fitted_cx_full:.2f}, {fitted_cy_full:.2f}), Axes: ({axes[0]:.2f}, {axes[1]:.2f})"
                          # Draw fitted circle on the FULL IMAGE debug
                          cv2.circle(debug_img, (int(fitted_cx_full), int(fitted_cy_full)), int((axes[0]+axes[1])/4), (0, 255, 0), 2)
                          cv2.circle(debug_img, (int(fitted_cx_full), int(fitted_cy_full)), 5, (0, 255, 0), -1)
                          return {'found': True, 'center': (fitted_cx_full, fitted_cy_full), 'debug_image': debug_img, 'result_text': result_text}
                     else:
                         result_text = f"Fitted ellipse is not circular enough. Axes: ({axes[0]:.2f}, {axes[1]:.2f}), Diff: {axis_diff:.2f}"
                else:
                     # Fallback: Use least squares circle fit if less than 5 points
                     def fit_circle_ls(points):
                         x = points[:, 0]
                         y = points[:, 1]
                         xx = x*x
                         yy = y*y
                         xy = x*y

                         A = np.vstack((xx + yy, x, y, np.ones(len(x)))).T
                         b = xx + yy
                         c = np.linalg.lstsq(A, b, rcond=None)[0]
                         cx = -c[1]/2
                         cy = -c[2]/2
                         rsq = c[0] + cx*cx + cy*cy
                         r = np.sqrt(rsq)
                         return cx, cy, r

                     cx_fitted_roi, cy_fitted_roi, r_fitted_roi = fit_circle_ls(pts_roi)
                     # Convert fitted center from ROI coordinates back to full image coordinates
                     cx_fitted_full = cx_fitted_roi + roi_offset_x
                     cy_fitted_full = cy_fitted_roi + roi_offset_y

                     result_text = f"Circle fitted (LSQ): ({cx_fitted_full:.2f}, {cy_fitted_full:.2f}), R: {r_fitted_roi:.2f}"
                     # Draw fitted circle on the FULL IMAGE debug
                     cv2.circle(debug_img, (int(cx_fitted_full), int(cy_fitted_full)), int(r_fitted_roi), (0, 255, 0), 2)
                     cv2.circle(debug_img, (int(cx_fitted_full), int(cy_fitted_full)), 5, (0, 255, 0), -1)
                     return {'found': True, 'center': (cx_fitted_full, cy_fitted_full), 'debug_image': debug_img, 'result_text': result_text}

            except cv2.error as e:
                 print(f"cv2.fitEllipse failed: {e}")
                 result_text = f"Fit failed due to OpenCV error: {e}"

        result_text = f"Failed to fit circle: only {len(all_edge_points_roi_coords)} edge points found"
        return {'found': False, 'debug_image': debug_img, 'result_text': result_text}


    def preview_circle_detection_params(self, frame_gray, init_cx=None, init_cy=None, r_min=20, r_max=150, edge_threshold=25,
                                       detect_white_to_black=False, binary_threshold=50, use_binary=False):
        """
        预览不同的圆检测参数组合的效果。
        :param frame_gray: 输入的灰度图像。
        :param init_cx, init_cy: 初始中心坐标 (相对 frame_gray)。
        :param r_min: 搜索圆的最小半径。
        :param r_max: 搜索圆的最大半径。
        :param edge_threshold: 边缘检测的阈值。
        :param detect_white_to_black: 是否检测从白色到黑色的边缘。
        :param binary_threshold: 二值化阈值。
        :param use_binary: 是否使用二值化图像进行采样。
        :return: 包含调试信息（如径向线、边缘点）的图像。
        """
        display_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
        h, w = frame_gray.shape

        # Use provided init center or default to image center
        if init_cx is not None and init_cy is not None:
            cx, cy = int(init_cx), int(init_cy)
            cx = max(0, min(w - 1, cx))
            cy = max(0, min(h - 1, cy))
        else:
            cx, cy = w // 2, h // 2

        # Visualize initial center
        cv2.drawMarker(display_bgr, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)

        num_spokes = 36
        edge_points = []

        # Apply binary threshold if enabled
        img_to_sample = frame_gray
        if use_binary:
            _, img_to_sample = cv2.threshold(frame_gray, binary_threshold, 255, cv2.THRESH_BINARY)

        for i in range(num_spokes):
            angle = i * (2 * np.pi / num_spokes)
            dx, dy = np.cos(angle), np.sin(angle)
            p_start = (int(cx + r_min * dx), int(cy + r_min * dy))
            p_end = (int(cx + r_max * dx), int(cy + r_max * dy))
            cv2.line(display_bgr, p_start, p_end, (255, 50, 0), 1)

            # Find best edge along this spoke using sub-pixel method (from helpers)
            profile = sample_profile_along_line(img_to_sample, p_start, p_end)
            if profile is not None and len(profile) > 0:
                edge_pos_subpix = find_edge_in_profile(profile, white_to_black=detect_white_to_black, threshold=edge_threshold)
                if edge_pos_subpix is not None:
                    # Calculate the actual position on the image
                    t = edge_pos_subpix / (len(profile) - 1)
                    # Interpolate between p_start and p_end based on t
                    ex = p_start[0] + t * (p_end[0] - p_start[0])
                    ey = p_start[1] + t * (p_end[1] - p_start[1])
                    edge_points.append((ex, ey))
                    cv2.circle(display_bgr, (int(ex), int(ey)), 2, (0, 0, 255), -1)

        # Note: We do NOT fit a circle here for the preview. Just show the spoke lines and detected points.
        # If you want to show a potential fit, you'd call the fitting logic from find_circle here too.

        return display_bgr