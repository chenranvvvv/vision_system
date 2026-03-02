
# vision_system/core/algorithms/line_finder.py
import cv2
import numpy as np
from utils.helpers import sample_profile_along_line, find_edge_in_profile

class LineFinder:
    def __init__(self, settings):
        self.settings = settings

    def find_line(self, image, start_x=None, start_y=None, roi=None):
        """ 执行直线检测。
        :param image: 输入图像 (BGR or GRAY)
        :param start_x, start_y: 起始点坐标 (全局坐标)，如果提供，则基于此点开始
        :param roi: (x, y, w, h) ROI，如果提供且 start_x/y 未提供，则基于ROI中心开始
        :return: {'found': bool, 'line_params': (vx, vy, x0, y0), 'debug_image': np.ndarray, 'result_text': str}
        """
        if len(image.shape) == 3:
            gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_full = image.copy()

        h_full, w_full = gray_full.shape

        # Determine start point based on inputs
        if start_x is not None and start_y is not None:
            # Mode: Based on template result or explicit start point
            start_x = start_x + self.settings.LINE_FINDING['dx_offset']
            start_y = start_y + self.settings.LINE_FINDING['dy_offset']
        elif roi is not None:
            # Mode: Independent ROI
            x, y, w, h = roi
            roi_cx = x + w // 2
            roi_cy = y + h // 2
            start_x = roi_cx + self.settings.LINE_FINDING['dx_offset']
            start_y = roi_cy + self.settings.LINE_FINDING['dy_offset']
        else:
            # Mode: Full image, default to center
            start_x = (w_full // 2) + self.settings.LINE_FINDING['dx_offset']
            start_y = (h_full // 2) + self.settings.LINE_FINDING['dy_offset']

        # Check if start point is within image bounds
        if not (0 <= start_x < w_full and 0 <= start_y < h_full):
            return {'found': False, 'debug_image': cv2.cvtColor(gray_full, cv2.COLOR_GRAY2BGR), 'result_text': 'Start point out of image bounds'}

        # Get parameters
        line_angle_deg = self.settings.LINE_FINDING['angle_deg']
        scan_length = self.settings.LINE_FINDING['scan_length']
        num_scan_lines = self.settings.LINE_FINDING['num_scan_lines']
        spacing = self.settings.LINE_FINDING['scan_spacing']

        # --- NEW CHECK: Verify scanning area is within image bounds ---
        # Calculate the furthest points that any scan line might reach
        angle_rad = np.deg2rad(line_angle_deg)
        normal_angle_rad = angle_rad + np.pi / 2.0 # Perpendicular direction
        half_num_lines = (num_scan_lines - 1) / 2.0
        max_offset_distance = half_num_lines * spacing
        max_scan_half_length = scan_length / 2.0

        # Potential extreme points from the start point
        # This is a simplified check, assuming worst-case perpendicular offset and full scan length
        dx_extreme = max_offset_distance * np.cos(angle_rad) + max_scan_half_length * np.cos(normal_angle_rad)
        dy_extreme = max_offset_distance * np.sin(angle_rad) + max_scan_half_length * np.sin(normal_angle_rad)

        extreme_x1 = start_x + dx_extreme
        extreme_y1 = start_y + dy_extreme
        extreme_x2 = start_x - dx_extreme
        extreme_y2 = start_y - dy_extreme

        # Check if these extremes are within image bounds
        if not (0 <= extreme_x1 < w_full and 0 <= extreme_y1 < h_full and
                0 <= extreme_x2 < w_full and 0 <= extreme_y2 < h_full):
            # Even if start point is valid, the scanning area extends outside the image
            # This check might be too strict depending on exact scan line directions.
            # A more precise check would involve calculating each scan line's bounding box.
            # For robustness, we proceed but might get fewer edge points.
            print(f"Warning: Scanning area potentially extends beyond image bounds from start ({start_x}, {start_y}).")

        white_to_black = self.settings.LINE_FINDING['edge_polarity_white_to_black']
        edge_thresh = self.settings.LINE_FINDING['edge_threshold']

        normal_angle_rad = np.deg2rad(line_angle_deg + 90.0)
        dir_angle_rad = np.deg2rad(line_angle_deg)

        edge_points = []
        debug_img = cv2.cvtColor(gray_full, cv2.COLOR_GRAY2BGR)

        # Draw starting point markers
        if roi is not None:
            x, y, w, h = roi
            cv2.circle(debug_img, (int(x + w // 2), int(y + h // 2)), 5, (255, 0, 0), -1) # ROI center
        else:
            # If no ROI but start point is provided (based on template), you might want to draw that too
            # For now, we only draw the calculated start point
            pass
        cv2.drawMarker(debug_img, (int(start_x), int(start_y)), (0, 255, 255), cv2.MARKER_CROSS, 15, 2) # Actual start point

        for i in range(num_scan_lines):
            offset = (i - num_scan_lines // 2) * spacing
            cx_i = start_x + offset * np.cos(dir_angle_rad)
            cy_i = start_y + offset * np.sin(dir_angle_rad)

            half_len = scan_length / 2.0
            x1 = cx_i - half_len * np.cos(normal_angle_rad)
            y1 = cy_i - half_len * np.sin(normal_angle_rad)
            x2 = cx_i + half_len * np.cos(normal_angle_rad)
            y2 = cy_i + half_len * np.sin(normal_angle_rad)

            # Clip endpoints to image boundaries
            x1, y1 = np.clip([x1, y1], [0, 0], [w_full - 1, h_full - 1])
            x2, y2 = np.clip([x2, y2], [0, 0], [w_full - 1, h_full - 1])

            cv2.line(debug_img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 100, 0), 1)

            profile = sample_profile_along_line(gray_full, (x1, y1), (x2, y2))
            if profile is None or len(profile) < 5:
                continue

            edge_subpix = find_edge_in_profile(profile, white_to_black=white_to_black, threshold=edge_thresh)
            if edge_subpix is not None:
                t = edge_subpix / (len(profile) - 1)
                ex = x1 + t * (x2 - x1)
                ey = y1 + t * (y2 - y1)
                edge_points.append((ex, ey))
                cv2.circle(debug_img, (int(ex), int(ey)), 3, (0, 0, 255), -1)

        fitted_line = None
        if len(edge_points) >= 3:
            pts = np.array(edge_points, dtype=np.float32)
            [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
            fitted_line = (float(vx), float(vy), float(x0), float(y0))

            # Draw fitted line on debug image
            if fitted_line:
                vx, vy, x0, y0 = fitted_line

                def line_intersect_image_border(x0, y0, vx, vy, w, h):
                    t_vals = []
                    if abs(vx) > 1e-6:
                        t_vals.extend([(0 - x0) / vx, (w - x0) / vx])
                    if abs(vy) > 1e-6:
                        t_vals.extend([(0 - y0) / vy, (h - y0) / vy])

                    points = []
                    for t in t_vals:
                        x = x0 + t * vx
                        y = y0 + t * vy
                        if 0 <= x <= w and 0 <= y <= h:
                            points.append((x, y))

                    if len(points) < 2:
                        return None, None

                    d_max = -1
                    p1, p2 = None, None
                    for i in range(len(points)):
                        for j in range(i + 1, len(points)):
                            d = (points[i][0] - points[j][0])**2 + (points[i][1] - points[j][1])**2
                            if d > d_max:
                                d_max = d
                                p1, p2 = points[i], points[j]
                    return p1, p2

                pt1, pt2 = line_intersect_image_border(x0, y0, vx, vy, w_full, h_full)
                if pt1 is not None and pt2 is not None:
                    cv2.line(debug_img, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), (0, 255, 0), 2)

        # Prepare result text
        if fitted_line:
            pt1_tuple = tuple(map(float, pt1)) if pt1 else (0, 0)
            pt2_tuple = tuple(map(float, pt2)) if pt2 else (0, 0)
            result_text = f"Fitted Line: ({pt1_tuple[0]:.1f}, {pt1_tuple[1]:.1f}) -> ({pt2_tuple[0]:.1f}, {pt2_tuple[1]:.1f})"
            return {'found': True, 'line_params': fitted_line, 'debug_image': debug_img, 'result_text': result_text}
        else:
            result_text = f"Failed to fit line: only {len(edge_points)} edge points found"
            return {'found': False, 'debug_image': debug_img, 'result_text': result_text}