# vision_system/core/algorithms/template_matcher.py
import cv2
import numpy as np
from utils.helpers import subpixel_peak_2d
import time

class TemplateMatcher:
    def __init__(self, settings):
        self.settings = settings

    def find_best_match(self, image, template, roi=None):
        """
        实现类似 MV_tset3.py 的形状匹配算法。
        :param image: 输入图像 (BGR or GRAY)
        :param template: 模板图像 (GRAY)
        :param roi: (x, y, w, h) or None
        :return: {'found': bool, 'center': (x, y), 'angle': float, 'scale': float, 'score': float, 'time_ms': float}
        """
        start_time = time.time()

        # Preprocess image
        if len(image.shape) == 3:
            gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_full = image.copy()

        # Apply ROI if provided
        if roi:
            x, y, w, h = roi
            gray_full = gray_full[y:y+h, x:x+w]
            roi_offset_x, roi_offset_y = x, y
        else:
            roi_offset_x, roi_offset_y = 0, 0

        # Extract Canny edges for matching
        canny_low = self.settings.TEMPLATE_MATCHING['canny_low']
        canny_high = self.settings.TEMPLATE_MATCHING['canny_high']
        edge_full = cv2.Canny(gray_full, canny_low, canny_high)
        edge_template = cv2.Canny(template, canny_low, canny_high)

        # Get parameters
        angle_min = self.settings.TEMPLATE_MATCHING['angle_min']
        angle_max = self.settings.TEMPLATE_MATCHING['angle_max']
        angle_step = self.settings.TEMPLATE_MATCHING['angle_step']
        scale_min = self.settings.TEMPLATE_MATCHING['scale_min']
        scale_max = self.settings.TEMPLATE_MATCHING['scale_max']
        scale_step = self.settings.TEMPLATE_MATCHING['scale_step']
        pyramid_levels = self.settings.TEMPLATE_MATCHING['pyramid_levels']
        score_threshold = self.settings.TEMPLATE_MATCHING['score_threshold']

        # Build Gaussian Pyramids (on edges)
        def build_pyramid(img, levels):
            pyr = [img.astype(np.float32)]
            for _ in range(1, levels):
                pyr.append(cv2.pyrDown(pyr[-1]))
            return pyr

        img_pyr = build_pyramid(edge_full, pyramid_levels)
        templ_pyr = build_pyramid(edge_template, pyramid_levels)

        best_result = None
        current_search_range = {
            'scale': (scale_min, scale_max),
            'angle': (angle_min, angle_max)
        }

        for level in reversed(range(pyramid_levels)):
            curr_img = img_pyr[level]
            curr_templ = templ_pyr[level]
            h_t, w_t = curr_templ.shape

            curr_angle_step = angle_step * (2 ** level)
            curr_scale_step = scale_step * (2 ** level)

            angles = np.arange(current_search_range['angle'][0], current_search_range['angle'][1] + 1e-5, curr_angle_step)
            scales = np.arange(current_search_range['scale'][0], current_search_range['scale'][1] + 1e-5, curr_scale_step)

            best_score = -np.inf
            best_params = None

            for scale in scales:
                new_w = int(w_t * scale)
                new_h = int(h_t * scale)
                if new_w <= 0 or new_h <= 0:
                    continue
                scaled_templ = cv2.resize(curr_templ, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

                for angle in angles:
                    center = (new_w // 2, new_h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    cos_val = abs(M[0, 0])
                    sin_val = abs(M[0, 1])
                    bound_w = int((new_h * sin_val) + (new_w * cos_val))
                    bound_h = int((new_h * cos_val) + (new_w * sin_val))
                    M[0, 2] += (bound_w / 2) - center[0]
                    M[1, 2] += (bound_h / 2) - center[1]
                    rotated_templ = cv2.warpAffine(scaled_templ, M, (bound_w, bound_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

                    if rotated_templ.shape[0] > curr_img.shape[0] or rotated_templ.shape[1] > curr_img.shape[1]:
                        continue

                    res = cv2.matchTemplate(curr_img, rotated_templ, cv2.TM_CCORR_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)

                    if max_val > best_score:
                        best_score = max_val
                        best_params = (max_val, max_loc[0], max_loc[1], scale, angle)

            if best_params is None:
                continue

            score, x, y, scale, angle = best_params
            best_result = (score, x, y, scale, angle)

            # Update search range for next finer level
            current_search_range['scale'] = (max(scale_min, scale - curr_scale_step), min(scale_max, scale + curr_scale_step))
            current_search_range['angle'] = (max(angle_min, angle - curr_angle_step), min(angle_max, angle + curr_angle_step))

            if score > score_threshold and level == 0:
                break

        if best_result is None or best_result[0] < score_threshold:
            elapsed_ms = (time.time() - start_time) * 1000
            return {'found': False, 'time_ms': elapsed_ms}

        score, x_int, y_int, scale, angle = best_result

        # --- ADD: Calculate the effective template size for center calculation ---
        h_t_orig, w_t_orig = edge_template.shape
        effective_w = int(w_t_orig * scale)
        effective_h = int(h_t_orig * scale)
        # Ensure dimensions are positive to avoid issues
        effective_w = max(1, effective_w)
        effective_h = max(1, effective_h)
        # Effective template center offset (relative to its own top-left)
        effective_center_offset_x = effective_w / 2.0
        effective_center_offset_y = effective_h / 2.0
        # ----------------------------

        # Sub-pixel refinement (on level 0 edges)
        # (The rest of the sub-pixel refinement code stays largely the same)
        scaled_templ = cv2.resize(edge_template, (effective_w, effective_h),
                                  interpolation=cv2.INTER_LINEAR)  # Use effective_w/h
        center = (effective_w // 2, effective_h // 2)  # Use effective_w/h
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos_val = abs(M[0, 0])
        sin_val = abs(M[0, 1])
        # Calculate bounding box dimensions for the *rotated* scaled template
        bound_w = int((effective_h * sin_val) + (effective_w * cos_val))
        bound_h = int((effective_h * cos_val) + (effective_w * sin_val))
        M[0, 2] += (bound_w / 2) - center[0]
        M[1, 2] += (bound_h / 2) - center[1]
        final_templ = cv2.warpAffine(scaled_templ, M, (bound_w, bound_h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        sub_x, sub_y = float(x_int), float(y_int)
        refined = False
        if final_templ.shape[0] <= edge_full.shape[0] and final_templ.shape[1] <= edge_full.shape[1]:
            pad = max(final_templ.shape) // 2 + 5
            x1 = max(0, x_int - pad)
            x2 = min(edge_full.shape[1], x_int + pad + final_templ.shape[1])
            y1 = max(0, y_int - pad)
            y2 = min(edge_full.shape[0], y_int + pad + final_templ.shape[0])
            local_region = edge_full[y1:y2, x1:x2]
            if local_region.shape[0] >= final_templ.shape[0] and local_region.shape[1] >= final_templ.shape[1]:
                local_res = cv2.matchTemplate(local_region, final_templ, cv2.TM_CCORR_NORMED)
                _, _, _, local_max_loc = cv2.minMaxLoc(local_res)
                try:
                    sub_offset_x, sub_offset_y = subpixel_peak_2d(local_res, local_max_loc)
                    sub_x = x1 + sub_offset_x
                    sub_y = y1 + sub_offset_y
                    refined = True
                except Exception as e:
                    print(f"Subpixel refinement failed: {e}")
                    sub_x, sub_y = float(x_int), float(y_int)
            else:
                sub_x, sub_y = float(x_int), float(y_int)
        else:
            sub_x, sub_y = float(x_int), float(y_int)

        bbox_center_offset_x = final_templ.shape[1] / 2.0 # Width of the rotated bounding box / 2
        bbox_center_offset_y = final_templ.shape[0] / 2.0 # Height of the rotated bounding box / 2
        local_center_x = sub_x + bbox_center_offset_x # Use bounding box offset (CORRECT!)
        local_center_y = sub_y + bbox_center_offset_y # Use bounding box offset (CORRECT!)
        # --- END MODIFICATION ---
        local_center_x1 = local_center_x + self.settings.TEMPLATE_MATCHING['dx_offset']
        local_center_y1 = local_center_y + self.settings.TEMPLATE_MATCHING['dy_offset']
        center_x = local_center_x1 + roi_offset_x
        center_y = local_center_y1 + roi_offset_y
        print("模版左上角：",local_center_x1)
        print("ROI左上角：",  roi_offset_x)

        elapsed_ms = (time.time() - start_time) * 1000
        return {
            'found': True,
            'center': (center_x, center_y),
            'angle': angle,
            'scale': scale,
            'score': score,
            'time_ms': elapsed_ms
        }