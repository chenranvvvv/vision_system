# vision_system/core/algorithms/geometry_calculator.py
import numpy as np
from typing import Dict, Tuple, Optional

class GeometryCalculator:
    """ 几何计算模块，用于计算不同形状之间的距离 """

    @staticmethod
    def calculate_distance(
        shape1_type: str, shape1_data: Tuple,
        shape2_type: str, shape2_data: Tuple
    ) -> Optional[float]: # Returns distance or None on failure
        """
        计算两种形状之间的距离。
        shape_type: 'circle' or 'line'
        shape_data:
          - For 'circle': (cx, cy) # center coordinates
          - For 'line': (vx, vy, x0, y0) # normalized direction vector and a point on the line
        """
        if shape1_type == 'circle' and shape2_type == 'circle':
            cx1, cy1 = shape1_data
            cx2, cy2 = shape2_data
            distance = np.hypot(cx2 - cx1, cy2 - cy1)
            return distance

        elif shape1_type == 'line' and shape2_type == 'line':
            # 两平行线间距离 (简化版，假设平行)
            # 更通用的算法会复杂很多，这里用点到线距离代替（取第一条线上一点到第二条线的距离）
            vx1, vy1, x01, y01 = shape1_data
            _, _, x02, y02 = shape2_data
            # 使用点 (x01, y01) 到第二条直线的距离
            distance = abs((x01 - x02) * vy1 - (y01 - y02) * vx1)
            return distance

        elif (shape1_type == 'circle' and shape2_type == 'line') or \
             (shape1_type == 'line' and shape2_type == 'circle'):
            # 一个圆一个线：圆心到直线的距离
            if shape1_type == 'circle':
                circle_pt = shape1_data
                line_params = shape2_data
            else:
                circle_pt = shape2_data
                line_params = shape1_data

            cx, cy = circle_pt
            vx, vy, x0, y0 = line_params
            # Point-line distance formula: |(px - x0)*vy - (py - y0)*vx|
            distance = abs((cx - x0) * vy - (cy - y0) * vx)
            return distance

        else:
            print(f"Unsupported distance calculation between {shape1_type} and {shape2_type}")
            return None

    @staticmethod
    def save_circle(saved_circles: Dict[str, Tuple[float, float]], name: str, cx: float, cy: float) -> bool:
        """ 保存一个圆心 """
        if not name:
            print("保存圆心失败：名称不能为空")
            return False
        saved_circles[name] = (cx, cy)
        print(f"圆心 '{name}' 已保存: ({cx:.2f}, {cy:.2f})")
        return True

    @staticmethod
    def save_line(saved_lines: Dict[str, Tuple[float, float, float, float]], name: str, vx: float, vy: float, x0: float, y0: float) -> bool:
        """ 保存一条直线 """
        if not name:
            print("保存直线失败：名称不能为空")
            return False
        saved_lines[name] = (vx, vy, x0, y0)
        print(f"直线 '{name}' 已保存: (vx={vx:.4f}, vy={vy:.4f}, x0={x0:.2f}, y0={y0:.2f})")
        return True

    @staticmethod
    def get_all_shape_names(saved_circles: Dict[str, Tuple[float, float]], saved_lines: Dict[str, Tuple[float, float, float, float]]) -> list:
        """ 获取所有形状的名称列表，用于UI显示 """
        names = []
        for name in saved_circles.keys():
            names.append(f"[Circle] {name}")
        for name in saved_lines.keys():
            names.append(f"[Line] {name}")
        return names

    @staticmethod
    def parse_shape_info(shape_info_str: str, saved_circles: Dict[str, Tuple[float, float]], saved_lines: Dict[str, Tuple[float, float, float, float]]) -> Optional[Tuple[str, Tuple]]:
        """ 从UI列表项文本解析出形状类型和数据 """
        if shape_info_str.startswith("[Circle]"):
            name = shape_info_str[9:].strip() # 去掉 "[Circle] "
            if name in saved_circles:
                return 'circle', saved_circles[name]
        elif shape_info_str.startswith("[Line]"):
            name = shape_info_str[7:].strip() # 去掉 "[Line] "
            if name in saved_lines:
                return 'line', saved_lines[name]
        return None