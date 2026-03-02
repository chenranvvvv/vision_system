# vision_system/core/data/session.py
import pickle
from typing import List, Optional, Dict, Any, Tuple
from core.camera.camera_handler import CameraHandler

class SessionData:
    def __init__(self):
        self.current_image_path: Optional[str] = None
        self.current_image: Optional['np.ndarray'] = None
        self.match_history: List[str] = []
        self.found_templates: List[Dict[str, Any]] = []
        self.found_circles: List[Tuple[float, float, float]] = []
        self.found_lines: List[Tuple[float, float, float, float]] = []
        self.found_points: List[Tuple[float, float]] = []

        # --- 主 Tab (Tab1) 使用的 ROI 和模板 ---
        self.selected_roi = None # Tuple (x, y, width, height) - Used by TemplateTab
        self.template_roi=None
        self.selected_template_image = {} # Numpy array representing the template image - Used by TemplateTab
        self.selected_template_roi=None
        # --- 为各 Tab 添加独立的 ROI 存储 ---
        # Tab2 (CircleTab) 独立使用的 ROI
        self.tab2_roi_rect = None # (x, y, w, h) or None
        # Tab3 (LineTab) 独立使用的 ROI
        self.tab3_roi_rect = None # (x, y, w, h) or None

        # --- 用于传递给后续 Tab 的结果 ---
        # 从 Tab1 (TemplateTab) 传递来的匹配中心点
        self.last_match_center = None # Global pixel coordinate (x, y) from Tab1 matching result
        # 从 Tab2 (CircleTab) 传递来的检测到的圆心
        self.last_detected_circle = None # Saved circle (cx, cy) from Tab2
        # 从 Tab3 (LineTab) 传递来的拟合直线
        self.last_fitted_line = None # Saved line (vx, vy, x0, y0) from Tab3

        # --- Tab 模式控制 ---
        # 控制 Tab2 是否使用 Tab1 的结果作为起点
        self.tab2_use_template_result = False # Mode for Tab2
        # 控制 Tab3 是否使用 Tab1 的结果作为起点
        self.tab3_use_template_result = False # Mode for Tab3

        # --- 保存的形状 (供 MeasureTab 使用) ---
        self.saved_circles = {} # Saved circles {name: (cx, cy)}
        self.saved_lines = {} # Saved lines {name: (vx, vy, x0, y0)}

        # --- MeasureTab 相关 ---
        self.selected_items_for_distance = [] # For Tab4 selection
        self.current_template_name = None # Current active template name

        # Add Camera Handler instance
        self.camera = CameraHandler()

    def load_image(self, path: str):
        import cv2
        img = cv2.imread(path)
        if img is not None:
            self.current_image_path = path
            self.current_image = img
            print(f"Loaded image: {path}")

    def add_match_history(self, text: str):
        self.match_history.append(text)

    def save_to_file(self, filename: str):
        camera_instance = self.camera
        self.camera = None
        try:
            with open(filename, 'wb') as f:
                pickle.dump(self, f)
            print(f"Session saved to {filename}, excluding camera state.")
        finally:
            self.camera = camera_instance

    @staticmethod
    def load_from_file(filename: str) -> 'SessionData':
        with open(filename, 'rb') as f:
            loaded_session = pickle.load(f)
        print(f"Session loaded from {filename}. Camera needs to be reconnected manually.")
        return loaded_session