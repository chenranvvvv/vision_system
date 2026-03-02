# vision_system/ui/tabs/circle_tab.py
from PySide2.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox, QListWidget, QMessageBox
)
from PySide2.QtCore import Qt
from core.algorithms.circle_finder import CircleFinder
from config.settings import Settings # Assuming settings are loaded here
import cv2
from PySide2.QtGui import QImage, QPixmap
from PySide2.QtCore import Signal # 导入 Signal
class CircleTab(QWidget):
    shape_saved = Signal(str, str)
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.settings = Settings # Load settings
        self.finder = CircleFinder(self.settings) # Pass settings to finder
        self.init_ui()
    def set_camera_view_instance(self, camera_view_widget):
        self.camera_view = camera_view_widget
    def init_ui(self):
        layout = QFormLayout()

        # --- Preview and Result Labels ---
        preview_layout = QHBoxLayout()
        self.r_preview_label = QLabel("R参数预览")
        self.r_preview_label.setFixedSize(300, 300)
        self.circle_result_label = QLabel("圆心检测结果")
        self.circle_result_label.setFixedSize(300, 300)
        preview_layout.addWidget(self.r_preview_label)
        preview_layout.addWidget(self.circle_result_label)
        layout.addRow("预览", preview_layout)

        # --- Parameters Group ---
        params_layout = QFormLayout()

        # Offsets
        self.dx_spin = QSpinBox()
        self.dx_spin.setRange(-1000, 1000)
        self.dx_spin.setValue(self.settings.CIRCLE_FINDING['dx_offset'])
        self.dy_spin = QSpinBox()
        self.dy_spin.setRange(-1000, 1000)
        self.dy_spin.setValue(self.settings.CIRCLE_FINDING['dy_offset'])
        params_layout.addRow("偏移 dx:", self.dx_spin)
        params_layout.addRow("偏移 dy:", self.dy_spin)

        # Binary Threshold and Checkbox
        self.binary_thresh_spin = QSpinBox()
        self.binary_thresh_spin.setRange(1, 255)
        self.binary_thresh_spin.setValue(self.settings.CIRCLE_FINDING['binary_threshold'])
        self.use_binary_checkbox = QCheckBox("卡尺法使用二值化图像")
        self.use_binary_checkbox.setChecked(self.settings.CIRCLE_FINDING['use_binary_for_ruler'])
        params_layout.addRow("二值化阈值:", self.binary_thresh_spin)
        params_layout.addRow("", self.use_binary_checkbox)

        # Edge Direction Checkbox
        self.edge_direction_checkbox = QCheckBox("检测白到黑边缘")
        self.edge_direction_checkbox.setChecked(self.settings.CIRCLE_FINDING['detect_white_to_black'])
        params_layout.addRow("", self.edge_direction_checkbox)

        # R Min/Max
        self.r_min_spin = QSpinBox()
        self.r_min_spin.setRange(0, 500)
        self.r_min_spin.setValue(self.settings.CIRCLE_FINDING['r_min'])
        self.r_max_spin = QSpinBox()
        self.r_max_spin.setRange(1, 500)
        self.r_max_spin.setValue(self.settings.CIRCLE_FINDING['r_max'])
        params_layout.addRow("R Min:", self.r_min_spin)
        params_layout.addRow("R Max:", self.r_max_spin)

        # Edge Threshold
        self.edge_thresh_spin = QSpinBox()
        self.edge_thresh_spin.setRange(1, 255)
        self.edge_thresh_spin.setValue(self.settings.CIRCLE_FINDING['edge_threshold'])
        params_layout.addRow("边缘阈值:", self.edge_thresh_spin)

        # Mode Toggle (Simulated with a checkbox for simplicity)
        # Now toggles between using Template result AND its ROI, OR using its own independent ROI
        self.use_template_result_checkbox = QCheckBox("使用模板匹配结果作为起点 (Tab1 ROI)")
        # Initialize state from session
        self.use_template_result_checkbox.setChecked(self.session.tab2_use_template_result)
        params_layout.addRow("", self.use_template_result_checkbox)


        layout.addRow(QGroupBox("参数", self, layout=params_layout))

        # Connect signals to update settings and trigger preview
        self.dx_spin.valueChanged.connect(self.on_r_params_t2_changed)
        self.dy_spin.valueChanged.connect(self.on_r_params_t2_changed)
        self.r_min_spin.valueChanged.connect(self.on_r_params_t2_changed)
        self.r_max_spin.valueChanged.connect(self.on_r_params_t2_changed)
        self.edge_thresh_spin.valueChanged.connect(self.on_r_params_t2_changed)
        self.binary_thresh_spin.valueChanged.connect(self.on_r_params_t2_changed)
        self.use_binary_checkbox.stateChanged.connect(self.on_r_params_t2_changed)
        self.edge_direction_checkbox.stateChanged.connect(self.on_r_params_t2_changed)
        self.use_template_result_checkbox.stateChanged.connect(self.on_mode_change)

        # --- Find Button ---
        self.find_circle_btn = QPushButton("找圆心")
        self.find_circle_btn.clicked.connect(self.on_find_circle_clicked)
        layout.addRow(self.find_circle_btn)

        # --- History List ---
        layout.addRow(QLabel("圆心检测历史:"))
        self.history_list = QListWidget()
        layout.addRow(self.history_list)

        # --- Clear History Button ---
        self.clear_history_btn = QPushButton("清空历史")
        self.clear_history_btn.clicked.connect(self.history_list.clear)
        layout.addRow(self.clear_history_btn)

        # --- Save Circle Group ---
        save_group = QGroupBox("保存圆心")
        save_layout = QFormLayout()
        self.circle_name_input = QLineEdit()
        self.circle_name_input.setPlaceholderText("输入圆心名称")
        self.save_circle_btn = QPushButton("保存当前圆心")
        self.save_circle_btn.clicked.connect(self.on_save_circle_clicked)
        save_layout.addRow("名称:", self.circle_name_input)
        save_layout.addRow("", self.save_circle_btn)
        save_group.setLayout(save_layout)
        layout.addRow(save_group)

        # --- Connect Parameter Changes to Settings ---
        # These connections ensure that changes in the UI update the settings object
        self.dx_spin.valueChanged.connect(lambda v: self.settings.CIRCLE_FINDING.__setitem__('dx_offset', v))
        self.dy_spin.valueChanged.connect(lambda v: self.settings.CIRCLE_FINDING.__setitem__('dy_offset', v))
        self.binary_thresh_spin.valueChanged.connect(lambda v:self.settings.CIRCLE_FINDING.__setitem__( 'binary_threshold', v))
        self.use_binary_checkbox.stateChanged.connect(lambda s: self.settings.CIRCLE_FINDING.__setitem__( 'use_binary_for_ruler', s == Qt.Checked))
        self.edge_direction_checkbox.stateChanged.connect(lambda s:self.settings.CIRCLE_FINDING.__setitem__( 'detect_white_to_black', s == Qt.Checked))
        self.r_min_spin.valueChanged.connect(lambda v: self.settings.CIRCLE_FINDING.__setitem__('r_min', v))
        self.r_max_spin.valueChanged.connect(lambda v: self.settings.CIRCLE_FINDING.__setitem__('r_max', v))
        self.edge_thresh_spin.valueChanged.connect(lambda v: self.settings.CIRCLE_FINDING.__setitem__('edge_threshold', v))

        self.setLayout(layout)

    def on_mode_change(self, state):
        # Update session variable when checkbox state changes
        self.session.tab2_use_template_result = state == Qt.Checked
        print(f"Tab2 Mode changed to: {'Template-based (uses Tab1 ROI)' if self.session.tab2_use_template_result else 'Independent (uses Tab2 ROI)'}")
        # Trigger a preview update when mode changes
        self.on_r_params_t2_changed()

    def on_r_params_t2_changed(self):
        """Handles parameter changes and updates the preview."""
        if self.session.current_image is None:
            self.r_preview_label.setText("无图像")
            return

        # Get gray image
        gray_full = cv2.cvtColor(self.session.current_image, cv2.COLOR_BGR2GRAY) if len(
            self.session.current_image.shape) == 3 else self.session.current_image
        h_full, w_full = gray_full.shape

        # Determine center and ROI based on mode
        if self.session.tab2_use_template_result and self.session.last_match_center is not None:
            # Use template result center and Tab1 ROI
            cx_global = self.session.last_match_center[0] + self.dx_spin.value()
            cy_global = self.session.last_match_center[1] + self.dy_spin.value()
            roi_rect = self.session.selected_roi
        else:
            # Use independent Tab2 ROI
            roi_rect = self.session.tab2_roi_rect
            if roi_rect:
                x, y, w, h = roi_rect
                cx_global = x + w // 2 + self.dx_spin.value()
                cy_global = y + h // 2 + self.dy_spin.value()
            else:
                # Fallback to image center if no ROI is set
                cx_global = w_full // 2 + self.dx_spin.value()
                cy_global = h_full // 2 + self.dy_spin.value()

        # Clamp center to image bounds
        cx_global = max(0, min(w_full - 1, cx_global))
        cy_global = max(0, min(h_full - 1, cy_global))

        # Determine the region to pass to the preview function
        # If ROI is defined, crop the image; otherwise, use the full image around the center
        if roi_rect:
            x, y, w, h = roi_rect
            # Crop the image to the ROI
            patch = gray_full[y:y+h, x:x+w].copy()
            # Calculate center relative to the patch
            cx_patch = cx_global - x
            cy_patch = cy_global - y
            # Clamp patch center
            cx_patch = max(0, min(w - 1, cx_patch))
            cy_patch = max(0, min(h - 1, cy_patch))
            init_cx = cx_patch
            init_cy = cy_patch
        else:
            # If no ROI, use full image and global center
            patch = gray_full
            init_cx = cx_global
            init_cy = cy_global


        # Call the new preview method in CircleFinder
        debug_img = self.finder.preview_circle_detection_params(
            patch,
            init_cx=init_cx,
            init_cy=init_cy,
            r_min=self.r_min_spin.value(),
            r_max=self.r_max_spin.value(),
            edge_threshold=self.edge_thresh_spin.value(),
            detect_white_to_black=self.edge_direction_checkbox.isChecked(),
            binary_threshold=self.binary_thresh_spin.value(),
            use_binary=self.use_binary_checkbox.isChecked()
        )

        # Display the preview image
        self.show_image_on_label(self.r_preview_label, debug_img)


    def on_find_circle_clicked(self):
        if self.session.current_image is None:
            QMessageBox.warning(self, "警告", "没有图像！")
            return

        image = self.session.current_image
        init_cx, init_cy = None, None
        roi = None

        if self.session.tab2_use_template_result:
            if self.session.last_match_center is None:
                QMessageBox.warning(self, "警告", "未进行模板匹配或匹配失败！")
                return
            init_cx, init_cy = self.session.last_match_center
            # Use the main ROI associated with the template match result (Tab1 ROI)
            roi = self.session.selected_roi
        else:
            # Use independent ROI for Tab2
            roi = self.session.tab2_roi_rect

        # Get parameters from UI controls
        r_min = self.r_min_spin.value()
        r_max = self.r_max_spin.value()
        edge_threshold = self.edge_thresh_spin.value()
        detect_white_to_black = self.edge_direction_checkbox.isChecked()
        binary_threshold = self.binary_thresh_spin.value()
        use_binary = self.use_binary_checkbox.isChecked()

        # Call find_circle with UI parameters
        result = self.finder.find_circle(
            image,
            init_cx=init_cx,
            init_cy=init_cy,
            roi=roi,
            r_min=r_min,
            r_max=r_max,
            edge_threshold=edge_threshold,
            detect_white_to_black=detect_white_to_black,
            binary_threshold=binary_threshold,
            use_binary=use_binary
        )

        if result['found']:
            cx, cy = result['center']
            debug_img = result['debug_image'] # This is the full image debug result

            # Update session with the detected circle
            self.session.last_detected_circle = (cx, cy)

            # Show result on the result label
            if len(image.shape) == 3:
                display_img = image.copy()
            else:
                display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cv2.circle(display_img, (int(cx), int(cy)), 10, (0, 255, 0), 5)
            cv2.putText(display_img, f"({cx:.2f}, {cy:.2f})", (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            self.show_image_on_label(self.circle_result_label, display_img)

            # Add to history record
            record = f"Circle Found: ({cx:.2f}, {cy:.2f})"
            self.history_list.addItem(record)
            self.history_list.scrollToBottom()
            print(f"Circle found: {record}")

        else:
            debug_img = result['debug_image']
            self.show_image_on_label(self.circle_result_label, debug_img)
            print("Circle finding failed.")
            QMessageBox.warning(self, "失败", result['result_text'])


    def on_save_circle_clicked(self):
        name = self.circle_name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "警告", "请输入圆心名称！")
            return

        if self.session.last_detected_circle is None:
            QMessageBox.warning(self, "警告", "请先检测一个圆心！")
            return

        cx, cy = self.session.last_detected_circle

        # Assuming GeometryCalculator has a static method for saving
        # The exact implementation depends on how GeometryCalculator is structured
        # Here, we assume it updates the session's saved_circles dictionary
        try:
            from core.algorithms.geometry_calculator import GeometryCalculator
            success = GeometryCalculator.save_circle(self.session.saved_circles, name, cx, cy)
            if success:
                self.circle_name_input.clear()
                print(f"Circle '{name}' saved.")
                self.shape_saved.emit('circle', name)  # 或者 emit(name)
                # Optionally notify other parts of the UI
        except ImportError:
            print("Warning: GeometryCalculator not found, cannot save circle.")
        except AttributeError:
            print("Warning: GeometryCalculator.save_circle method not found.")


    def show_image_on_label(self, label, img):
        h, w = img.shape[:2]
        if img.ndim == 2:
            qimg = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ch = rgb.shape[2]
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            label.width(), label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(pixmap)