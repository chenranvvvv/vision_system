
# vision_system/ui/tabs/line_tab.py
from core.algorithms.line_finder import LineFinder
from PySide2.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox, QListWidget, QMessageBox)
from PySide2.QtCore import Qt
from config.settings import Settings # Assuming settings are loaded here
import cv2
from PySide2.QtGui import QImage, QPixmap
from ui.widgets.camera_view import CameraViewWidget
from PySide2.QtCore import Signal # 导入 Signal
class LineTab(QWidget):
    shape_saved = Signal(str, str)  # 例如：(shape_type, name)，或 (name,)
    # 初始化LineTab界面，接收会话对象作为参数
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.settings = Settings
        self.camera_view_widget = CameraViewWidget # 接收 CameraViewWidget 实例作为参数
        self.finder = LineFinder(self.settings)
        self.init_ui()

        # --- 添加：用于设置 camera_view 实例的方法 ---
    def set_camera_view_instance(self, camera_view_widget):
        self.camera_view = camera_view_widget
    # 设置用户界面
    def init_ui(self):
        layout = QFormLayout()

        # --- Preview Label ---
        # 添加直线预览标签
        self.line_preview_label = QLabel("找线预览")
        self.line_preview_label.setFixedSize(300, 300)
        layout.addRow("预览", self.line_preview_label)

        # --- Parameters Group ---
        # 设置直线检测参数界面
        params_layout = QFormLayout()

        # Offsets
        # 设置起点偏移参数
        self.dx_line_spin = QSpinBox()
        self.dx_line_spin.setRange(-5000, 5000)
        self.dx_line_spin.setValue(self.settings.LINE_FINDING['dx_offset'])
        self.dy_line_spin = QSpinBox()
        self.dy_line_spin.setRange(-5000, 5000)
        self.dy_line_spin.setValue(self.settings.LINE_FINDING['dy_offset'])
        params_layout.addRow("起点偏移 dx:", self.dx_line_spin)
        params_layout.addRow("起点偏移 dy:", self.dy_line_spin)

        # Line Angle
        # 设置直线角度参数
        self.angle_line_spin = QDoubleSpinBox()
        self.angle_line_spin.setRange(-180, 180)
        self.angle_line_spin.setSingleStep(1)
        self.angle_line_spin.setValue(self.settings.LINE_FINDING['angle_deg'])
        params_layout.addRow("直线方向 (角度):", self.angle_line_spin)

        # Scan Parameters
        # 设置扫描参数
        self.scan_length_spin = QSpinBox()
        self.scan_length_spin.setRange(0, 2000)
        self.scan_length_spin.setValue(self.settings.LINE_FINDING['scan_length'])
        self.num_scan_lines_spin = QSpinBox()
        self.num_scan_lines_spin.setRange(3, 50)
        self.num_scan_lines_spin.setValue(self.settings.LINE_FINDING['num_scan_lines'])
        self.scan_spacing_spin = QDoubleSpinBox()
        self.scan_spacing_spin.setRange(1, 100)
        self.scan_spacing_spin.setSingleStep(1)
        self.scan_spacing_spin.setValue(self.settings.LINE_FINDING['scan_spacing'])
        params_layout.addRow("扫描长度:", self.scan_length_spin)
        params_layout.addRow("扫描线数量:", self.num_scan_lines_spin)
        params_layout.addRow("扫描线间距:", self.scan_spacing_spin)

        # Edge Polarity Checkbox
        # 设置边缘极性复选框
        self.edge_polarity_checkbox = QCheckBox("检测白到黑边缘")
        self.edge_polarity_checkbox.setChecked(self.settings.LINE_FINDING['edge_polarity_white_to_black'])
        params_layout.addRow("", self.edge_polarity_checkbox)

        # Edge Threshold
        # 设置边缘阈值
        self.edge_thresh_line_spin = QSpinBox()
        self.edge_thresh_line_spin.setRange(1, 255)
        self.edge_thresh_line_spin.setValue(self.settings.LINE_FINDING['edge_threshold'])
        params_layout.addRow("边缘梯度阈值:", self.edge_thresh_line_spin)

        # Mode Toggle (Simulated with a checkbox for simplicity)
        # 设置模式切换复选框
        self.use_template_result_checkbox = QCheckBox("使用模板匹配结果作为起点 (Tab1 ROI)")
        self.use_template_result_checkbox.setChecked(self.session.tab3_use_template_result)
        params_layout.addRow("", self.use_template_result_checkbox)

        layout.addRow(QGroupBox("参数", self, layout=params_layout))

        # --- Find Button ---
        # 添加查找直线按钮
        self.find_line_btn = QPushButton("查找直线")
        self.find_line_btn.clicked.connect(self.on_find_line_clicked)
        layout.addRow(self.find_line_btn)

        # --- Result Text ---
        # 显示检测结果文本
        self.line_result_text = QLabel("未检测")
        layout.addRow("检测结果:", self.line_result_text)

        # --- Distance Calculation Section ---
        # 设置点到直线距离计算界面
        layout.addRow(QLabel("--- 点到直线距离计算 ---"))

        # Point coordinates
        # 添加点坐标输入框
        dist_coord_layout = QHBoxLayout()
        self.dist_x_spin = QDoubleSpinBox()
        self.dist_x_spin.setRange(-2000, 3000)
        self.dist_x_spin.setDecimals(1)
        self.dist_x_spin.setValue(0.0)
        self.dist_y_spin = QDoubleSpinBox()
        self.dist_y_spin.setRange(-2000, 3000)
        self.dist_y_spin.setDecimals(1)
        self.dist_y_spin.setValue(0.0)
        dist_coord_layout.addWidget(QLabel("点 X:"))
        dist_coord_layout.addWidget(self.dist_x_spin)
        dist_coord_layout.addWidget(QLabel("点 Y:"))
        dist_coord_layout.addWidget(self.dist_y_spin)
        layout.addRow(dist_coord_layout)

        # Calculate Distance Button
        # 添加计算点到直线距离按钮
        self.calc_dist_btn = QPushButton("计算点到直线距离")
        self.calc_dist_btn.clicked.connect(self.on_calc_dist_clicked)
        layout.addRow(self.calc_dist_btn)

        # Distance Result Label
        # 显示距离计算结果
        self.distance_result_label = QLabel("未计算")
        layout.addRow("距离结果 (像素):", self.distance_result_label)

        # --- Save Line Group ---
        # 设置保存直线界面
        save_group = QGroupBox("保存直线")
        save_layout = QFormLayout()
        self.line_name_input = QLineEdit()
        self.line_name_input.setPlaceholderText("输入直线名称")
        self.save_line_btn = QPushButton("保存当前直线")
        self.save_line_btn.clicked.connect(self.on_save_line_clicked)
        save_layout.addRow("名称:", self.line_name_input)
        save_layout.addRow("", self.save_line_btn)
        save_group.setLayout(save_layout)
        layout.addRow(save_group)

        # --- Connect Parameter Changes ---
        # 连接参数变化信号到槽函数
        self.dx_line_spin.valueChanged.connect(lambda v: self.settings.LINE_FINDING.__setitem__( 'dx_offset', v))
        self.dy_line_spin.valueChanged.connect(lambda v:self.settings.LINE_FINDING.__setitem__( 'dy_offset', v))
        self.angle_line_spin.valueChanged.connect(lambda v: self.settings.LINE_FINDING.__setitem__( 'angle_deg', v))
        self.scan_length_spin.valueChanged.connect(lambda v: self.settings.LINE_FINDING.__setitem__('scan_length', v))
        self.num_scan_lines_spin.valueChanged.connect(lambda v:self.settings.LINE_FINDING.__setitem__( 'num_scan_lines', v))
        self.scan_spacing_spin.valueChanged.connect(lambda v: self.settings.LINE_FINDING.__setitem__( 'scan_spacing', v))
        self.edge_polarity_checkbox.stateChanged.connect(lambda s: self.settings.LINE_FINDING.__setitem__( 'edge_polarity_white_to_black', s == Qt.Checked))
        self.edge_thresh_line_spin.valueChanged.connect(lambda v: self.settings.LINE_FINDING.__setitem__( 'edge_threshold', v))
        self.use_template_result_checkbox.stateChanged.connect(self.on_mode_change)

        self.setLayout(layout)

    # 处理模式切换事件
    def on_mode_change(self, state):
        self.session.tab3_use_template_result = state == Qt.Checked
        print(f"Tab3 Mode changed to: {'Template-based (uses Tab1 ROI)' if self.session.tab3_use_template_result else 'Independent (uses Tab3 ROI)'}")

    # 处理查找直线事件
    def on_find_line_clicked(self):
        if self.session.tab3_use_template_result:
            if self.session.last_match_center is None:
                QMessageBox.warning(self, "警告", "未进行模板匹配或匹配失败！")
                return
            start_x, start_y = self.session.last_match_center
            roi = self.session.selected_roi
        else:
            # 获取 CameraViewWidget 中选定的 tab3_roi_rect
            roi = self.session.tab3_roi_rect

        if roi is None:
            QMessageBox.warning(self, "警告", "请选择一个有效的 ROI 区域！")
            return

        image = self.session.current_image
        if image is None:
            QMessageBox.warning(self, "警告", "没有图像！请检查相机连接并确保图像已加载。")
            print("No current image found in session.current_image.")
            return

        result = self.finder.find_line(image, start_x=None, start_y=None, roi=roi)

        self.show_image_on_label(self.line_preview_label, result['debug_image'])

        self.line_result_text.setText(result['result_text'])

        if result['found']:
            line_params = result['line_params']
            self.session.last_fitted_line = line_params
            self.calc_dist_btn.setEnabled(True)
            print(f"Line found and saved: {line_params}")
        else:
            self.session.last_fitted_line = None
            self.calc_dist_btn.setEnabled(False)
            print("Line finding failed.")

    # 处理计算点到直线距离事件
    def on_calc_dist_clicked(self):
        if self.session.last_fitted_line is None:
            QMessageBox.warning(self, "警告", "请先拟合一条直线！")
            return

        vx, vy, x0, y0 = self.session.last_fitted_line
        px = self.dist_x_spin.value()
        py = self.dist_y_spin.value()
        distance = abs((px - x0) * vy - (py - y0) * vx)
        self.distance_result_label.setText(f"{distance:.2f}")
        print(f"Point ({px}, {py}) to line distance: {distance:.2f} pixels")

    # 处理保存直线事件
    def on_save_line_clicked(self):
        name = self.line_name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "警告", "请输入直线名称！")
            return
        if self.session.last_fitted_line is None:
            QMessageBox.warning(self, "警告", "请先拟合一条直线！")
            return

        vx, vy, x0, y0 = self.session.last_fitted_line
        from core.algorithms.geometry_calculator import GeometryCalculator
        success = GeometryCalculator.save_line(self.session.saved_lines, name, vx, vy, x0, y0)
        if success:
            self.line_name_input.clear()
            print(f"Line '{name}' saved.")
            self.shape_saved.emit('line', name)

    # 将图像显示在标签上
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