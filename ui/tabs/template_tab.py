# vision_system/ui/tabs/template_tab.py
from PySide2.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QPushButton, QLineEdit,
    QSpinBox, QDoubleSpinBox, QCheckBox, QListWidget, QComboBox, QMessageBox, QFrame
)
from PySide2.QtCore import Qt
from core.algorithms.template_matcher import TemplateMatcher
from config.settings import Settings
import cv2
from PySide2.QtCore import Signal
from PySide2.QtGui import QImage, QPixmap # 导入QImage, QPixmap用于显示OpenCV图像

class TemplateTab(QWidget):
    # Define signals
    template_loaded = Signal(str)  # Emits filename
    template_match_found = Signal(float, tuple, float)  # Emits (score, center, angle)

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.settings = Settings
        self.matcher = TemplateMatcher(self.settings)
        self.camera_view = None
        # --- MODIFY: Store template image for preview and manage multiple templates ---
        self.template_image_for_preview = None
        # 使用字典存储多个模板，键为模板名，值为模板图像(numpy array)
        self.saved_templates = {}
        # ---------------------------------------------------------
        self.init_ui()

    def set_camera_view_instance(self, camera_view_widget):
        self.camera_view = camera_view_widget # 假设 CameraViewWidget 有一个实例

    def init_ui(self):
        layout = QVBoxLayout()

        # --- Template Management Group ---
        template_group = QGroupBox("模板管理")
        template_layout = QFormLayout()
        self.template_name_input = QLineEdit()
        self.template_name_input.setPlaceholderText("输入模板名称")
        self.save_template_btn = QPushButton("保存模板")
        self.template_combo = QComboBox()
        self.delete_template_btn = QPushButton("删除模板")

        # --- ADD: Template Preview Label ---
        self.template_preview_label = QLabel()
        self.template_preview_label.setAlignment(Qt.AlignCenter)
        self.template_preview_label.setMinimumSize(150, 150)  # 设置最小尺寸
        self.template_preview_label.setMaximumHeight(150)    # 设置最大高度
        self.template_preview_label.setFrameStyle(QFrame.StyledPanel) # 添加边框
        # -----------------------------------

        template_layout.addRow("名称:", self.template_name_input)
        template_layout.addRow("", self.save_template_btn)
        template_layout.addRow("已保存模板:", self.template_combo)
        template_layout.addRow("", self.delete_template_btn)
        # --- ADD: Add preview row ---
        template_layout.addRow("模板预览:", self.template_preview_label)
        # ----------------------------
        template_group.setLayout(template_layout)
        layout.addWidget(template_group)

        # --- Parameters Group ---
        params_group = QGroupBox("匹配参数")
        params_layout = QFormLayout()

        # Canny thresholds (added from MV_tset3.py)
        self.canny_low_spin = QSpinBox()
        self.canny_low_spin.setRange(0, 255)
        self.canny_low_spin.setValue(self.settings.TEMPLATE_MATCHING['canny_low'])
        self.canny_high_spin = QSpinBox()
        self.canny_high_spin.setRange(0, 255)
        self.canny_high_spin.setValue(self.settings.TEMPLATE_MATCHING['canny_high'])
        params_layout.addRow("Canny Low:", self.canny_low_spin)
        params_layout.addRow("Canny High:", self.canny_high_spin)

        # Angle limits
        self.angle_min_spin = QSpinBox()
        self.angle_min_spin.setRange(-180, 180)
        self.angle_min_spin.setValue(self.settings.TEMPLATE_MATCHING['angle_min'])
        self.angle_max_spin = QSpinBox()
        self.angle_max_spin.setRange(-180, 180)
        self.angle_max_spin.setValue(self.settings.TEMPLATE_MATCHING['angle_max'])
        params_layout.addRow("角度最小:", self.angle_min_spin)
        params_layout.addRow("角度最大:", self.angle_max_spin)

        # Scale limits
        self.scale_min_spin = QDoubleSpinBox()
        self.scale_min_spin.setRange(0.0, 5.0)
        self.scale_min_spin.setSingleStep(0.1)
        self.scale_min_spin.setValue(self.settings.TEMPLATE_MATCHING['scale_min'])
        self.scale_max_spin = QDoubleSpinBox()
        self.scale_max_spin.setRange(0.0, 5.0)
        self.scale_max_spin.setSingleStep(0.1)
        self.scale_max_spin.setValue(self.settings.TEMPLATE_MATCHING['scale_max'])
        params_layout.addRow("尺度最小:", self.scale_min_spin)
        params_layout.addRow("尺度最大:", self.scale_max_spin)

        # Score threshold
        self.score_thresh_spin = QDoubleSpinBox()
        self.score_thresh_spin.setRange(0.0, 1.0)
        self.score_thresh_spin.setSingleStep(0.01)
        self.score_thresh_spin.setValue(self.settings.TEMPLATE_MATCHING['score_threshold'])
        params_layout.addRow("匹配阈值:", self.score_thresh_spin)

        # Offsets
        self.dx_offset_spin = QSpinBox()
        self.dx_offset_spin.setRange(-5000, 5000)
        self.dx_offset_spin.setValue(self.settings.TEMPLATE_MATCHING['dx_offset'])
        self.dy_offset_spin = QSpinBox()
        self.dy_offset_spin.setRange(-5000, 5000)
        self.dy_offset_spin.setValue(self.settings.TEMPLATE_MATCHING['dy_offset'])
        params_layout.addRow("偏移 dx:", self.dx_offset_spin)
        params_layout.addRow("偏移 dy:", self.dy_offset_spin)

        # Pyramid levels
        self.pyramid_levels_spin = QSpinBox()
        self.pyramid_levels_spin.setRange(1, 10)
        self.pyramid_levels_spin.setValue(self.settings.TEMPLATE_MATCHING['pyramid_levels'])
        params_layout.addRow("金字塔层级:", self.pyramid_levels_spin)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        # --- Match Buttons ---
        match_layout = QHBoxLayout()
        self.single_match_btn = QPushButton("单目标匹配")
        self.multi_match_btn = QPushButton("多目标匹配 (暂未实现)")
        self.multi_match_btn.setEnabled(False) # Disable for now
        match_layout.addWidget(self.single_match_btn)
        match_layout.addWidget(self.multi_match_btn)
        layout.addLayout(match_layout)

        # --- ADD: Match Result Preview Group ---
        result_group = QGroupBox("匹配结果预览")
        result_layout = QVBoxLayout()

        self.result_preview_label = QLabel()
        self.result_preview_label.setAlignment(Qt.AlignCenter)
        self.result_preview_label.setMinimumSize(300, 300)  # 设置最小尺寸
        self.result_preview_label.setFrameStyle(QFrame.StyledPanel) # 添加边框
        result_layout.addWidget(self.result_preview_label)

        result_group.setLayout(result_layout)
        layout.addWidget(result_group)
        # ---------------------------------------

        # --- History List ---
        layout.addWidget(QLabel("匹配历史:"))
        self.history_list = QListWidget()
        layout.addWidget(self.history_list)

        # --- Connect Signals ---
        self.save_template_btn.clicked.connect(self.on_save_template_clicked)
        self.delete_template_btn.clicked.connect(self.on_delete_template_clicked)
        self.template_combo.currentTextChanged.connect(self.on_template_selected_from_combo) # ADD: 监听下拉框选择变化
        self.single_match_btn.clicked.connect(self.on_single_match_clicked)
        # Update parameter values when changed
        self.canny_low_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('canny_low', v))
        self.canny_high_spin.valueChanged.connect( lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('canny_high', v))
        self.angle_min_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('angle_min', v))
        self.angle_max_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('angle_max', v))
        self.scale_min_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('scale_min', v))
        self.scale_max_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('scale_max', v))
        self.score_thresh_spin.valueChanged.connect( lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('score_threshold', v))
        self.dx_offset_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('dx_offset', v))
        self.dy_offset_spin.valueChanged.connect(lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('dy_offset', v))
        self.pyramid_levels_spin.valueChanged.connect( lambda v: self.settings.TEMPLATE_MATCHING.__setitem__('pyramid_levels', v))

        self.setLayout(layout)

    # --- ADD: Helper function to convert OpenCV image to QPixmap ---
    def cv_image_to_qpixmap(self, cv_image):
        """将OpenCV图像(BGR or GRAY)转换为QPixmap"""
        if cv_image is None:
            return QPixmap()

        # 确保图像是uint8类型
        cv_image = cv_image.astype('uint8')

        if len(cv_image.shape) == 3: # 彩色图 (BGR -> RGB)
            height, width, channel = cv_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(cv_image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        else: # 灰度图
            height, width = cv_image.shape
            bytes_per_line = width
            q_img = QImage(cv_image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)

        return QPixmap.fromImage(q_img)
    # ---------------------------------------------------------------

    # --- ADD: Function to update template preview ---
    def update_template_preview(self):
        """根据当前模板图像和Canny参数更新预览"""
        if self.template_image_for_preview is not None:
            # 使用当前界面上的Canny参数生成边缘图预览
            edges = cv2.Canny(
                self.template_image_for_preview,
                threshold1=self.canny_low_spin.value(),
                threshold2=self.canny_high_spin.value()
            )
            # 将灰度边缘图转为BGR以便于添加颜色标记
            preview_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            # 可选：画一个外框表示模板边界
            h, w = edges.shape
            cv2.rectangle(preview_bgr, (0, 0), (w - 1, h - 1), (0, 255, 0), 1)

            # 显示预览
            pixmap = self.cv_image_to_qpixmap(preview_bgr)
            self.template_preview_label.setPixmap(pixmap.scaled(
                self.template_preview_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            ))
        else:
            self.template_preview_label.setText("无模板")
    # ----------------------------------------------

    # --- ADD: Function to update result preview ---
    def update_result_preview(self, full_image, match_result):
        """在ROI图像上绘制匹配结果并更新预览"""
        if full_image is None:
            self.result_preview_label.setText("等待匹配结果...")
            return

        # 假设session中存储了当前选择的ROI信息
        roi = self.session.selected_roi  # [x, y, width, height]
        if roi is not None:
            # 根据ROI裁剪原图
            image = full_image[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]].copy()
        else:
            # 如果没有指定ROI，则使用整张图片
            image = full_image.copy()

        if len(image.shape) == 2: # 如果原图是灰度图，转为彩色图用于绘制
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if match_result['found']:
            # 注意：match_result中的center点是相对于整个图像的坐标，
            # 因此我们需要将其转换为相对于ROI的坐标
            cx_relative = match_result['center'][0] - roi[0]
            cy_relative = match_result['center'][1] - roi[1]
            angle = match_result['angle']
            scale = match_result['scale']
            score = match_result['score']

            # 绘制中心点
            cv2.circle(image, (int(cx_relative), int(cy_relative)), 5, (0, 255, 0), -1) # 绿色实心圆点
            # 绘制十字线
            line_length = 20
            cv2.line(image, (int(cx_relative) - line_length, int(cy_relative)), (int(cx_relative) + line_length, int(cy_relative)), (0, 255, 0), 2)
            cv2.line(image, (int(cx_relative), int(cy_relative) - line_length), (int(cx_relative), int(cy_relative) + line_length), (0, 255, 0), 2)

            # 绘制匹配信息文本
            text = f"Score: {score:.2f}, Angle: {angle:.1f}°, Scale: {scale:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            color = (0, 255, 255) # 黄色
            thickness = 1
            # 获取文本大小以放置背景矩形
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            # 绘制背景矩形
            cv2.rectangle(image, (int(cx_relative) - text_width // 2, int(cy_relative) - 10 - text_height - baseline),
                         (int(cx_relative) + text_width // 2, int(cy_relative) - 10 + baseline), (0, 0, 0), -1)
            # 绘制文字
            cv2.putText(image, text, (int(cx_relative) - text_width // 2, int(cy_relative) - 10), font, font_scale, color, thickness)

        else:
            # 匹配失败，显示提示文字
            h, w = image.shape[:2]
            text = "failed"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1
            color = (0, 0, 255) # 红色
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            org = ((w - text_width) // 2, h // 2)
            cv2.putText(image, text, org, font, font_scale, color, thickness)

        # 显示预览
        pixmap = self.cv_image_to_qpixmap(image)
        self.result_preview_label.setPixmap(pixmap.scaled(
            self.result_preview_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        ))
    # ----------------------------------------------

    def on_save_template_clicked(self):
        name = self.template_name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "警告", "请输入模板名称！")
            return
        if self.session.template_roi is None:
            QMessageBox.warning(self, "警告", "请先在相机视图中选择一个模板区域！")
            return
        roi_x, roi_y, roi_w, roi_h = self.session.template_roi
        if self.session.current_image is None:
            QMessageBox.warning(self, "警告", "当前没有图像来提取模板！")
            return

        # Crop the image based on the stored ROI
        current_img = self.session.current_image
        if roi_x + roi_w > current_img.shape[1] or roi_y + roi_h > current_img.shape[0]:
            QMessageBox.warning(self, "警告", "选定的ROI超出了当前图像边界！")
            return
        template_img = current_img[roi_y:roi_y + roi_h, roi_x:roi_x + roi_h] # 修正裁剪错误 roi_x + roi_w

        # Convert to grayscale if needed
        if len(template_img.shape) == 3:
            template_img = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)

        # --- MODIFY: Store the template in the dictionary and update combo box ---
        self.saved_templates[name] = template_img.copy() # 将模板图像存入字典
        self.template_image_for_preview = template_img.copy() # 更新预览图像
        self.update_template_preview() # 更新预览

        # 更新下拉框
        if name not in [self.template_combo.itemText(i) for i in range(self.template_combo.count())]:
            self.template_combo.addItem(name)
        self.template_combo.setCurrentText(name) # 设置刚保存的模板为当前选中项
        # ----------------------------------------------------

        print(f"Template '{name}' extracted and saved in memory.")

    def on_delete_template_clicked(self):
        current_name = self.template_combo.currentText()
        if current_name:
            # --- MODIFY: Remove from dictionary and combo box ---
            del self.saved_templates[current_name] # 从字典中删除模板
            self.template_combo.removeItem(self.template_combo.findText(current_name)) # 从下拉框中移除
            # 如果下拉框为空，清空预览和session中的模板
            if self.template_combo.count() == 0:
                self.template_image_for_preview = None
                self.update_template_preview()
                # 注意：这里不清空 session.selected_template_image，因为匹配时会根据选择的模板更新它
            else:
                # 删除后，如果还有其他模板，自动选择下一个或上一个
                # 这里简单处理，如果删除的是当前项，就选第一个
                if self.template_combo.currentIndex() == -1 and self.template_combo.count() > 0:
                     self.template_combo.setCurrentIndex(0)
            # ----------------------------------------------------

            print(f"Template '{current_name}' deleted.")

    # --- ADD: Function called when a template is selected from the combo box ---
    def on_template_selected_from_combo(self, selected_name):
        """当下拉框选择改变时，加载对应的模板图像到预览和session中"""
        if selected_name in self.saved_templates:
            # 将选中的模板图像加载到预览变量
            self.template_image_for_preview = self.saved_templates[selected_name].copy()
            # 更新预览
            self.update_template_preview()
            # 将选中的模板图像加载到session中，供匹配使用
            self.session.selected_template_image = self.saved_templates[selected_name].copy()
            print(f"Loaded template '{selected_name}' for matching.")
        else:
            # 如果选择的是无效项（例如删除后）
            self.template_image_for_preview = None
            self.session.selected_template_image = None
            self.update_template_preview()
            print("No template selected or loaded.")
    # -------------------------------------------------------------------------

    def on_single_match_clicked(self):
        if self.session.current_image is None:
            QMessageBox.warning(self, "警告", "没有图像！")
            return
        # --- MODIFY: Check if a template is loaded via the combo box selection ---
        if self.session.selected_template_image is None:
             QMessageBox.warning(self, "警告", "没有加载模板！请选择一个已保存的模板。")
             return
        # -----------------------------------------------------------------------

        image = self.session.current_image
        # --- MODIFY: Use the template loaded by the combo box selection ---
        template = self.session.selected_template_image
        # ------------------------------------------------------------------
        # Use the selected ROI (which limits the search area for the template)
        roi = self.session.selected_roi # This is the ROI from Tab1

        result = self.matcher.find_best_match(image, template, roi)

        # --- UPDATE: Call update_result_preview after matching ---
        self.update_result_preview(image, result)
        # --------------------------------------------------------

        if result['found']:
            cx, cy = result['center']
            angle = result['angle']
            scale = result['scale']
            score = result['score']
            time_ms = result['time_ms']

            if roi is not None:
                global_cx = cx
                global_cy = cy
            else:
                global_cx = cx
                global_cy = cy

            self.session.last_match_center = (global_cx, global_cy)

            # Add to history
            record = f"Match Found: ({global_cx:.2f}, {global_cy:.2f}) | Angle: {angle:.2f}° | Scale: {scale:.2f} | Score: {score:.2f} | Time: {time_ms:.2f}ms"
            self.history_list.addItem(record)
            self.history_list.scrollToBottom()
            print(f"Match successful: {record}")
        else:
            time_ms = result['time_ms']
            record = f"Match Failed | Time: {time_ms:.2f}ms"
            self.history_list.addItem(record)
            self.history_list.scrollToBottom()
            print(f"Match failed: {record}")

        self.canny_low_spin.valueChanged.connect(self.update_template_preview)
        self.canny_high_spin.valueChanged.connect(self.update_template_preview)
        # -----------------------------------------------------------------------