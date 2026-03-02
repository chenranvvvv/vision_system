# vision_system/ui/widgets/camera_view.py
# 文件注释：指定文件路径和用途

from PySide2.QtWidgets import QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton
# 从 PySide2.QtWidgets 模块导入必要的 UI 控件类。
# QWidget: 所有用户界面对象的基类。
# QLabel: 用于显示文本或图片的标签控件。
# QVBoxLayout: 垂直布局管理器。
# QHBoxLayout: 水平布局管理器。
# QPushButton: 按钮控件。

from PySide2.QtGui import QPixmap, QPainter, QPen, QImage, QBrush, QColor
# 从 PySide2.QtGui 模块导入绘图相关的类。
# QPixmap: 用于在屏幕上显示图像的类，适合用于 QLabel。
# QPainter: 用于绘制图形、文本、图像等的类。
# QPen: 用于定义线条的颜色、宽度等属性。
# QImage: 用于处理图像数据的类，便于与 NumPy 数组转换。
# QBrush: 用于定义填充颜色或图案的类。

from PySide2.QtCore import Qt, QPoint, QRect, QTimer
# 从 PySide2.QtCore 模块导入核心类和枚举。
# Qt: 包含各种枚举值，如按键、对齐方式、鼠标按钮等。
# QPoint: 表示二维坐标点 (x, y)。
# QRect: 表示一个矩形区域 (x, y, width, height)。
# QTimer: 用于定时触发事件的类。

import numpy as np
import cv2  # Import OpenCV for drawing functions


# 导入 NumPy 库，用于处理图像数据（通常以 numpy 数组形式存储）。
# 导入 OpenCV，用于在图像上绘制矩形。

class CameraViewWidget(QWidget):
    # 定义 CameraViewWidget 类，继承自 PySide2 的 QWidget。这是一个自定义的 UI 控件。

    def __init__(self, session):
        # 定义构造函数，接收一个 session 对象作为参数。
        super().__init__()
        # 调用父类 QWidget 的构造函数，完成基础初始化。

        self.session = session
        # 保存传入的 session 对象，以便在本 Widget 中可以访问和修改 session 数据。

        # Layout
        # 布局相关代码。
        layout = QVBoxLayout()
        # 创建一个垂直布局管理器。
        self.setLayout(layout)
        # 将此布局设置为当前 Widget 的主布局。

        # Image Label
        # 图像显示标签相关代码。
        self.image_label = QLabel()
        # 创建一个 QLabel 实例，用于显示相机捕获的图像。
        self.image_label.setAlignment(Qt.AlignCenter)  # Center the image
        self.image_label.setAttribute(Qt.WA_OpaquePaintEvent, False)  # 允许透明绘制 (可选)
        self.image_label.setAttribute(Qt.WA_NoSystemBackground, True)  # 不绘制系统背景 (可选)
        # 设置标签内的图像或文本居中对齐。
        layout.addWidget(self.image_label)
        # 将图像标签添加到主垂直布局中。

        # Interaction Controls
        # 交互控制按钮相关代码。
        controls_layout = QHBoxLayout()
        # 创建一个水平布局管理器，用于放置按钮。
        self.select_roi_btn = QPushButton("选择 ROI (Tab1)")
        # 创建第一个按钮，用于启动 Tab1 的 ROI 选择模式。
        self.select_template_btn = QPushButton("选择模板 (Tab1)")
        # 创建第二个按钮，用于启动 Tab1 的模板选择模式。
        self.clear_selection_btn = QPushButton("清除选择 (Tab1)")
        # 创建第三个按钮，用于清除 Tab1 的 ROI 或模板选择。

        # --- New Buttons for Tab2 and Tab3 ROIs ---
        # 为 Tab2 和 Tab3 添加 ROI 选择和清除按钮。
        self.select_tab2_roi_btn = QPushButton("选择 ROI (Tab2)")
        # 创建按钮，用于启动 Tab2 的 ROI 选择模式。
        self.select_tab3_roi_btn = QPushButton("选择 ROI (Tab3)")
        # 创建按钮，用于启动 Tab3 的 ROI 选择模式。
        self.clear_tab2_roi_btn = QPushButton("清除 ROI (Tab2)")
        # 创建按钮，用于清除 Tab2 的 ROI 选择。
        self.clear_tab3_roi_btn = QPushButton("清除 ROI (Tab3)")
        # 创建按钮，用于清除 Tab3 的 ROI 选择。

        controls_layout.addWidget(self.select_roi_btn)
        # 将按钮添加到水平布局。
        controls_layout.addWidget(self.select_template_btn)
        controls_layout.addWidget(self.clear_selection_btn)
        controls_layout.addWidget(self.select_tab2_roi_btn)
        controls_layout.addWidget(self.clear_tab2_roi_btn)
        controls_layout.addWidget(self.select_tab3_roi_btn)
        controls_layout.addWidget(self.clear_tab3_roi_btn)

        layout.addLayout(controls_layout)
        # 将包含按钮的水平布局添加到主垂直布局中。

        # --- Interaction State Variables ---
        # 交互状态变量，用于跟踪 ROI 选择过程。
        # 使用新的状态变量来替代旧的 self.interaction_mode, self.begin_point, self.end_point, self.is_drawing
        self.drawing_mode = None  # 'ROI', 'TEMPLATE', 'TAB2_ROI', 'TAB3_ROI', or None
        # 当前的交互模式，可以是 'ROI', 'TEMPLATE', 'TAB2_ROI', 'TAB3_ROI' 或 None。
        self.start_point = QPoint()  # Points relative to the QLabel's coordinate system
        # ROI 选择的起始点，相对于 image_label 的坐标系。
        self.end_point = QPoint()
        # ROI 选择的结束点，相对于 image_label 的坐标系。
        self.is_drawing = False
        # 布尔标志，表示当前是否正在进行 ROI 选择操作（鼠标按下并移动）。

        # --- Temporary Frame Storage for Drawing ---
        # 用于在拖拽过程中绘制临时矩形的临时帧和坐标
        self.temp_frame = None  # 存储开始拖拽时的原始帧
        self.temp_coords = None  # 存储起始坐标

        # Connect signals
        # 信号槽连接，将按钮点击事件连接到对应的处理方法。
        self.select_roi_btn.clicked.connect(lambda: self.enter_mode('ROI'))
        # 当 '选择 ROI (Tab1)' 按钮被点击时，调用 enter_mode 方法并将模式设为 'ROI'。
        self.select_template_btn.clicked.connect(lambda: self.enter_mode('TEMPLATE'))
        # 当 '选择模板 (Tab1)' 按钮被点击时，调用 enter_mode 方法并将模式设为 'TEMPLATE'。
        self.clear_selection_btn.clicked.connect(self.clear_selection)
        # 当 '清除选择 (Tab1)' 按钮被点击时，调用 clear_selection 方法。
        self.select_tab2_roi_btn.clicked.connect(lambda: self.enter_mode('TAB2_ROI'))
        # 当 '选择 ROI (Tab2)' 按钮被点击时，调用 enter_mode 方法并将模式设为 'TAB2_ROI'。
        self.select_tab3_roi_btn.clicked.connect(lambda: self.enter_mode('TAB3_ROI'))
        # 当 '选择 ROI (Tab3)' 按钮被点击时，调用 enter_mode 方法并将模式设为 'TAB3_ROI'。
        self.clear_tab2_roi_btn.clicked.connect(self.clear_tab2_roi)
        # 当 '清除 ROI (Tab2)' 按钮被点击时，调用 clear_tab2_roi 方法。
        self.clear_tab3_roi_btn.clicked.connect(self.clear_tab3_roi)
        # 当 '清除 ROI (Tab3)' 按钮被点击时，调用 clear_tab3_roi 方法。

        # Mouse events - Attach to the image label
        # 鼠标事件处理，将事件处理器附加到 image_label 上。
        # 注意：我们不再需要重写 image_label 的 mousePressEvent 等方法，
        # 因为我们现在可以直接在 CameraViewWidget 上捕获鼠标事件。
        # 为了让 CameraViewWidget 能接收到鼠标事件，我们需要 focusPolicy
        self.setFocusPolicy(Qt.StrongFocus)  # 或者 ClickFocus
        # 但是，为了方便，我们将事件处理直接绑定到 image_label，因为它占据了主要空间
        self.image_label.mousePressEvent = self.mousePressEvent
        self.image_label.mouseMoveEvent = self.mouseMoveEvent
        self.image_label.mouseReleaseEvent = self.mouseReleaseEvent

        # Timer for updating image (if camera is active)
        # 定时器，用于定期更新显示的图像。
        self.timer = QTimer()
        # 创建一个 QTimer 实例。
        self.timer.timeout.connect(self.update_display)
        # 将定时器的 timeout 信号连接到 update_display 方法。每当定时器超时时，就会调用 update_display。
        self.timer.start(30)  # ～33 FPS
        # 启动定时器，每隔 30 毫秒触发一次 timeout 信号，大约每秒更新 33 次图像 (1000ms / 30ms ≈ 33.3 FPS)。

    def enter_mode(self, mode):
        """Enter a specific drawing mode."""
        print(f"Entering mode: {mode}")
        self.drawing_mode = mode
        self.is_drawing = False  # Reset drawing state
        # Note: We don't call self.update() here because we're not using paintEvent for drawing anymore

    def clear_selection(self):
        # 定义清除 Tab1 选择的方法。
        """Clear the main ROI or Template selection."""
        # 方法的文档字符串。
        self.session.selected_roi = None
        # 从 session 中清除 Tab1 的 ROI 选择。
        self.session.selected_template_image = None
        # 从 session 中清除 Tab1 的模板图像。
        self.reset_drawing_state()
        # 重置绘制状态。
        print("Main selection cleared.")

    def clear_tab2_roi(self):
        # 定义清除 Tab2 ROI 的方法。
        """Clear the Tab2 ROI."""
        # 方法的文档字符串。
        self.session.tab2_roi_rect = None
        # 从 session 中清除 Tab2 的 ROI。
        print("Tab2 ROI cleared.")

    def clear_tab3_roi(self):
        # 定义清除 Tab3 ROI 的方法。
        """Clear the Tab3 ROI."""
        # 方法的文档字符串。
        self.session.tab3_roi_rect = None
        # 从 session 中清除 Tab3 的 ROI。
        print("Tab3 ROI cleared.")

    def reset_drawing_state(self):
        """Reset all drawing-related states."""
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.is_drawing = False
        self.drawing_mode = None
        self.temp_frame = None
        self.temp_coords = None

    def mousePressEvent(self, event):
        # 定义处理鼠标按下事件的方法。
        """Handle mouse press event."""
        # 方法的文档字符串。
        if event.button() == Qt.LeftButton and self.drawing_mode in ['ROI', 'TEMPLATE', 'TAB2_ROI', 'TAB3_ROI']:
            # 检查按下的是否为左键，并且当前有有效的交互模式。
            label_pos = self.image_label.mapFromParent(event.pos())
            # 将事件的全局坐标转换为相对于 image_label 的坐标。
            if self.image_label.rect().contains(label_pos):
                # 检查鼠标点击位置是否在 image_label 的矩形区域内。
                self.start_point = label_pos
                # 记录起始点。
                self.end_point = label_pos
                # 初始结束点与起始点相同。
                self.is_drawing = True
                # 标记开始绘制。
                # --- Start Drawing Logic ---
                # Save the current frame and coordinates when drawing starts
                if self.session.current_image is not None:
                    self.temp_frame = self.session.current_image.copy()
                    # Store the label coordinates for mapping back to image
                    self.temp_coords = (self.start_point, None)
                    print(f"Saved temp frame and start point: {self.start_point}")

    def mouseMoveEvent(self, event):
        # 定义处理鼠标移动事件的方法。
        """Handle mouse move event."""
        # 方法的文档字符串。
        if self.is_drawing:
            # 如果正在进行绘制（鼠标已按下）。
            label_pos = self.image_label.mapFromParent(event.pos())
            # 将当前鼠标位置转换为相对于 image_label 的坐标。
            # Ensure the point stays within the label bounds
            # 确保坐标点不超出 image_label 的边界。
            clamped_x = max(self.image_label.rect().left(), min(label_pos.x(), self.image_label.rect().right()))
            # 将 x 坐标限制在 [label_left, label_right] 范围内。
            clamped_y = max(self.image_label.rect().top(), min(label_pos.y(), self.image_label.rect().bottom()))
            # 将 y 坐标限制在 [label_top, label_bottom] 范围内。
            self.end_point = QPoint(clamped_x, clamped_y)
            # 更新结束点。
            # --- Do NOT draw here anymore ---
            # We no longer draw the temporary rectangle in mouseMoveEvent.
            # Instead, let update_display handle it on every timer tick.
            # This ensures consistent scaling and avoids flicker issues.

    def mouseReleaseEvent(self, event):
        # 定义处理鼠标释放事件的方法。
        """Handle mouse release event."""
        # 方法的文档字符串。
        if event.button() == Qt.LeftButton and self.is_drawing:
            # 检查释放的是否为左键，并且之前确实在进行绘制。
            label_pos = self.image_label.mapFromParent(event.pos())
            # 将最终的鼠标位置转换为相对于 image_label 的坐标。
            # Ensure the final point is also clamped
            # 确保最终的坐标点也在边界内。
            clamped_x = max(self.image_label.rect().left(), min(label_pos.x(), self.image_label.rect().right()))
            clamped_y = max(self.image_label.rect().top(), min(label_pos.y(), self.image_label.rect().bottom()))
            self.end_point = QPoint(clamped_x, clamped_y)

            # Calculate the actual ROI coordinates relative to the original image dimensions
            # 计算相对于原始图像尺寸的实际 ROI 坐标。
            # Map label coordinates back to image coordinates using the saved frame
            p1 = self.map_label_to_image(self.temp_coords[0].x(), self.temp_coords[0].y())
            p2 = self.map_label_to_image(clamped_x, clamped_y)
            if p1 is not None and p2 is not None:
                x1, y1 = p1
                x2, y2 = p2

                # Ensure x1,y1 is top-left and x2,y2 is bottom-right
                # 确保 (x1, y1) 是左上角，(x2, y2) 是右下角。
                roi_x = min(x1, x2)
                # ROI 的 x 坐标。
                roi_y = min(y1, y2)
                # ROI 的 y 坐标。
                roi_w = abs(x2 - x1)
                # ROI 的宽度。
                roi_h = abs(y2 - y1)
                # ROI 的高度。

                # Validate ROI dimensions
                # 验证 ROI 的尺寸是否有效。
                if roi_w > 5 and roi_h > 5:  # Minimum size check
                    print(f"Selected {self.drawing_mode}: ({roi_x}, {roi_y}, {roi_w}, {roi_h})")
                    # 打印选择的 ROI 信息。
                    if self.drawing_mode == 'ROI':
                        # 如果当前模式是 ROI。
                        self.session.selected_roi = (roi_x, roi_y, roi_w, roi_h)
                        if self.session.current_image is not None:
                            gray = cv2.cvtColor(self.session.current_image, cv2.COLOR_BGR2GRAY) if len(
                                self.session.current_image.shape) == 3 else self.session.current_image
                            self.session.selected_template_roi = gray[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w].copy()
                        # 将计算出的 ROI 坐标保存到 session 中。
                    elif self.drawing_mode == 'TEMPLATE':
                        # 先将 ROI 坐标暂时保存到 session.selected_roi。稍后 TemplateTab 会自己提取图像数据。
                        self.session.template_roi = (roi_x, roi_y, roi_w, roi_h)
                        if self.session.current_image is not None:
                            gray = cv2.cvtColor(self.session.current_image, cv2.COLOR_BGR2GRAY) if len(
                                self.session.current_image.shape) == 3 else self.session.current_image
                            self.session.selected_template_image = gray[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w].copy()
                    elif self.drawing_mode == 'TAB2_ROI':
                        # 如果当前模式是 TAB2_ROI。
                        self.session.tab2_roi_rect = (roi_x, roi_y, roi_w, roi_h)
                        # 将计算出的 ROI 坐标保存到 session 中。
                    elif self.drawing_mode == 'TAB3_ROI':
                        # 如果当前模式是 TAB3_ROI。
                        self.session.tab3_roi_rect = (roi_x, roi_y, roi_w, roi_h)
                        # 将计算出的 ROI 坐标保存到 session 中。
                else:
                    print(f"Selected area for {self.drawing_mode} is too small.")

            # Stop drawing and reset states
            self.is_drawing = False
            # Reset temporary variables after release
            self.temp_frame = None
            self.temp_coords = None
            # Reset drawing mode after successful operation (optional, might want to keep it if you want to re-select easily)
            # self.drawing_mode = None # Uncomment if you want to exit the mode after selection
            # Update display to show the saved ROI (this happens in update_display)
            # self.update() # No longer needed for drawing, but might be for layout updates if any

    def map_label_to_image(self, label_x, label_y):
        """
        Maps coordinates from the QLabel's coordinate system to the original image's coordinate system.
        Assumes the image in session.current_image is scaled to fit the QLabel while keeping aspect ratio.
        """
        if self.session.current_image is None:
            return None
        img_h, img_w = self.session.current_image.shape[:2]
        label_w = self.image_label.width()
        label_h = self.image_label.height()

        if label_w <= 0 or label_h <= 0:
            return None

        # Calculate scale factor and offsets, same as in update_display
        scale = min(label_w / img_w, label_h / img_h)
        offset_x = (label_w - img_w * scale) / 2
        offset_y = (label_h - img_h * scale) / 2

        # Check if click is within the image area on the label
        if not (offset_x <= label_x < offset_x + img_w * scale and
                offset_y <= label_y < offset_y + img_h * scale):
            return None

        # Map label coordinates back to image coordinates
        img_x = (label_x - offset_x) / scale
        img_y = (label_y - offset_y) / scale

        # Clamp to image bounds
        return int(max(0, min(img_x, img_w - 1))), int(max(0, min(img_y, img_h - 1)))

    def update_display(self):
        # 定义更新显示图像的方法。
        latest_frame = self.session.camera.get_latest_frame()
        # 从 session 的 camera 对象获取最新的图像帧。
        if latest_frame is not None:
            # 检查是否成功获取到了图像帧。
            # Convert numpy array to QImage
            # 将 NumPy 数组转换为 QImage。
            height, width, channel = latest_frame.shape
            # 获取图像的高、宽、通道数。
            bytes_per_line = 3 * width
            # 计算每行的字节数 (对于 RGB888 格式，每个像素 3 字节)。
            q_img = QImage(latest_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            # 创建 QImage 对象。rgbSwapped() 是因为 NumPy 通常是 BGR，而 QImage 默认是 RGB，需要交换 R 和 B。

            self.session.current_image = latest_frame.copy()  # Ensure session.current_image is updated
            # 将图像帧复制一份并更新到 session 中，确保其他部分能访问到最新图像。

            # Create pixmap and set it to label
            # Create a copy of the frame for potential drawing
            display_frame = latest_frame.copy()

            # --- Draw Saved ROIs (if not currently drawing) OR Draw Temporary ROI (if drawing) ---
            # This is the key change: handle drawing logic here based on state
            if self.is_drawing and self.temp_frame is not None and self.temp_coords[0] is not None:
                # We are currently drawing, so draw the temporary rectangle on the saved frame
                temp_display = self.temp_frame.copy()
                # Map label coordinates to image coordinates
                p1 = self.map_label_to_image(self.temp_coords[0].x(), self.temp_coords[0].y())  # Use start point
                p2 = self.map_label_to_image(self.end_point.x(),
                                             self.end_point.y())  # Use current end point (updated in mouseMoveEvent)

                if p1 is not None and p2 is not None:
                    # Determine color based on current mode
                    if self.drawing_mode == 'ROI':
                        color = (0, 0, 255)  # BGR for red
                        thickness = 4
                    elif self.drawing_mode == 'TEMPLATE':
                        color = (0, 255, 0)  # BGR for green
                        thickness = 4
                    elif self.drawing_mode == 'TAB2_ROI':
                        color = (0, 255, 255)  # BGR for yellow
                        thickness = 4
                    elif self.drawing_mode == 'TAB3_ROI':
                        color = (255, 0, 255)  # BGR for magenta
                        thickness = 4
                    else:
                        color = (0, 0, 255)  # Default to red
                        thickness = 4

                    # Draw the rectangle
                    cv2.rectangle(temp_display, p1, p2, color, thickness)

                    # Optionally draw a crosshair at the center
                    x1, y1 = p1
                    x2, y2 = p2
                    x = min(x1, x2)
                    y = min(y1, y2)
                    w = abs(x2 - x1)
                    h = abs(y2 - y1)
                    cx, cy = x + w // 2, y + h // 2
                    cv2.line(temp_display, (cx - w // 2, cy), (cx + w // 2, cy), color, thickness)
                    cv2.line(temp_display, (cx, cy - h // 2), (cx, cy + h // 2), color, thickness)

                # Now use the temp_display (with the temporary rectangle) instead of the live frame
                display_frame = temp_display
            else:
                # We are not drawing, so draw the saved ROIs (if any) on the live frame
                # Draw Main ROI (Tab1)
                if self.session.selected_roi:
                    x, y, w, h = self.session.selected_roi
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 0, 255), 4)  # Red
                    # Optional crosshair
                    cx, cy = x + w // 2, y + h // 2
                    cv2.line(display_frame, (cx - w // 2, cy), (cx + w // 2, cy), (0, 0, 255), 4)
                    cv2.line(display_frame, (cx, cy - h // 2), (cx, cy + h // 2), (0, 0, 255), 4)
                if self.session.template_roi:
                    x, y, w, h = self.session.template_roi
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 4)  # lv
                    # Optional crosshair
                    cx, cy = x + w // 2, y + h // 2
                    cv2.line(display_frame, (cx - w // 2, cy), (cx + w // 2, cy), (0, 255, 0), 4)
                    cv2.line(display_frame, (cx, cy - h // 2), (cx, cy + h // 2), (0, 255, 0), 4)

                # Draw Tab2 ROI
                if self.session.tab2_roi_rect:
                    x, y, w, h = self.session.tab2_roi_rect
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 255), 4)  # Yellow
                    # Optional crosshair
                    cx, cy = x + w // 2, y + h // 2
                    cv2.line(display_frame, (cx - w // 2, cy), (cx + w // 2, cy), (0, 255, 255), 4)
                    cv2.line(display_frame, (cx, cy - h // 2), (cx, cy + h // 2), (0, 255, 255), 4)

                # Draw Tab3 ROI
                if self.session.tab3_roi_rect:
                    x, y, w, h = self.session.tab3_roi_rect
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 255), 4)  # Magenta
                    # Optional crosshair
                    cx, cy = x + w // 2, y + h // 2
                    cv2.line(display_frame, (cx - w // 2, cy), (cx + w // 2, cy), (255, 0, 255), 4)
                    cv2.line(display_frame, (cx, cy - h // 2), (cx, cy + h // 2), (255, 0, 255), 4)

            # Show the final image (either with temporary ROI or saved ROIs)
            self.show_image_on_label(display_frame)

    def show_image_on_label(self, frame):
        """Helper function to display a numpy array on the QLabel."""
        if frame is None:
            return
        h, w = frame.shape[:2]
        if frame.ndim == 2:  # Grayscale
            qimg = QImage(frame.data, w, h, w, QImage.Format_Grayscale8)
        else:  # Color (BGR -> RGB)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)

        # Scale the pixmap to fit the label, keeping aspect ratio
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.image_label.width(), self.image_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    # Note: The old paintEvent is removed as we now draw directly on the image frames.
    # def paintEvent(self, event):
    #     pass # Or remove the entire method