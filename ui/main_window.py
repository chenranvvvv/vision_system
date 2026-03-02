# vision_system/ui/main_window.py
from PySide2.QtWidgets import (
    QMainWindow, QTabWidget, QMessageBox, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QDialog, QButtonGroup, QVBoxLayout, QRadioButton, QSplitter
)
from PySide2.QtCore import Qt
from ui.tabs.template_tab import TemplateTab
from ui.tabs.circle_tab import CircleTab
from ui.tabs.line_tab import LineTab
from ui.tabs.measure_tab import MeasureTab
# Remove import for ImageViewWidget if it's no longer needed
# from ui.widgets.image_view import ImageViewWidget
from ui.widgets.camera_view import CameraViewWidget # Use the modified one
from core.data.session import SessionData

class CameraSelectionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择相机类型")
        layout = QVBoxLayout()
        self.opencv_radio = QRadioButton("OpenCV 相机 (ID: 0)")
        self.mvsdk_radio = QRadioButton("MVSDK 工业相机 (Index: 0)")
        self.list_mvsdk_btn = QPushButton("列出 MVSDK 设备")
        layout.addWidget(self.opencv_radio)
        layout.addWidget(self.mvsdk_radio)
        layout.addWidget(self.list_mvsdk_btn)

        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("确定")
        cancel_btn = QPushButton("取消")
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        self.list_mvsdk_btn.clicked.connect(self.on_list_clicked)

    def on_list_clicked(self):
        # Access the main window's session to call the list function
        main_win = self.parent()
        if hasattr(main_win, 'session'):
            main_win.session.camera.list_mvsdk_devices()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision System")
        self.setGeometry(100, 100, 1400, 900)
        self.session = SessionData()

        # Camera Control Bar
        self.camera_control_widget = QWidget()
        camera_control_layout = QHBoxLayout()
        self.connect_cam_btn = QPushButton("连接相机...")
        self.disconnect_cam_btn = QPushButton("断开相机")
        self.disconnect_cam_btn.setEnabled(False)
        camera_control_layout.addWidget(self.connect_cam_btn)
        camera_control_layout.addWidget(self.disconnect_cam_btn)
        self.camera_control_widget.setLayout(camera_control_layout)

        self.connect_cam_btn.clicked.connect(self.on_connect_camera_clicked)
        self.disconnect_cam_btn.clicked.connect(self.on_disconnect_camera_clicked)

        # Camera View Widget (Now handles image display and interaction)
        self.camera_view = CameraViewWidget(self.session)

        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        central_widget_for_tabs = QWidget()
        tab_layout = QVBoxLayout()
        tab_layout.addWidget(self.camera_control_widget)
        tab_layout.addWidget(self.camera_view) # Add CameraViewWidget here
        central_widget_for_tabs.setLayout(tab_layout)
        splitter.addWidget(central_widget_for_tabs)

        # Tabs
        tab_widget = QTabWidget()
        self.template_tab = TemplateTab(self.session)
        tab_widget.addTab(self.template_tab, "模板匹配")
        self.circle_tab = CircleTab(self.session)
        tab_widget.addTab(self.circle_tab, "找圆心")
        self.line_tab = LineTab(self.session)
        tab_widget.addTab(self.line_tab, "找直线")
        self.measure_tab = MeasureTab(self.session)
        tab_widget.addTab(self.measure_tab, "测量")
        # --- 设置 CameraView 引用 ---
        self.template_tab.set_camera_view_instance(self.camera_view)
        self.circle_tab.set_camera_view_instance(self.camera_view)
        self.line_tab.set_camera_view_instance(self.camera_view)
        # --- end of 设置 ---

        # --- 连接信号 ---
        self.circle_tab.shape_saved.connect(self.measure_tab.refresh_shapes_list)
        self.line_tab.shape_saved.connect(self.measure_tab.refresh_shapes_list)
        splitter.addWidget(tab_widget)
        self.setCentralWidget(splitter)
        self.update_ui_from_session()

    def on_connect_camera_clicked(self):
        dialog = CameraSelectionDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            if dialog.opencv_radio.isChecked():
                success = self.session.camera.connect_opencv()
            elif dialog.mvsdk_radio.isChecked():
                # For simplicity, use index 0. You could add a spinbox for index selection.
                success = self.session.camera.connect_mvsdk(device_index=0)
            else:
                print("No camera type selected.")
                return

            if success:
                self.connect_cam_btn.setEnabled(False)
                self.disconnect_cam_btn.setEnabled(True)
                self.statusBar().showMessage("相机已连接", 2000)
                # Reset related states on camera connect
                self.session.last_match_center = None
                self.session.last_detected_circle = None
                self.session.last_fitted_line = None
            else:
                self.statusBar().showMessage("连接相机失败", 2000)
        else:
            print("Camera connection cancelled by user.")

    def on_disconnect_camera_clicked(self):
        self.session.camera.disconnect()
        self.connect_cam_btn.setEnabled(True)
        self.disconnect_cam_btn.setEnabled(False)
        self.statusBar().showMessage("相机已断开", 2000)

    def update_ui_from_session(self):
        pass # Implement if needed for initial state loading

    def closeEvent(self, event):
        self.session.camera.disconnect()
        reply = QMessageBox.question(self, '退出', '是否保存当前会话?',
                                    QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if reply == QMessageBox.Yes:
            self.session.save_to_file('session.pkl')
            event.accept()
        elif reply == QMessageBox.No:
            event.accept()
        else:
            event.ignore()