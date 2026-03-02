# vision_system/ui/tabs/measure_tab.py
from PySide2.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGroupBox, QLabel, QPushButton, QLineEdit,
    QSpinBox, QDoubleSpinBox, QCheckBox, QListWidget,
    QMessageBox
)
from PySide2.QtCore import Qt
from core.algorithms.geometry_calculator import GeometryCalculator
from core.data.session import SessionData

class MeasureTab(QWidget):
    def __init__(self, session: SessionData):
        super().__init__()
        self.session = session
        # --- 引入 GeometryCalculator ---
        self.calculator = GeometryCalculator()
        # --- 假设 SessionData 有这两个属性来存储形状 ---
        # 如果没有，请在 SessionData.__init__ 中添加
        if not hasattr(self.session, 'saved_circles'):
            self.session.saved_circles = {}
        if not hasattr(self.session, 'saved_lines'):
            self.session.saved_lines = {}

        self.init_ui()

    def init_ui(self):
        # Main vertical layout
        main_vbox = QVBoxLayout()

        # --- 1. 列表显示所有已保存的形状 ---
        self.shapes_list_label = QLabel("已保存的形状 (双击选择):")
        self.shapes_list_widget = QListWidget()
        self.shapes_list_widget.setSelectionMode(QListWidget.MultiSelection) # 允许多选
        self.shapes_list_widget.itemDoubleClicked.connect(self.on_shape_item_double_clicked)
        # Initial population of the list
        self.refresh_shapes_list()
        main_vbox.addWidget(self.shapes_list_label)
        main_vbox.addWidget(self.shapes_list_widget)

        # --- 2. 计算按钮和结果显示 ---
        calc_dist_btn_layout = QHBoxLayout()
        self.calc_selected_dist_btn = QPushButton("计算选中项距离")
        self.calc_selected_dist_btn.clicked.connect(self.calculate_selected_distance)
        calc_dist_btn_layout.addWidget(self.calc_selected_dist_btn)
        main_vbox.addLayout(calc_dist_btn_layout)

        self.selected_distance_result_label = QLabel("未计算")
        self.selected_distance_result_label.setStyleSheet("font-family: Consolas; font-size: 12pt; color: blue;")
        main_vbox.addWidget(QLabel("距离结果 (像素):"))
        main_vbox.addWidget(self.selected_distance_result_label)
        self.setLayout(main_vbox)

    def refresh_shapes_list(self):
        """刷新形状列表"""
        self.shapes_list_widget.clear()
        names = self.calculator.get_all_shape_names(self.session.saved_circles, self.session.saved_lines)
        self.shapes_list_widget.addItems(names)

    def on_shape_item_double_clicked(self, item):
        """处理双击事件，可以在这里添加选中反馈（可选）"""
        # Example: Print selected item text
        print(f"双击了: {item.text()}")

    def calculate_selected_distance(self):
        """计算选中的两个形状之间的距离"""
        selected_items = self.shapes_list_widget.selectedItems()
        if len(selected_items) != 2:
            QMessageBox.warning(self, "警告", "请恰好选择两个形状！")
            return

        item1_text = selected_items[0].text()
        item2_text = selected_items[1].text()

        # Parse first item
        parsed1 = self.calculator.parse_shape_info(item1_text, self.session.saved_circles, self.session.saved_lines)
        if not parsed1:
            QMessageBox.warning(self, "警告", f"无法解析形状: {item1_text}")
            return
        type1, data1 = parsed1

        # Parse second item
        parsed2 = self.calculator.parse_shape_info(item2_text, self.session.saved_circles, self.session.saved_lines)
        if not parsed2:
            QMessageBox.warning(self, "警告", f"无法解析形状: {item2_text}")
            return
        type2, data2 = parsed2

        # Calculate distance using calculator
        distance = self.calculator.calculate_distance(type1, data1, type2, data2)

        if distance is not None:
            result_str = f"{type1} to {type2}: {distance:.2f}"
            self.selected_distance_result_label.setText(result_str)
            print(f"计算距离: {result_str}")
        else:
            self.selected_distance_result_label.setText("计算失败")
            print("计算距离失败")
