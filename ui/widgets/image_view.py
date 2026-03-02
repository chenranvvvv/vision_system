# vision_system/ui/widgets/image_view.py
from PySide2.QtWidgets import QLabel, QWidget, QVBoxLayout, QPushButton
from PySide2.QtGui import QPixmap, QPainter, QPen, QImage
from PySide2.QtCore import Qt, QPoint, QRect
import numpy as np


class ImageViewWidget(QWidget):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.image_label = QLabel()
        self.setLayout(QVBoxLayout())
        self.layout().addWidget(self.image_label)

        # Initialize variables for ROI selection (specific to static image view)
        self.begin = QPoint()
        self.end = QPoint()
        self.roi_selected = False

        # Interaction mode for static image view (separate from CameraViewWidget)
        self.interaction_mode = "SELECT_ROI_STATIC"  # Could be SELECT_ROI_STATIC, etc.

        # Connect signals and slots if needed
        # Only connect if this widget is used independently for static images
        self.image_label.mousePressEvent = self.mouse_press_event
        self.image_label.mouseMoveEvent = self.mouse_move_event
        self.image_label.mouseReleaseEvent = self.mouse_release_event

    def update_image(self, frame: np.ndarray):
        """ Update the displayed image with a new frame. """
        if frame is None:
            self.image_label.clear()
            return

        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        # Handle both BGR and Grayscale
        if channel == 3:
            q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        elif channel == 1:
            q_img = QImage(frame.data, width, height, width, QImage.Format_Grayscale8)
        else:
            # Handle other formats if necessary
            q_img = QImage()  # Return empty image if format is unknown

        if q_img.isNull():
            self.image_label.clear()
            return

        pixmap = QPixmap.fromImage(q_img)

        # Draw ROI rectangle if selected (specific to this widget's state)
        if self.roi_selected:
            painter = QPainter(pixmap)
            pen = QPen(Qt.red, 2)
            painter.setPen(pen)
            painter.drawRect(QRect(self.begin, self.end))
            painter.end()

        self.image_label.setPixmap(pixmap)
        # Consider resizing the widget or its parent to fit the image size if needed

    def mouse_press_event(self, event):
        """Mouse press event handler for static image view."""
        if self.interaction_mode == "SELECT_ROI_STATIC":
            self.begin = event.pos()
            self.end = event.pos()
            self.roi_selected = False

    def mouse_move_event(self, event):
        """Mouse move event handler for static image view."""
        if self.interaction_mode == "SELECT_ROI_STATIC" and self.begin is not None:
            self.end = event.pos()
            self.update_image(self.session.current_image) # Redraw image if needed

    def mouse_release_event(self, event):
        """Mouse release event handler for static image view."""
        if self.interaction_mode == "SELECT_ROI_STATIC":
            self.end = event.pos()
            rect = QRect(self.begin, self.end)
            if rect.width() > 0 and rect.height() > 0:
                self.roi_selected = True
                print(f"Static ImageView Selected ROI: Top-left {self.begin}, Bottom-right {self.end}")
                # You can save this ROI or do something else with it here
                # Example: Save to session data (perhaps under a different attribute)
                # self.session.static_image_selected_roi = (self.begin.x(), self.begin.y(), self.end.x() - self.begin.x(), self.end.y() - self.begin.y())
                # self.update_image(self.session.current_image) # Redraw image if needed

    def set_interaction_mode(self, mode: str):
        """ Set the current interaction mode for this specific widget. """
        self.interaction_mode = mode