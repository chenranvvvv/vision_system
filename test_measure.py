# test_measurement_integration.py
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'vision_system'))

import cv2
import numpy as np
from core.algorithms.circle_finder import CircleFinder
from core.algorithms.line_finder import LineFinder
from core.algorithms.geometry_calculator import GeometryCalculator
from core.data.session import SessionData

# 1. Create a simulated image with a circle and a line
height, width = 480, 640
image = np.zeros((height, width, 3), dtype=np.uint8)
# Draw Circle
center = (300, 200)
radius = 50
cv2.circle(image, center, radius, (255, 255, 255), 3)
# Draw Line
pt1 = (100, 400)
pt2 = (500, 400)
cv2.line(image, pt1, pt2, (255, 255, 255), 3)

# 2. Create instances
finder_c = CircleFinder()
finder_l = LineFinder()
calc = GeometryCalculator()
session = SessionData()
session.current_image = image # Set image in session

# 3. Find Circle
circle_result = finder_c.find_circle_by_offset(
    image=image,
    start_x=center[0] - radius - 20, start_y=center[1], angle_deg=0,
    scan_length=150, num_scan_lines=15, spacing=5.0,
    edge_polarity=False, min_radius=40, max_radius=60
)
if circle_result:
    print(f"Found Circle: {circle_result}")
    session.found_circles.append(circle_result)

# 4. Find Line
line_result = finder_l.find_line_from_offset(
    image=image,
    start_x=pt1[0] - 20, start_y=pt1[1], angle_deg=0,
    scan_length=150, num_scan_lines=15, spacing=5.0,
    edge_polarity=False, min_fit_error=2.0
)
if line_result:
    print(f"Found Line: {line_result}")
    session.found_lines.append(line_result)

# 5. Perform Measurement using GeometryCalculator directly
if session.found_circles and session.found_lines:
    distance_and_angle = calc.calculate_distance_and_angle(
        session, 'circle', 0, 'line', 0
    )
    if distance_and_angle:
        dist, angle = distance_and_angle
        angle_deg = np.rad2deg(angle)
        print(f"\n--- Measurement Result (Calculator) ---")
        print(f"Distance (Circle to Line): {dist:.3f}")
        print(f"Angle (Line to Horizontal): {angle_deg:.2f}°")
    else:
        print("\nMeasurement failed.")
else:
    print("\nNot enough entities found for measurement.")

# 6. Simulate adding to history like MeasureTab would
if distance_and_angle:
    dist, angle = distance_and_angle
    angle_deg = np.rad2deg(angle)
    session.add_match_history(f"测量: circle[0] vs line[0], 距离={dist:.3f}, 角度={angle_deg:.2f}°")

print("\nSession Match History:")
for item in session.match_history:
    print(item)