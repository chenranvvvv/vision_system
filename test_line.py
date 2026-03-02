# test_line_finder.py (placed outside vision_system directory)
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'vision_system'))

import cv2
import numpy as np
from core.algorithms.line_finder import LineFinder

# 1. Create a simulated image with a diagonal line
height, width = 480, 640
image = np.zeros((height, width, 3), dtype=np.uint8)
pt1 = (100, 100)
pt2 = (500, 300) # Diagonal line
color = (255, 255, 255) # White line
thickness = 5
cv2.line(image, pt1, pt2, color, thickness)
cv2.imshow("Test Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 2. Create LineFinder instance
finder = LineFinder()

# 3. Define search parameters (e.g., start near pt1, scan along the line's direction)
start_x = pt1[0] - 20 # Slightly before the line starts
start_y = pt1[1]
# The line's angle is approximately atan2(dy, dx)
dx = pt2[0] - pt1[0]
dy = pt2[1] - pt1[1]
line_angle_deg = np.rad2deg(np.arctan2(dy, dx))
print(f"Expected line angle: {line_angle_deg:.2f} degrees")

# 4. Call the algorithm
result = finder.find_line_from_offset(
    image=image,
    start_x=start_x,
    start_y=start_y,
    angle_deg=line_angle_deg, # Use the calculated angle
    scan_length=150, # Long enough to cross the line
    num_scan_lines=15,
    spacing=5.0,
    edge_polarity=False, # Black to white
    edge_thresh=5,
    min_fit_error=2.0, # Allow some fitting error
    save_result=True
)

print("Simulated image line finding result:", result)
expected_pt1 = (float(pt1[0]), float(pt1[1]))
expected_pt2 = (float(pt2[0]), float(pt2[1]))
if result:
    found_x1, found_y1, found_x2, found_y2 = result
    print(f"Found line: P1({found_x1:.2f}, {found_y1:.2f}), P2({found_x2:.2f}, {found_y2:.2f})")
    print(f"Expected line: P1{expected_pt1}, P2{expected_pt2}")
else:
    print("Line not found")