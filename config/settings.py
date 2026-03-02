# vision_system/core/settings.py
class Settings:

    # --- Template Matching Settings ---
    TEMPLATE_MATCHING = {
        'angle_min': -180,
        'angle_max': 180,
        'angle_step': 1.0,
        'scale_min': 0.8,
        'scale_max': 1.2,
        'scale_step': 0.05,
        'pyramid_levels': 3,
        'score_threshold': 0.7,
        'dx_offset': 0,
        'dy_offset': 0,
        'canny_low': 30,
        'canny_high': 100,
    }

    # --- Circle Finding Settings ---
    CIRCLE_FINDING = {
         "r_min": 20,               # Minimum radius for circle search
        "r_max": 150,              # Maximum radius for circle search
        "edge_threshold": 25,      # Threshold for gradient detection
        "detect_white_to_black": False, # Detect white-to-black edges (True) or black-to-white (False)
        "binary_threshold": 50,     # Threshold for binary image creation (if used)
        "use_binary_for_ruler": False, # Whether to apply binary threshold before sampling profiles
        "dx_offset": 0,            # X offset applied after initial center estimation
        "dy_offset": 0             # Y offset applied after initial center estimation
    }

    # --- Line Finding Settings ---
    LINE_FINDING = {
        'dx_offset': 0,
        'dy_offset': 0,
        'angle_deg': 0.0,
        'scan_length': 80,
        'num_scan_lines': 7,
        'scan_spacing': 10.0,
        'edge_polarity_white_to_black': False,
        'edge_threshold': 10,
    }

    # --- ROI/Template Drawing Colors ---
    DRAWING_COLORS = {
        'roi_main': (255, 0, 0),  # Blue
        'roi_tab2': (0, 255, 255),  # Yellow
        'roi_tab3': (255, 0, 255),  # Magenta
        'template': (0, 255, 0),  # Green
        'match_center': (0, 0, 255),  # Red
        'line_fitted': (0, 255, 0),  # Green
        'line_edge_pt': (0, 0, 255),  # Red
        'circle_center': (0, 0, 255),  # Red
        'circle_outline': (0, 255, 0),  # Green
    }
