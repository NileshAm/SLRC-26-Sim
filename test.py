import time
import requests
import matplotlib.pyplot as plt
import math
import cv2
import numpy as np


API_BASE = f"http://localhost:8000"

def set_velocity(velocity, omega):
    """velocity: m/s (positive=forward), omega: rad/s (positive=CCW)"""
    try:
        r = requests.post(f"{API_BASE}/set_velocity", json={"velocity": velocity, "omega": omega}, timeout=1)
        return r.status_code == 200
    except requests.RequestException:
        return False
    
def stop():
    try:
        requests.post(f"{API_BASE}/stop", json={}, timeout=1)
    except requests.RequestException:
        pass

def move_relative(distance, rotation):
    """distance: meters (positive=forward), rotation: radians (positive=CCW)"""
    try:
        r = requests.post(f"{API_BASE}/move_relative", json={"distance": distance, "rotation": rotation}, timeout=1)
        return r.status_code == 200
    except requests.RequestException:
        return False
    
def get_odometry():
    try:
        r = requests.get(f"{API_BASE}/odometry", timeout=2)
        if r.status_code == 200:
            data = r.json()
            x = data["pose"]["x"]
            y = data["pose"]["y"]
            yaw = data["pose"]["yaw"]
            return x, y, yaw
    except (requests.RequestException, KeyError):
        pass
    return None

def get_imu():
    try:
        r = requests.get(f"{API_BASE}/imu", timeout=2)
        if r.status_code == 200:
            data = r.json()
            ang_vel = data["angular_velocity"]          # {x, y, z}
            li_acc = data["linear_acceleration"]        # {x, y, z}
            return ang_vel, li_acc
        else:
            print("HTTP error:", r.status_code)
            return None
    except Exception as e:
        print("IMU error:", e)
        return None
    
def get_arena_metadata():
    try:
        r = requests.get(f"{API_BASE}/arena/metadata", timeout=2)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def get_camera_frame(cam_id):
    """cam_id: 'front_left', 'front_right', or 'floor'"""
    try:
        r = requests.get(f"{API_BASE}/camera/{cam_id}/frame", timeout=2)
        if r.status_code == 200:
            return r.content  # raw JPEG bytes
    except requests.RequestException:
        pass
    return None


move_relative(0.4,math.pi/2)


camera_ids = ["front_left", "front_right", "floor"]
TARGET_EDGE = "lower"   # "upper" or "lower"


def make_error_image(text):
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)   # this make  blank image to avoid crahses if camera fails
    return img

 #Gets camera data, decodes it into an OpenCV image, and safely handles failure.
def get_decoded_image(cam_id):
    frame_bytes = get_camera_frame(cam_id)

    if frame_bytes is None:
        return make_error_image(f"{cam_id} no frame"), False

    arr = np.frombuffer(frame_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        return make_error_image(f"{cam_id} decode fail"), False

    return img, True


def normalize_angle(angle_deg):
    while angle_deg > 90:
        angle_deg -= 180
    while angle_deg < -90:
        angle_deg += 180
    return angle_deg

#It converts a noisy set of detected points into one clean line plus its angle.
def fit_line_from_points(points):
    if len(points) < 10:
        return None

    pts = np.array(points, dtype=np.float32)
    line = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = line.reshape(-1)
    angle = normalize_angle(np.degrees(np.arctan2(vy, vx)))
    return vx, vy, x0, y0, angle


def find_centerline_from_horizontal_white(roi_mask):
    # Keep mostly horizontal white parts
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3))
    roi_horizontal = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, horizontal_kernel)

    ys, xs = np.where(roi_horizontal > 0)
    if len(xs) < 30:
        return None, roi_horizontal

    points = np.column_stack((xs, ys)).astype(np.float32)
    line = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = line.reshape(-1)

    angle = normalize_angle(np.degrees(np.arctan2(vy, vx)))
    if abs(angle) > 15:
        return None, roi_horizontal

    return (vx, vy, x0, y0, angle), roi_horizontal


def find_margin_points_from_centerline(roi_mask, centerline):
    vx, vy, x0, y0, _ = centerline

    vnorm = np.hypot(vx, vy)
    ux, uy = vx / vnorm, vy / vnorm

    # normal vector
    nx, ny = -uy, ux

    h, w = roi_mask.shape
    max_scan = 80

    upper_points = []
    lower_points = []

    # sample many points along the centerline
    for t in np.linspace(-w * 0.45, w * 0.45, 120):
        cx = x0 + ux * t
        cy = y0 + uy * t

        if not (0 <= int(round(cx)) < w and 0 <= int(round(cy)) < h):
            continue

        # ensure center starts inside white region
        if roi_mask[int(round(cy)), int(round(cx))] == 0:
            found = False
            for off in range(-8, 9):
                px = int(round(cx + nx * off))
                py = int(round(cy + ny * off))
                if 0 <= px < w and 0 <= py < h and roi_mask[py, px] > 0:
                    cx, cy = px, py
                    found = True
                    break
            if not found:
                continue

        side_points = []

        for sign in (-1, 1):
            prev_white = None

            for d in range(max_scan):
                px = int(round(cx + sign * nx * d))
                py = int(round(cy + sign * ny * d))

                if not (0 <= px < w and 0 <= py < h):
                    break

                if roi_mask[py, px] > 0:
                    prev_white = (px, py)
                else:
                    if prev_white is not None:
                        side_points.append(prev_white)
                    break

        if len(side_points) == 2:
            p1, p2 = side_points

            # smaller y = upper edge
            if p1[1] < p2[1]:
                upper_points.append(p1)
                lower_points.append(p2)
            else:
                upper_points.append(p2)
                lower_points.append(p1)

    return upper_points, lower_points


def draw_infinite_line(img, line_params, y_offset=0, color=(0, 0, 255), thickness=3):
    vx, vy, x0, y0, _ = line_params
    h, w = img.shape[:2]

    if abs(vx) < 1e-6:
        x = int(round(x0))
        cv2.line(img, (x, 0), (x, h - 1), color, thickness)
        return

    y_left = y0 + (0 - x0) * (vy / vx)
    y_right = y0 + ((w - 1) - x0) * (vy / vx)

    pt1 = (0, int(round(y_left + y_offset)))
    pt2 = (w - 1, int(round(y_right + y_offset)))

    cv2.line(img, pt1, pt2, color, thickness)


def process_floor_image(floor_img):
    info_text = "Margin angle: N/A"
    pos_text = "Margin y: N/A"

    gray = cv2.cvtColor(floor_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    h, w = blur.shape

    # ROI
    roi_y1 = int(h * 0.30)
    roi_y2 = int(h * 0.80)
    roi_gray = blur[roi_y1:roi_y2, :]

    # white mask
    _, roi_mask = cv2.threshold(roi_gray, 200, 255, cv2.THRESH_BINARY)

    # find centerline of horizontal white strip
    centerline, roi_horizontal = find_centerline_from_horizontal_white(roi_mask)

    cv2.rectangle(floor_img, (0, roi_y1), (w - 1, roi_y2), (255, 0, 0), 2)

    if centerline is None:
        cv2.putText(floor_img, info_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(floor_img, pos_text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return floor_img, info_text, pos_text, roi_mask, roi_horizontal

    # optional debug: draw centerline in green
    draw_infinite_line(floor_img, centerline, y_offset=roi_y1, color=(0, 255, 0), thickness=2)

    # detect actual margins from centerline
    upper_points, lower_points = find_margin_points_from_centerline(roi_mask, centerline)

    chosen_points = upper_points if TARGET_EDGE == "upper" else lower_points

    # remove outliers
    if len(chosen_points) >= 10:
        ys = np.array([p[1] for p in chosen_points], dtype=np.float32)
        median_y = np.median(ys)
        chosen_points = [p for p in chosen_points if abs(p[1] - median_y) < 20]

    margin_line = fit_line_from_points(chosen_points)

    if margin_line is not None:
        draw_infinite_line(floor_img, margin_line, y_offset=roi_y1, color=(0, 0, 255), thickness=3)

        vx, vy, x0, y0, angle = margin_line
        y_mid = int(round(y0 + roi_y1))

        info_text = f"Margin angle: {angle:.2f} deg"
        pos_text = f"Margin y: {y_mid}"

        # draw sampled margin points
        for px, py in chosen_points:
            cv2.circle(floor_img, (px, py + roi_y1), 1, (0, 255, 255), -1)

    cv2.putText(floor_img, info_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(floor_img, pos_text, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return floor_img, info_text, pos_text, roi_mask, roi_horizontal


while True:
    images = []

    floor_img, floor_ok = get_decoded_image("floor")
    info_text = "Margin angle: N/A"
    pos_text = "Margin y: N/A"
    mask_debug = None
    horiz_debug = None

    if floor_ok:
        floor_img, info_text, pos_text, mask_debug, horiz_debug = process_floor_image(floor_img)

    for cam_id in camera_ids:
        if cam_id == "floor":
            img = floor_img.copy()
        else:
            img, _ = get_decoded_image(cam_id)

        cv2.putText(img, cam_id, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if cam_id == "floor":
            cv2.putText(img, info_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(img, pos_text, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.line(img, (0, 200), (640, 200), (0,255,255), 2)

        img = cv2.resize(img, (320, 240))
        images.append(img)

    if images:
        combined = np.hstack(images)
        cv2.imshow("3 Camera View", combined)

    #if mask_debug is not None:
       # cv2.imshow("Floor White Mask", mask_debug)

    #if horiz_debug is not None:
       #cv2.imshow("Horizontal White Only", horiz_debug)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    time.sleep(0.05)

cv2.destroyAllWindows()