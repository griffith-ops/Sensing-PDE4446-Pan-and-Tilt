"""
Soccer ball tracking by SHAPE (circle + pentagons, no colour) that drives the pan-tilt rig.

Flow, once per frame:
  camera -> Hough circles -> keep the circle that contains pentagons (the soccer ball)
         -> Kalman filter smooths its centre -> converted to -1..0..+1
         -> pan / tilt commands from -1 to +1 -> serial -> rig

Run:   python3 soccer_ball_rig.py --port /dev/ttyACM0 --camera 0
Keys:  q / Esc = quit    m = print the current slider settings
Sliders (window "Soccer ball"): Hough param2, Min pentagons, Corner tolerance %
When the ball is not found nothing is sent, so the rig holds still.
Colours: green circle = accepted ball, yellow = round but no pentagon, blue = pentagon,
         red dot = ball centre, blue ring = Kalman estimate.
"""

import argparse
import time

import cv2 as cv
import numpy as np
import serial

parser = argparse.ArgumentParser(description='Track a soccer ball by shape and move the pan-tilt rig.')
parser.add_argument('--camera', help='Camera device number.', default=0, type=int)
parser.add_argument('--port', help='Rig serial port, e.g. /dev/ttyACM0 or COM3.', default='/dev/ttyACM0')
args = parser.parse_args()

# ---------------- Rig connection: commands from -1 to 0 to +1 ----------------
ser = serial.Serial(args.port, 115200, timeout=0.05)
time.sleep(2)                       # the Arduino resets when the port opens
ser.reset_input_buffer()

pan = tilt = 0.0
last_sent = 0.0

def clamp(v):
    return max(-1.0, min(1.0, v))

def send(p, t):
    ser.write(f"{clamp(p):.3f} {clamp(t):.3f}\n".encode())
    ser.read_all()

send(0, 0)

# ---------------- Shape detection (circle + pentagons) ----------------
def find_pentagons(gray, cx, cy, r, eps_pct=0.04):
    """Return the pentagon contours (full-frame coordinates) inside the circle (cx, cy, r)."""
    x0, y0 = max(cx - r, 0), max(cy - r, 0)
    x1, y1 = min(cx + r, gray.shape[1]), min(cy + r, gray.shape[0])
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return []

    # Only look inside the ball, a little inside the rim so the ball's edge is not counted
    mask = np.zeros(roi.shape, np.uint8)
    cv.circle(mask, (cx - x0, cy - y0), int(r * 0.92), 255, -1)
    values = roi[mask > 0].reshape(-1, 1)
    if len(values) < 50:
        return []

    # Dark patches: Otsu threshold computed only from the pixels inside the ball
    t, _ = cv.threshold(values, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    dark = ((roi < t) & (mask > 0)).astype(np.uint8) * 255
    dark = cv.morphologyEx(dark, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv.findContours(dark, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    ball_area = np.pi * r * r
    pentagons = []
    for c in contours:
        area = cv.contourArea(c)
        if not (0.01 * ball_area <= area <= 0.25 * ball_area):
            continue                                        # too small or too big for a patch
        approx = cv.approxPolyDP(c, eps_pct * cv.arcLength(c, True), True)
        if len(approx) != 5 or not cv.isContourConvex(approx):
            continue                                        # not a 5-cornered convex shape
        hull_area = cv.contourArea(cv.convexHull(c))
        if hull_area == 0 or area / hull_area < 0.85:
            continue                                        # ragged blob, not a clean polygon
        pentagons.append((approx + np.array([[x0, y0]])).astype(np.int32))
    return pentagons


def detect_soccer_ball(frame, param2=40, min_pentagons=1, eps_pct=0.04):
    """Find the soccer ball by shape.

    Returns (ball, candidates). `ball` is (cx, cy, r, pentagons) or None.
    `candidates` lists every round shape found as (cx, cy, r, pentagons).
    """
    gray_raw = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray_circles = cv.GaussianBlur(gray_raw, (13, 13), 2)    # heavy blur for the circle search
    gray_detail = cv.GaussianBlur(gray_raw, (5, 5), 0)       # light blur keeps the pentagon corners

    circles = cv.HoughCircles(gray_circles, cv.HOUGH_GRADIENT, dp=1, minDist=50,
                              param1=100, param2=max(param2, 1), minRadius=15, maxRadius=150)
    candidates = []
    if circles is not None:
        for (x, y, r) in np.around(circles[0]).astype(int):
            pents = find_pentagons(gray_detail, int(x), int(y), int(r), eps_pct)
            candidates.append((int(x), int(y), int(r), pents))

    accepted = [c for c in candidates if len(c[3]) >= min_pentagons]
    ball = max(accepted, key=lambda c: (len(c[3]), c[2])) if accepted else None
    return ball, candidates


# ---------------- Kalman filter ----------------
class KalmanFilter:
    """Constant-velocity Kalman filter on the object's pixel position (x, y, vx, vy)."""
    RESET_AFTER = 0.5       # seconds without a detection before the filter restarts

    def __init__(self):
        self.kf = cv.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.initialised = False
        self.last_time = 0.0

    def _start_at(self, x, y):
        """Start the filter at the first measurement, instead of at (0, 0)."""
        state = np.array([[x], [y], [0], [0]], np.float32)
        self.kf.statePre = state.copy()
        self.kf.statePost = state.copy()
        self.kf.errorCovPre = np.eye(4, dtype=np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.initialised = True

    def predict(self, coordX, coordY):
        ''' This function estimates the position of the object'''
        now = time.time()
        if not self.initialised or now - self.last_time > self.RESET_AFTER:
            self._start_at(coordX, coordY)
        self.last_time = now
        measured = np.array([[np.float32(coordX)], [np.float32(coordY)]])
        self.kf.correct(measured)
        predicted = self.kf.predict()
        x, y = int(predicted[0, 0]), int(predicted[1, 0])
        return x, y

kf = KalmanFilter()

# ---------------- Camera and sliders ----------------
cap = cv.VideoCapture(args.camera)
if not cap.isOpened():
    send(0, 0)
    ser.close()
    raise SystemExit("Could not open camera %d" % args.camera)

win = 'Soccer ball'
cv.namedWindow(win)
cv.createTrackbar('Hough param2', win, 40, 100, lambda v: None)
cv.createTrackbar('Min pentagons', win, 1, 3, lambda v: None)
cv.createTrackbar('Corner tolerance %', win, 4, 10, lambda v: None)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]

        param2 = cv.getTrackbarPos('Hough param2', win)
        min_pent = cv.getTrackbarPos('Min pentagons', win)
        eps = max(cv.getTrackbarPos('Corner tolerance %', win), 1) / 100.0

        ball, candidates = detect_soccer_ball(frame, param2, min_pent, eps)

        for (x, y, r, pents) in candidates:                 # every round shape: yellow
            cv.circle(frame, (x, y), r, (0, 255, 255), 1)
            for p in pents:
                cv.polylines(frame, [p], True, (255, 0, 0), 2)

        if ball is not None:
            cx, cy, r, pents = ball                         # accepted ball: green + red centre
            cv.circle(frame, (cx, cy), r, (0, 255, 0), 2)
            cv.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

            # ---- move the rig: pixels -> -1 .. 0 .. +1 -> pan / tilt commands ----
            px, py = kf.predict(cx, cy)                      # Kalman-filtered position (pixels)
            cv.circle(frame, (px, py), 20, (255, 0, 0), 4)   # blue ring = Kalman estimate
            ex = (px - w/2) / (w/2)                          # -1 (left) .. 0 .. +1 (right)
            ey = (py - h/2) / (h/2)                          # -1 (top)  .. 0 .. +1 (bottom)
            if abs(ex) > 0.05: pan  = clamp(pan  - 0.03 * ex)
            if abs(ey) > 0.05: tilt = clamp(tilt + 0.03 * ey)
            if time.time() - last_sent > 0.05:
                send(pan, tilt)
                last_sent = time.time()
            label = "TRACKING  pan=%+.2f tilt=%+.2f  pentagons=%d" % (pan, tilt, len(pents))
            colour = (0, 255, 0)
        else:
            label = "SEARCHING (rig holds)  pan=%+.2f tilt=%+.2f" % (pan, tilt)
            colour = (0, 0, 255)

        cv.drawMarker(frame, (w//2, h//2), (0, 255, 0), cv.MARKER_CROSS, 24, 1)
        cv.putText(frame, label, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        cv.imshow(win, frame)
        key = cv.waitKey(1) & 0xFF
        if key == ord('m'):
            print("param2 = %d, min pentagons = %d, corner tolerance = %.0f%%" % (param2, min_pent, eps * 100))
        if key == ord('q') or key == 27:
            break
finally:
    send(0, 0)                      # return the rig to the centre once, after the loop
    ser.close()
    cap.release()
    cv.destroyAllWindows()
