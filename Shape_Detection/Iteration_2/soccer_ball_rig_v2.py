"""
Soccer ball tracking by SHAPE (circle + pentagons) that drives the pan-tilt rig - v2.

What is better than v1 (the ball no longer gets lost when it moves):
  * LOCK-ON: pentagons are needed only to FIND the ball. Once found, the script keeps following
    the round shape nearest to where the ball should be, even on frames where the pentagons
    are blurred or turned away. v1 dropped the ball on every such frame.
  * COASTING: if the ball is not seen for a moment (blur, occlusion), the Kalman filter keeps
    predicting its path for up to 0.4 s and the rig keeps moving, instead of stopping.
  * RE-ACQUIRE: if the ball is moved somewhere far away, any circle with a pentagon in it takes
    the lock straight away and the filter restarts there (no slow drag from the old position).
  * TIME-BASED CONTROL: pan/tilt speed no longer depends on the frame rate, and the gain is a
    slider, so you can make the rig faster or calmer while it runs.
  * LOW LATENCY: the camera buffer is set to 1 frame, so the rig reacts to the current picture,
    not one that is a few frames old.

Run:   python3 soccer_ball_rig_v2.py --port /dev/ttyACM0 --camera 0
Keys:  q / Esc = quit    m = print the current slider settings
Sliders: Hough param2, Min pentagons, Corner tolerance %, Gain x0.1 (follow speed), Deadzone %
Status:  TRACKING (green) = ball seen, COASTING (orange) = predicting, SEARCHING (red) = rig holds still.
Colours: green circle = ball, yellow = other round shape, blue outline = pentagon,
         red dot = ball centre, blue ring = Kalman estimate.
"""

import argparse
import math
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
SEND_INTERVAL = 0.04                # seconds between commands (25 per second)
COAST_SECONDS = 0.4                 # keep predicting this long when the ball is not seen

def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))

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


def hough(gray, param2, min_r=15, max_r=150):
    return cv.HoughCircles(gray, cv.HOUGH_GRADIENT, dp=1, minDist=50, param1=100,
                           param2=max(int(param2), 1), minRadius=int(min_r), maxRadius=int(max_r))

def find_candidates(gray_circles, gray_detail, param2, eps_pct):
    """Every round shape in the frame as (cx, cy, r, pentagons)."""
    out = []
    circles = hough(gray_circles, param2)
    if circles is not None:
        for (x, y, r) in np.around(circles[0]).astype(int):
            out.append((int(x), int(y), int(r), find_pentagons(gray_detail, int(x), int(y), int(r), eps_pct)))
    return out

def choose_ball(candidates, pred, last_r, min_pent):
    """Pick the ball from the round shapes.
    Locked on (pred given): the round shape nearest to the predicted position, pentagons NOT required.
    Otherwise (or if nothing is near): any round shape containing enough pentagons."""
    if pred is not None:
        gate = max(80.0, 3.0 * last_r)
        best, best_score = None, gate
        for c in candidates:
            x, y, r, pents = c
            if not (0.6 * last_r <= r <= 1.6 * last_r):
                continue                                        # size must stay consistent
            score = math.hypot(x - pred[0], y - pred[1]) - 15 * len(pents)   # pentagons help a little
            if score < best_score:
                best, best_score = c, score
        if best is not None:
            return best
    accepted = [c for c in candidates if len(c[3]) >= min_pent]
    return max(accepted, key=lambda c: (len(c[3]), c[2])) if accepted else None

def hough_near(gray_circles, pred, last_r, param2):
    """Second, more permissive circle search near the predicted position (for blurred frames)."""
    circles = hough(gray_circles, param2 * 0.6, max(10, 0.6 * last_r), min(1.6 * last_r + 1, 200))
    if circles is None:
        return None
    gate = max(80.0, 3.0 * last_r)
    best, best_d = None, gate
    for (x, y, r) in np.around(circles[0]).astype(int):
        d = math.hypot(x - pred[0], y - pred[1])
        if d < best_d:
            best, best_d = (int(x), int(y), int(r), []), d
    return best

# ---------------- Kalman filter ----------------
class KalmanFilter:
    """Constant-velocity Kalman filter on the object's pixel position (x, y, vx, vy)."""
    RESET_AFTER = 0.5       # seconds without a detection before the filter restarts
    JUMP_PX = 120           # a detection this far from the estimate restarts the filter

    def __init__(self):
        self.kf = cv.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.initialised = False
        self.last_time = 0.0

    def reset(self):
        self.initialised = False

    def _start_at(self, x, y):
        """Start the filter at the first measurement, instead of at (0, 0)."""
        state = np.array([[x], [y], [0], [0]], np.float32)
        self.kf.statePre = state.copy()
        self.kf.statePost = state.copy()
        self.kf.errorCovPre = np.eye(4, dtype=np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.initialised = True

    def position(self):
        """Where the ball should be one frame from now (used to find it again)."""
        if not self.initialised:
            return None
        s = self.kf.statePost
        return float(s[0, 0] + s[2, 0]), float(s[1, 0] + s[3, 0])

    def predict(self, coordX, coordY):
        ''' This function estimates the position of the object'''
        now = time.time()
        if self.initialised:
            s = self.kf.statePost
            far = math.hypot(coordX - s[0, 0], coordY - s[1, 0]) > self.JUMP_PX
        else:
            far = True
        if far or now - self.last_time > self.RESET_AFTER:
            self._start_at(coordX, coordY)
        self.last_time = now
        measured = np.array([[np.float32(coordX)], [np.float32(coordY)]])
        self.kf.correct(measured)
        predicted = self.kf.predict()
        x, y = int(predicted[0, 0]), int(predicted[1, 0])
        return x, y

    def coast(self):
        """No detection this frame: carry the estimate forward, slowly losing speed."""
        if not self.initialised:
            return None
        predicted = self.kf.predict()
        state = self.kf.statePre.copy()
        state[2:] *= 0.9
        self.kf.statePost = state
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        return int(predicted[0, 0]), int(predicted[1, 0])

kf = KalmanFilter()

# ---------------- Camera and sliders ----------------
cap = cv.VideoCapture(args.camera)
if not cap.isOpened():
    send(0, 0)
    ser.close()
    raise SystemExit("Could not open camera %d" % args.camera)
cap.set(cv.CAP_PROP_BUFFERSIZE, 1)          # always work on the newest frame

win = 'Soccer ball'
cv.namedWindow(win)
cv.createTrackbar('Hough param2', win, 40, 100, lambda v: None)
cv.createTrackbar('Min pentagons', win, 1, 3, lambda v: None)
cv.createTrackbar('Corner tolerance %', win, 4, 10, lambda v: None)
cv.createTrackbar('Gain x0.1', win, 15, 50, lambda v: None)       # 15 = 1.5 rig-units/s per unit of error
cv.createTrackbar('Deadzone %', win, 5, 20, lambda v: None)

locked = False
last_r = 0.0
t_prev = time.time()
fps = 0.0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        now = time.time()
        dt = min(max(now - t_prev, 1e-3), 0.1)
        t_prev = now
        fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt
        h, w = frame.shape[:2]

        param2 = cv.getTrackbarPos('Hough param2', win)
        min_pent = cv.getTrackbarPos('Min pentagons', win)
        eps = max(cv.getTrackbarPos('Corner tolerance %', win), 1) / 100.0
        kp = cv.getTrackbarPos('Gain x0.1', win) / 10.0
        deadzone = cv.getTrackbarPos('Deadzone %', win) / 100.0

        # ---- 1. find the ball ----
        gray_raw = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray_circles = cv.GaussianBlur(gray_raw, (13, 13), 2)     # heavy blur for the circle search
        gray_detail = cv.GaussianBlur(gray_raw, (5, 5), 0)        # light blur keeps the pentagon corners
        candidates = find_candidates(gray_circles, gray_detail, param2, eps)

        pred = kf.position() if locked else None
        ball = choose_ball(candidates, pred, last_r, min_pent)
        if ball is None and locked:
            ball = hough_near(gray_circles, pred, last_r, param2)

        if ball is not None:
            if len(ball[3]) >= min_pent:
                locked = True                                      # a pentagon was seen: lock on
            last_r = ball[2] if last_r == 0 else 0.8 * last_r + 0.2 * ball[2]
        elif locked and now - kf.last_time > COAST_SECONDS:
            locked = False                                         # lost for too long: search again
            kf.reset()
            last_r = 0.0

        # ---- 2. estimate where the ball is (Kalman) ----
        if ball is not None:
            px, py = kf.predict(ball[0], ball[1])
            state = "TRACKING"
        elif locked:
            px, py = kf.coast()
            state = "COASTING"
        else:
            px = py = None
            state = "SEARCHING (rig holds)"

        # ---- 3. move the rig: pixels -> -1 .. 0 .. +1 -> pan / tilt (speed set by the gain) ----
        if px is not None:
            ex = clamp((px - w/2) / (w/2))                         # -1 (left) .. 0 .. +1 (right)
            ey = clamp((py - h/2) / (h/2))                         # -1 (top)  .. 0 .. +1 (bottom)
            if abs(ex) > deadzone: pan  = clamp(pan  - kp * ex * dt)
            if abs(ey) > deadzone: tilt = clamp(tilt + kp * ey * dt)
            if now - last_sent > SEND_INTERVAL:
                send(pan, tilt)
                last_sent = now

        # ---- drawing ----
        for (x, y, r, pents) in candidates:                        # every round shape: yellow
            cv.circle(frame, (x, y), r, (0, 255, 255), 1)
            for p in pents:
                cv.polylines(frame, [p], True, (255, 0, 0), 2)
        if ball is not None:
            cv.circle(frame, (ball[0], ball[1]), ball[2], (0, 255, 0), 2)
            cv.circle(frame, (ball[0], ball[1]), 3, (0, 0, 255), -1)
        if px is not None:
            cv.circle(frame, (px, py), 20, (255, 0, 0), 4)         # blue ring = Kalman estimate
        colour = {"TRACKING": (0, 255, 0), "COASTING": (0, 165, 255)}.get(state, (0, 0, 255))
        cv.drawMarker(frame, (w//2, h//2), (0, 255, 0), cv.MARKER_CROSS, 24, 1)
        cv.putText(frame, "%s  pan=%+.2f tilt=%+.2f  fps=%.0f" % (state, pan, tilt, fps),
                   (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        cv.imshow(win, frame)
        key = cv.waitKey(1) & 0xFF
        if key == ord('m'):
            print("param2 = %d, min pentagons = %d, corner tolerance = %.0f%%, gain = %.1f, deadzone = %.0f%%"
                  % (param2, min_pent, eps * 100, kp, deadzone * 100))
        if key == ord('q') or key == 27:
            break
finally:
    send(0, 0)                      # return the rig to the centre once, after the loop
    ser.close()
    cap.release()
    cv.destroyAllWindows()
