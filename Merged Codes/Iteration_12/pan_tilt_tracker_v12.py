#!/usr/bin/env python3
"""
Pan-tilt tracker with switchable objects.

  Object 1  Orange Ball  - found by COLOUR   (HSV range)
  Object 2  Soccer Ball  - found by SHAPE    (circle + pentagons)

Every frame:  camera -> find the active object -> Kalman filter smooths its position ->
              position as -1..0..+1 -> pan / tilt commands from -1 to +1 -> serial -> rig

CAMSHIFT (on for all three objects)
  The detector (colour blob / circle + pentagons) finds the object as before. While it sees the object,
  CamShift learns what the object looks like (a hue + saturation histogram). On the frames where the
  detector MISSES the object (partly covered by a hand, motion blur, glare), CamShift follows that
  appearance with a search window placed at the Kalman prediction, and hands its position to the Kalman
  filter. It gives up, and the old behaviour (Kalman coasting, then searching) takes over, when the match is
  poor, the window grows too big, it strays from the prediction, or it has run too long without the
  detector confirming. Switch it per object with the CamShift slider or key k.

WHEN THE OBJECT LEAVES THE PICTURE
  The Kalman filter predicts where the object is going. When the object is lost:
    1. COASTING   the rig keeps following the PREDICTED path (COAST_SECONDS; longer, EXIT_COAST_SECONDS, if the
                  object was last heading out of the picture)
    2. SEARCHING  the rig holds still for RETURN_DELAY_S in case the object comes back
    3. RETURNING  the rig drives back to the centre (pan 0, tilt 0) at RETURN_SPEED
  If the object is seen again at any point, tracking resumes from wherever the rig is.

PAN AND TILT DIRECTION
  INVERT_PAN and INVERT_TILT (below) set the default. While running, the Controls window has two switches,
  "Invert pan" and "Invert tilt" (or press p / t). They are not remembered: every start uses the code values.

DISABLING THE RIG (to train or change settings)
  Press d, or use the "Rig on 0/1" switch in the Controls window. The rig first drives back to the centre
  (at RETURN_SPEED) and then NO MORE COMMANDS are sent, so it stays still. Detection, tracking, the overlay and
  the log keep working, so you can tune the sliders freely. Press d again to switch the rig back on: it
  carries on from the centre. A "RIG OFF" label shows at the top right while it is disabled. Start with the
  rig disabled by setting RIG_ON_AT_START = False, or with --rig-off.

HOW THE SETTINGS WORK
  * The values you normally change are written in the OBJECTS list below. Edit them there.
  * Slider values are REMEMBERED: they are saved to tracker_settings.json when you quit (or
    press s) and loaded again next time, so you do not have to re-tune.
  * Remembered values win over the ones in the code. To go back to the code values: press r
    (resets the active object), set LOAD_SAVED = False, or delete tracker_settings.json.
  * Press m to print the active object's current values as a block you can paste into OBJECTS.

Run:   python3 pan_tilt_tracker.py                        (port and camera from the code)
       python3 pan_tilt_tracker.py --port /dev/ttyACM0 --camera 0
       python3 pan_tilt_tracker.py --no-rig                (no rig: commands are only counted and logged = mock rig)

TESTING WITHOUT THE RIG
  1. Record:  run with --no-rig and press v to start / stop recording the camera
              (saved in recordings/, together with a .times.txt file holding each frame's time).
  2. Replay:  python3 pan_tilt_tracker.py --video recordings/NAME.mp4 --log logs/NAME.csv
              The video is played through the same pipeline; nothing is sent to the rig.
              Add --headless --object 1 to process it without windows, as fast as possible.
  3. Plot:    python3 plot_log.py logs/NAME.csv        (statistics for the README + plots)
  A log can also be written during a live run: press l, or use --log FILE.

Keys:  1 2 3    switch object (or use the Object slider)      s  save the settings now
       i        show / hide the info overlay                  k  CamShift on / off for this object
                        (the overlay also draws a blue arrow: where the Kalman filter expects the object to go next)
       p        invert / un-invert the PAN direction          t  invert / un-invert the TILT direction
       v        start / stop recording the camera             d  disable / enable the rig (it centres first)
       l        start / stop logging measurements (CSV)       r  reset the active object to the code values
       m        print the values to paste                     c  recentre the rig        q / Esc  quit
"""

import argparse
import copy
import csv
import json
import math
import os
import time

import cv2 as cv
import numpy as np

# =====================================================================================
#  SETTINGS YOU CAN EDIT
# =====================================================================================
PORT = '/dev/ttyACM0'     # rig serial port (COM3 on Windows).         Override: --port
CAMERA_INDEX = 32         # camera number (try 0 if 32 does not open). Override: --camera
LOAD_SAVED = True         # True: use remembered values from tracker_settings.json if it exists
                          # False: always start from the values written in OBJECTS below
AUTO_SAVE = True          # True: remember the slider values when you quit
START_OBJECT = 1          # object to start with when nothing is remembered (1 = first in OBJECTS)

# Direction of the rig. False = the rig turns the normal way toward the object, True = the opposite way.
# These are the start-up values (switch them while running with the Controls window or keys p / t).
INVERT_PAN = False
INVERT_TILT = True

RIG_ON_AT_START = True    # False: start with the rig disabled (switch it on with key d). Override: --rig-off

# When the object is lost (it left the picture, or is hidden):
EXIT_COAST_SECONDS = 1.0  # keep following the predicted path this long if the object was last heading OUT of the picture
EDGE_MARGIN = 0.15        # "heading out" = its predicted position is within this fraction of an edge (or beyond it)
RETURN_TO_CENTRE = True   # True: drive the rig back to the centre when the object is not found again
RETURN_DELAY_S = 0.5      # wait this long after the prediction stops before going back (the object may reappear)
RETURN_SPEED = 0.5        # how fast the rig goes back to the centre, in rig units per second (1.0 = full range in 1 s)

# One entry per object. "mode" decides how it is found: "colour" or "shape".
# To add an Object 3, copy one of the entries, give it a new name and edit the values.
OBJECTS = [
    {
        "name": "Orange Ball",
        "mode": "colour",
        "hsv_low":  (6, 0, 217),     # lowest  H (0-179), S (0-255), V (0-255) that counts as the object
        "hsv_high": (47, 167, 252),   # highest H, S, V that counts as the object
        "min_area": 8000,            # blobs smaller than this many pixels are ignored
        "camshift": 1,               # 1 = CamShift follows the object when the detector misses it, 0 = off
        "gain": 8,                  # follow speed x0.1  (10 = 1.0 rig-unit per second per unit of error)
        "deadzone": 5,               # % of the half-frame: no movement while the object is this close to the centre
    },
    {
        "name": "Soccer Ball",
        "mode": "shape",
        "hough_param2": 40,          # circle detection threshold (lower finds more circles)
        "min_pentagons": 1,          # pentagons needed to FIND the ball (0 = accept any circle)
        "corner_tolerance": 4,       # % tolerance of the 5-corner test
        "camshift": 1,               # 1 = CamShift follows the ball when the circle search misses it, 0 = off
        "gain": 6,                  # follow speed x0.1
        "deadzone": 5,               # %
    },
    {
        "name": "Random",            # any object: tune the colour sliders on it, like the plain colour tracker
        "mode": "colour",
        "hsv_low":  (18, 0, 128),
        "hsv_high": (29, 138, 255),
        "min_area": 8000,
        "camshift": 1,
        "gain": 8,
        "deadzone": 5,
    },
]

# Colour of the object's name at the top of the picture, by object name. (Blue, Green, Red) - not (R, G, B).
TITLE_COLOURS = {
    "Orange Ball": (0, 128, 255),     # orange
    "Soccer Ball": (0, 0, 0),         # black (it gets a white outline so it stays readable)
    "Random":      (0, 255, 255),     # yellow
}

# ---- CamShift (advanced) ----
CAMSHIFT_MIN_CONF = 0.20      # follow only while at least this fraction (0-1) of the window matches the object
CAMSHIFT_MAX_GROWTH = 2.5     # give up if the window grows beyond this times its size when the object was learned
CAMSHIFT_GATE_PX = 100        # give up if the window centre is further than this from the Kalman prediction
CAMSHIFT_MAX_SURROUND = 0.6   # give up if the area around the window matches at least this fraction as well as the
                              # window does (the object does not stand out from its surroundings)
CAMSHIFT_MAX_SECONDS = 2.0    # give up after this long without the detector confirming the object
CAMSHIFT_REFRESH_S = 1.0      # relearn the object's appearance this often while the detector sees it
CAMSHIFT_MIN_PIXELS = 200     # learn the appearance only from at least this many pixels
CAMSHIFT_MIN_V = 40           # ignore very dark pixels (their hue is meaningless)

# ---- advanced (normally leave as they are) ----
ARROW_FRAMES = 8          # info overlay (key i): the arrow shows where the Kalman filter expects the object this many frames ahead
ARROW_MIN_SPEED = 1.0     # no arrow while the object moves slower than this (pixels per frame): the estimate only jitters then
SEND_INTERVAL = 0.04      # seconds between commands to the rig (25 per second)
COAST_SECONDS = 0.4       # keep following the predicted path this long when the object is not seen
BAUD = 115200
HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, 'tracker_settings.json')
LOG_DIR = os.path.join(HERE, 'logs')              # where key l puts the measurement logs
RECORD_DIR = os.path.join(HERE, 'recordings')     # where key v puts the recorded videos

# =====================================================================================
#  SLIDERS  (label, setting name, position inside the value or None, slider maximum)
# =====================================================================================
SLIDERS = [
    ("Colour: H low",        "hsv_low",          0,    179),
    ("Colour: H high",       "hsv_high",         0,    179),
    ("Colour: S low",        "hsv_low",          1,    255),
    ("Colour: S high",       "hsv_high",         1,    255),
    ("Colour: V low",        "hsv_low",          2,    255),
    ("Colour: V high",       "hsv_high",         2,    255),
    ("Shape: Hough param2",  "hough_param2",     None, 100),
    ("Shape: Min pentagons", "min_pentagons",    None, 3),
    ("Shape: Corner tol %",  "corner_tolerance", None, 10),
    ("CamShift 0=off 1=on",  "camshift",         None, 1),
    ("Gain x0.1",            "gain",             None, 50),
    ("Deadzone %",           "deadzone",         None, 20),
]
LABEL_OF = {(key, idx): label for label, key, idx, _ in SLIDERS}
WIN_VIEW, WIN_CTRL, WIN_MASK = 'Tracker', 'Controls', 'Detection view'
INVERT_PAN_LABEL, INVERT_TILT_LABEL = 'Invert pan 0/1', 'Invert tilt 0/1'    # switches for the whole rig, not per object
RIG_LABEL = 'Rig on 0/1'


# =====================================================================================
#  Remembering the settings
# =====================================================================================
def coerce(default, value):
    """Turn a remembered value into the same type as the value written in the code."""
    if isinstance(default, tuple):
        if not isinstance(value, (list, tuple)) or len(value) != len(default):
            raise ValueError("expected %d numbers" % len(default))
        return tuple(int(v) for v in value)
    return int(value)


def load_saved(objects, path):
    """Replace the code values by the remembered ones. Returns the remembered last object name."""
    if not os.path.exists(path):
        print("No remembered settings yet: using the values written in the code.")
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as err:
        print("Could not read %s (%s): using the values written in the code." % (path, err))
        return None

    remembered = data.get("objects", {})
    count = 0
    for obj in objects:
        saved = remembered.get(obj["name"]) if isinstance(remembered, dict) else None
        if not isinstance(saved, dict):
            continue
        for key, value in saved.items():
            if key in ("name", "mode") or key not in obj:
                continue
            try:
                obj[key] = coerce(obj[key], value)
                count += 1
            except (TypeError, ValueError):
                print("Ignored a bad remembered value for %s / %s" % (obj["name"], key))
    print("Loaded %d remembered values from %s" % (count, path))
    last = data.get("last_object")
    return last if isinstance(last, str) else None


def save_settings(objects, current_name, path):
    data = {
        "last_object": current_name,
        "objects": {o["name"]: {k: v for k, v in o.items() if k not in ("name", "mode")} for o in objects},
    }
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)                 # replace in one step so a crash cannot leave half a file
        return True
    except OSError as err:
        print("Could not save the settings to %s: %s" % (path, err))
        return False


def as_code(obj):
    """The object's values as text that can be pasted into OBJECTS."""
    lines = ["    {"] + ["        %r: %r," % (k, v) for k, v in obj.items()] + ["    },"]
    return "\n".join(lines)


# =====================================================================================
#  Rig
# =====================================================================================
def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


class Clock:
    """Time source. Live: the real clock. Replay: the recording's own frame times, so a replay
    behaves like the original run however fast it is processed."""
    replay_time = None


def now():
    return time.time() if Clock.replay_time is None else Clock.replay_time


class Rig:
    """Sends 'pan tilt' lines (each from -1 to +1) to the rig.
    port=None is a MOCK rig: the commands are clamped, counted and remembered, but go nowhere."""

    def __init__(self, port, baud=BAUD):
        self.ser = None
        self.error = ""
        self.mock = not port
        self.last = (0.0, 0.0)          # the last command sent
        self.count = 0                  # how many commands were sent
        if port:
            try:
                import serial
            except ImportError:
                raise SystemExit("pyserial is missing: run  pip install pyserial")
            try:
                self.ser = serial.Serial(port, baud, timeout=0.05)
            except (serial.SerialException, OSError) as err:
                raise SystemExit("Could not open the rig on %s: %s\n"
                                 "(check the port with: ls /dev/ttyACM* /dev/ttyUSB*, close the Serial Monitor, "
                                 "or run with --no-rig)" % (port, err))
            time.sleep(2)                    # the Arduino resets when the port opens
            self.ser.reset_input_buffer()
        self.send(0, 0)

    def send(self, pan, tilt):
        """Returns True if the command was sent (or accepted by the mock rig)."""
        pan, tilt = clamp(pan), clamp(tilt)
        if self.ser is None and not self.mock:
            return False                     # the cable failed earlier
        self.last = (pan, tilt)
        self.count += 1
        if self.mock:
            return True
        try:
            self.ser.write(f"{pan:.3f} {tilt:.3f}\n".encode())
            self.ser.read_all()              # discard the "OK" reply
            return True
        except Exception as err:             # unplugged cable etc.: keep the window alive
            self.error = "RIG ERROR: %s" % err
            self.ser = None
            return False

    def close(self):
        if self.ser is not None:
            try:
                self.send(0, 0)
                self.ser.close()
            except Exception:
                pass


# =====================================================================================
#  Shape detection (circle + pentagons)
# =====================================================================================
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


# =====================================================================================
#  Colour detection
# =====================================================================================
def detect_colour(frame, obj):
    """Largest blob inside the object's HSV range. Returns ((cx, cy, contour) or None, mask)."""
    frame_HSV = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(frame_HSV, tuple(obj["hsv_low"]), tuple(obj["hsv_high"]))
    # Clean image
    mask = cv.erode(mask, cv.getStructuringElement(cv.MORPH_RECT, (5, 5)), iterations=1)
    mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_RECT, (5, 5)), iterations=1)
    contours, _ = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    best, best_area = None, obj["min_area"]
    for contour in contours:
        area = cv.contourArea(contour)
        if area > best_area:
            best, best_area = contour, area
    if best is None:
        return None, mask
    M = cv.moments(best)
    if M['m00'] == 0:
        return None, mask
    return (int(M['m10'] / M['m00']), int(M['m01'] / M['m00']), best), mask


def circle_around(contour, gray_blurred):
    """A Hough circle whose centre lies inside the blob, else the blob's own enclosing circle."""
    circles = cv.HoughCircles(gray_blurred, cv.HOUGH_GRADIENT, dp=1, minDist=50,
                              param1=100, param2=40, minRadius=15, maxRadius=150)
    if circles is not None:
        for (hx, hy, hr) in np.around(circles[0]).astype(int):
            if cv.pointPolygonTest(contour, (float(hx), float(hy)), False) >= 0:
                return int(hx), int(hy), int(hr)
    (ex_c, ey_c), er = cv.minEnclosingCircle(contour)
    return int(ex_c), int(ey_c), int(er)


# =====================================================================================
#  Kalman filter
# =====================================================================================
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
        """Where the object should be one frame from now (used to find it again)."""
        if not self.initialised:
            return None
        s = self.kf.statePost
        return float(s[0, 0] + s[2, 0]), float(s[1, 0] + s[3, 0])

    def velocity(self):
        """The estimated speed of the object in pixels per frame, (vx, vy), or None."""
        if not self.initialised:
            return None
        s = self.kf.statePost
        return float(s[2, 0]), float(s[3, 0])

    def predict(self, coordX, coordY):
        ''' This function estimates the position of the object'''
        t = now()
        if self.initialised:
            s = self.kf.statePost
            far = math.hypot(coordX - s[0, 0], coordY - s[1, 0]) > self.JUMP_PX
        else:
            far = True
        if far or t - self.last_time > self.RESET_AFTER:
            self._start_at(coordX, coordY)
        self.last_time = t
        measured = np.array([[np.float32(coordX)], [np.float32(coordY)]])
        self.kf.correct(measured)
        predicted = self.kf.predict()
        return int(predicted[0, 0]), int(predicted[1, 0])

    def coast(self):
        """Not seen this frame: carry the estimate forward, slowly losing speed."""
        if not self.initialised:
            return None
        predicted = self.kf.predict()
        state = self.kf.statePre.copy()
        state[2:] *= 0.9
        self.kf.statePost = state
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        return int(predicted[0, 0]), int(predicted[1, 0])


# =====================================================================================
#  CamShift (appearance tracker that bridges the frames the detector misses)
# =====================================================================================
class CamShiftTracker:
    """Learns the object's appearance while the normal detector sees it, and follows that appearance with
    cv.CamShift when the detector misses.

    Learning: a hue + saturation histogram of the object's pixels.
    Following: every pixel of the frame is scored by how well its hue and saturation match the histogram
    (the 'back projection'), and cv.CamShift moves a search window to the densest part of that image. It also
    resizes and rotates the window, so it reports the object's size and orientation."""

    TERM_CRIT = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 1)

    def __init__(self):
        self.reset()

    def reset(self):
        self.hist = None            # what the object looks like
        self.window = None          # search window (x, y, w, h)
        self.seed_area = 0          # window area when the appearance was learned
        self.learned_at = -1e9      # when the appearance was last learned
        self.confirmed_at = -1e9    # when the detector last saw the object
        self.rect = None            # rotated box ((cx, cy), (w, h), angle) from the last successful follow
        self.conf = 0.0             # how well the last window matched (0-1)

    @property
    def active(self):
        return self.hist is not None

    def _learn(self, hsv, bbox, roi_mask):
        """Build the histogram from the pixels of the object (roi_mask, same size as the bbox crop)."""
        x, y, w, h = bbox
        crop = hsv[y:y + h, x:x + w]
        valid = cv.inRange(crop, (0, 0, CAMSHIFT_MIN_V), (179, 255, 255))      # leave out very dark pixels
        mask = cv.bitwise_and(roi_mask, valid)
        if cv.countNonZero(mask) < CAMSHIFT_MIN_PIXELS:
            return False
        hist = cv.calcHist([crop], [0, 1], mask, [30, 32], [0, 180, 0, 256])
        cv.normalize(hist, hist, 0, 255, cv.NORM_MINMAX)
        self.hist = hist
        self.seed_area = w * h
        return True

    def confirm(self, hsv, bbox, roi_mask, t):
        """The detector sees the object inside bbox (x, y, w, h); roi_mask marks its pixels in that box.
        Re-centre the window on it, and learn (or refresh) the appearance."""
        H, W = hsv.shape[:2]
        x, y, w, h = bbox
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        bbox = (x0, y0, x1 - x0, y1 - y0)
        roi_mask = roi_mask[y0 - y:y1 - y, x0 - x:x1 - x]
        if not self.active or t - self.learned_at >= CAMSHIFT_REFRESH_S:
            if self._learn(hsv, bbox, roi_mask):
                self.learned_at = t
        self.window = bbox
        self.confirmed_at = t
        self.rect = None

    def confirm_contour(self, hsv, contour, t):
        """Colour detector: the object is the blob inside this contour."""
        bbox = cv.boundingRect(contour)
        x, y, w, h = bbox
        mask = np.zeros((h, w), np.uint8)
        cv.drawContours(mask, [contour - np.array([[x, y]])], -1, 255, -1)
        self.confirm(hsv, bbox, mask, t)

    def confirm_circle(self, hsv, cx, cy, r, t):
        """Shape detector: the object is the ball inside this circle."""
        x, y, d = cx - r, cy - r, 2 * r
        mask = np.zeros((d, d), np.uint8)
        cv.circle(mask, (r, r), max(int(r * 0.9), 1), 255, -1)       # a little inside the rim
        self.confirm(hsv, (x, y, d, d), mask, t)

    def follow(self, hsv, predicted, t):
        """The detector missed the object. Look for it by appearance, with the search window put at the
        Kalman prediction. Returns its (x, y), or None (and forgets the object) if it cannot be trusted."""
        if not self.active or self.window is None:
            return None
        if t - self.confirmed_at > CAMSHIFT_MAX_SECONDS:            # too long without the detector's agreement
            self.reset()
            return None
        H, W = hsv.shape[:2]
        wx, wy, ww, wh = self.window
        cx, cy = predicted if predicted is not None else (wx + ww / 2.0, wy + wh / 2.0)
        x = int(min(max(cx - ww / 2.0, 0), max(W - ww, 0)))
        y = int(min(max(cy - wh / 2.0, 0), max(H - wh, 0)))

        dst = cv.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        dst[hsv[:, :, 2] < CAMSHIFT_MIN_V] = 0                       # very dark pixels do not count
        rect, window = cv.CamShift(dst, (x, y, ww, wh), self.TERM_CRIT)
        rx, ry, rw, rh = window
        if rw < 4 or rh < 4:
            self.reset()
            return None
        inner = dst[ry:ry + rh, rx:rx + rw]
        self.conf = float(inner.mean()) / 255.0
        # the ring around the window (half a window wide): the object must stand out from it
        outer = dst[max(ry - rh // 2, 0):ry + rh + rh // 2, max(rx - rw // 2, 0):rx + rw + rw // 2]
        ring_n = outer.size - inner.size
        ring_mean = (float(outer.sum()) - float(inner.sum())) / ring_n / 255.0 if ring_n > 0 else 0.0
        (px, py), _, _ = rect
        if (self.conf < CAMSHIFT_MIN_CONF                            # does not look like the object
                or ring_mean > CAMSHIFT_MAX_SURROUND * self.conf     # the surroundings match just as well
                or rw * rh > CAMSHIFT_MAX_GROWTH * self.seed_area    # grew onto the background
                or (predicted is not None and math.hypot(px - predicted[0], py - predicted[1]) > CAMSHIFT_GATE_PX)):
            self.reset()
            return None
        self.window, self.rect = window, rect
        return int(px), int(py)


# =====================================================================================
#  Sliders  <->  the active object's values
# =====================================================================================
def push_to_sliders(obj):
    """Show the object's values on the sliders; sliders the object does not use go to 0."""
    for label, key, idx, vmax in SLIDERS:
        if key in obj:
            value = obj[key][idx] if idx is not None else obj[key]
            cv.setTrackbarPos(label, WIN_CTRL, int(max(0, min(vmax, value))))
        else:
            cv.setTrackbarPos(label, WIN_CTRL, 0)


def pull_from_sliders(obj):
    """Copy the slider positions into the object (only the settings that object has)."""
    for label, key, idx, vmax in SLIDERS:
        if key not in obj:
            continue
        v = cv.getTrackbarPos(label, WIN_CTRL)
        if v < 0:
            continue
        if idx is None:
            obj[key] = v
        else:
            t = list(obj[key])
            t[idx] = v
            obj[key] = tuple(t)
    if "hsv_low" in obj:                      # keep every low value below its high value
        lo, hi = list(obj["hsv_low"]), list(obj["hsv_high"])
        for i in range(3):
            if lo[i] >= hi[i]:
                if hi[i] > 0:
                    lo[i] = hi[i] - 1
                else:
                    hi[i] = 1
                cv.setTrackbarPos(LABEL_OF[("hsv_low", i)], WIN_CTRL, lo[i])
                cv.setTrackbarPos(LABEL_OF[("hsv_high", i)], WIN_CTRL, hi[i])
        obj["hsv_low"], obj["hsv_high"] = tuple(lo), tuple(hi)


# =====================================================================================
#  Development and testing tools: measurement log, video recorder, replay times
# =====================================================================================
LOG_COLUMNS = ["t", "frame", "object", "state", "source", "det_x", "det_y", "est_x", "est_y",
               "err_x", "err_y", "err_px", "pan", "tilt", "sent", "fps", "proc_ms"]


def timestamped(folder, prefix, ext):
    """A new file name such as logs/log_20261209_143005.csv"""
    return os.path.join(folder, time.strftime(prefix + "_%Y%m%d_%H%M%S") + ext)


class CsvLog:
    """Writes one row per frame: the detection, the Kalman estimate, the centring error, the pan / tilt
    command, the speed. plot_log.py turns the file into statistics and plots for the README."""

    def __init__(self):
        self.f = None
        self.writer = None
        self.path = ""

    @property
    def active(self):
        return self.f is not None

    def start(self, path):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "w", newline="")
        except OSError as err:
            print("Could not start the log %s: %s" % (path, err))
            self.f = None
            return
        self.writer = csv.writer(self.f)
        self.writer.writerow(LOG_COLUMNS)
        self.path = path
        print("Logging measurements to", path)

    def write(self, row):
        if self.f is not None:
            self.writer.writerow(row)

    def stop(self):
        if self.f is not None:
            self.f.close()
            self.f = None
        return self.path


class Recorder:
    """Saves the RAW camera frames (no overlay) and the time of every frame, so the run can be replayed
    later with --video. The times go in NAME.mp4.times.txt, so the replay keeps the original timing."""

    def __init__(self):
        self.writer = None
        self.path = ""
        self.times = []
        self.t0 = 0.0

    @property
    def active(self):
        return self.writer is not None

    def start(self, path, size, t):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        except OSError as err:
            print("Could not create the recording folder: %s" % err)
            return
        writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*'mp4v'), 30.0, size)
        if not writer.isOpened():
            print("Could not start recording to", path)
            return
        self.writer, self.path, self.times, self.t0 = writer, path, [], t
        print("Recording the camera to", path)

    def write(self, frame, t):
        if self.writer is not None:
            self.writer.write(frame)
            self.times.append(t - self.t0)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            try:
                with open(self.path + ".times.txt", "w") as f:
                    f.write("\n".join("%.4f" % t for t in self.times))
            except OSError as err:
                print("Could not save the frame times: %s" % err)
        return self.path


def load_times(video_path):
    """The frame times saved next to a recording, or None if there are none."""
    try:
        with open(video_path + ".times.txt") as f:
            return [float(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return None


# =====================================================================================
#  Info overlay (key i)
# =====================================================================================
def put_outlined(frame, text, org, colour, scale=0.7):
    """Text with a thin outline (the same text 1 px to every side, so it stays aligned and readable on any picture)."""
    ring = (255, 255, 255) if sum(colour) < 200 else (0, 0, 0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv.putText(frame, text, (org[0] + dx, org[1] + dy), cv.FONT_HERSHEY_SIMPLEX, scale, ring, 1, cv.LINE_AA)
    cv.putText(frame, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv.LINE_AA)


def draw_info(frame, lines, top=100):
    """Draw the monitoring lines on a dark panel. lines = [(text, (b, g, r)), ...]"""
    line_h = 20
    shade = frame.copy()
    cv.rectangle(shade, (5, top - 18), (440, top - 18 + line_h * len(lines) + 8), (0, 0, 0), -1)
    cv.addWeighted(shade, 0.55, frame, 0.45, 0, frame)
    for i, (text, colour) in enumerate(lines):
        cv.putText(frame, text, (12, top + i * line_h), cv.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)


# =====================================================================================
#  Main program
# =====================================================================================
def main():
    parser = argparse.ArgumentParser(description='Track an object by colour or shape and move the pan-tilt rig.')
    parser.add_argument('--camera', default=CAMERA_INDEX, type=int, help='camera number (default: CAMERA_INDEX)')
    parser.add_argument('--port', default=PORT, help='rig serial port (default: PORT)')
    parser.add_argument('--no-rig', action='store_true',
                        help='do not connect to the rig: commands are only counted and logged (mock rig)')
    parser.add_argument('--settings', default=SETTINGS_FILE, help='file that remembers the settings')
    parser.add_argument('--video', help='replay a recorded video instead of using the camera (no rig is used)')
    parser.add_argument('--record', help='record the raw camera frames to this file (or press v)')
    parser.add_argument('--log', help='write the measurements to this CSV file (or press l)')
    parser.add_argument('--headless', action='store_true', help='with --video: no windows, as fast as possible')
    parser.add_argument('--object', type=int, help='start with this object number')
    parser.add_argument('--rig-off', action='store_true', help='start with the rig disabled (no commands are sent; key d switches it on)')
    parser.add_argument('--invert-pan', type=int, choices=(0, 1), help='1 = invert the pan direction, 0 = normal (default: INVERT_PAN)')
    parser.add_argument('--invert-tilt', type=int, choices=(0, 1), help='1 = invert the tilt direction, 0 = normal (default: INVERT_TILT)')
    args = parser.parse_args()
    invert_pan = bool(INVERT_PAN if args.invert_pan is None else args.invert_pan)
    invert_tilt = bool(INVERT_TILT if args.invert_tilt is None else args.invert_tilt)
    rig_on = RIG_ON_AT_START and not args.rig_off
    if args.headless and not args.video:
        parser.error('--headless needs --video')
    show = not args.headless
    replay = bool(args.video)

    # ---- settings: code values first, then remembered values on top ----
    objects = copy.deepcopy(OBJECTS)
    names = [o["name"] for o in objects]
    current = min(max(START_OBJECT, 1), len(objects))
    if LOAD_SAVED:
        last = load_saved(objects, args.settings)
        if last in names:
            current = names.index(last) + 1
    else:
        print("LOAD_SAVED is False: using the values written in the code.")
    if args.object is not None:
        if not 1 <= args.object <= len(objects):
            parser.error('--object must be between 1 and %d' % len(objects))
        current = args.object

    use_rig = not (args.no_rig or replay)               # a replay never moves the real rig
    rig = Rig(args.port if use_rig else None)
    if not use_rig:
        print("No rig: commands are counted and logged, nothing is sent.")

    cap = cv.VideoCapture(args.video if replay else args.camera)
    if not cap.isOpened():
        rig.close()
        if replay:
            raise SystemExit("Could not open the video %s" % args.video)
        raise SystemExit("Could not open camera %d (try --camera 0)" % args.camera)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)         # always work on the newest frame
    video_fps = (cap.get(cv.CAP_PROP_FPS) or 30.0) if replay else 30.0
    times = load_times(args.video) if replay else None
    if replay:
        print("Replaying %s (%s)" % (args.video, "original frame times" if times else "%.0f fps assumed" % video_fps))

    # ---- windows and sliders ----
    obj_slider = 'Object (1-%d)' % len(objects)
    if show:
        cv.namedWindow(WIN_VIEW)
        cv.namedWindow(WIN_CTRL)
        cv.namedWindow(WIN_MASK)
        cv.createTrackbar(obj_slider, WIN_CTRL, current, len(objects), lambda v: None)
        for label, key, idx, vmax in SLIDERS:
            cv.createTrackbar(label, WIN_CTRL, 0, vmax, lambda v: None)
        cv.createTrackbar(INVERT_PAN_LABEL, WIN_CTRL, int(invert_pan), 1, lambda v: None)
        cv.createTrackbar(INVERT_TILT_LABEL, WIN_CTRL, int(invert_tilt), 1, lambda v: None)
        cv.createTrackbar(RIG_LABEL, WIN_CTRL, int(rig_on), 1, lambda v: None)
        push_to_sliders(objects[current - 1])

    kf = KalmanFilter()
    camshift = CamShiftTracker()
    log, recorder = CsvLog(), Recorder()
    record_request, log_request = args.record, args.log
    show_info = False               # key i
    locked = False                  # True while we know where the object is (or just was)
    last_r = 0.0
    coast_limit = COAST_SECONDS     # how long the prediction may run after the object is lost
    parking = False                 # True while the rig is driving to the centre because it was just disabled
    pan = tilt = 0.0
    last_sent = -1e9
    t_prev = None
    t_first = None
    prev_wall = time.perf_counter()
    fps = 0.0
    frame_no = 0
    print("Starting with Object %d: %s" % (current, objects[current - 1]["name"]))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_start = time.perf_counter()                       # real time: for fps and latency
            if replay:                                              # replay: use the recorded frame times
                Clock.replay_time = times[frame_no] if times and frame_no < len(times) else frame_no / video_fps
            t = now()
            if t_first is None:
                t_first = t
            dt = 1 / 30.0 if t_prev is None else min(max(t - t_prev, 1e-3), 0.1)
            t_prev = t
            wall_dt = max(frame_start - prev_wall, 1e-3)
            prev_wall = frame_start
            fps = 0.9 * fps + 0.1 / wall_dt if fps else 1.0 / wall_dt
            h, w = frame.shape[:2]

            # ---- tools started from the command line, and recording of the raw frame ----
            if record_request and not recorder.active:
                recorder.start(record_request, (w, h), t)
                record_request = None
            if log_request and not log.active:
                log.start(log_request)
                log_request = None
            recorder.write(frame, t)                                # raw frame, before anything is drawn on it

            # ---- which object? (slider or number keys) ----
            if show:
                pos = cv.getTrackbarPos(obj_slider, WIN_CTRL)
                if pos < 1 or pos > len(objects):
                    pos = min(max(pos, 1), len(objects))
                    cv.setTrackbarPos(obj_slider, WIN_CTRL, pos)
                if pos != current:
                    current = pos
                    push_to_sliders(objects[current - 1])
                    locked, last_r = False, 0.0
                    kf.reset()
                    camshift.reset()
                    print("Switched to Object %d: %s" % (current, objects[current - 1]["name"]))
                else:
                    pull_from_sliders(objects[current - 1])
                invert_pan = bool(cv.getTrackbarPos(INVERT_PAN_LABEL, WIN_CTRL))
                invert_tilt = bool(cv.getTrackbarPos(INVERT_TILT_LABEL, WIN_CTRL))
                rig_on_now = bool(cv.getTrackbarPos(RIG_LABEL, WIN_CTRL))
                if rig_on and not rig_on_now:
                    parking = True                          # just disabled: go to the centre first
                elif rig_on_now:
                    parking = False
                rig_on = rig_on_now
            obj = objects[current - 1]
            kp = obj["gain"] / 10.0
            deadzone = obj["deadzone"] / 100.0

            # ---- 1. find the object ----
            found = None                                    # (x, y) of the object, if seen this frame
            gray_raw = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            gray_circles = cv.GaussianBlur(gray_raw, (13, 13), 2)

            if obj["mode"] == "colour":
                hit, mask = detect_colour(frame, obj)
                view = cv.bitwise_not(mask) if show else None   # object shows black on white
                candidates, ball = [], None
                if hit is not None:
                    found = (hit[0], hit[1])
            else:
                gray_detail = cv.GaussianBlur(gray_raw, (5, 5), 0)
                min_pent = obj["min_pentagons"]
                candidates = find_candidates(gray_circles, gray_detail, obj["hough_param2"],
                                             max(obj["corner_tolerance"], 1) / 100.0)
                pred = kf.position() if locked else None
                ball = choose_ball(candidates, pred, last_r, min_pent)
                if ball is None and locked:
                    ball = hough_near(gray_circles, pred, last_r, obj["hough_param2"])
                view = gray_circles                         # what the circle search sees
                hit = None
                if ball is not None:
                    found = (ball[0], ball[1])
                    if len(ball[3]) >= min_pent:
                        locked = True                       # a pentagon was seen: lock on
                    last_r = ball[2] if last_r == 0 else 0.8 * last_r + 0.2 * ball[2]

            # ---- 1b. CamShift: learn the object while the detector sees it, follow it when the detector misses ----
            source = "detector" if found is not None else "none"
            if obj.get("camshift", 0):
                hsv_frame = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
                if found is not None:
                    if obj["mode"] == "colour":
                        camshift.confirm_contour(hsv_frame, hit[2], t)
                    else:
                        camshift.confirm_circle(hsv_frame, ball[0], ball[1], ball[2], t)
                elif camshift.active:
                    cam_pos = camshift.follow(hsv_frame, kf.position() if locked else None, t)
                    if cam_pos is not None:
                        found, source = cam_pos, "camshift"
            else:
                camshift.reset()

            # ---- 2. estimate where it is (Kalman) ----
            returning = False
            if found is not None:
                px, py = kf.predict(found[0], found[1])
                locked = True
                state = "TRACKING"
                coast_limit = COAST_SECONDS
            else:
                if locked:
                    # Was it heading out of the picture? Then keep following its predicted path for longer.
                    ahead = kf.position()
                    leaving = ahead is not None and (ahead[0] < EDGE_MARGIN * w or ahead[0] > (1 - EDGE_MARGIN) * w
                                                     or ahead[1] < EDGE_MARGIN * h or ahead[1] > (1 - EDGE_MARGIN) * h)
                    coast_limit = EXIT_COAST_SECONDS if leaving else COAST_SECONDS
                if locked and t - kf.last_time <= coast_limit:
                    px, py = kf.coast()
                    state = "COASTING"
                else:
                    if locked:                              # lost for too long: search again
                        locked, last_r = False, 0.0
                        kf.reset()
                    camshift.reset()
                    px = py = None
                    lost_for = t - kf.last_time - coast_limit      # time since the prediction ran out
                    if RETURN_TO_CENTRE and lost_for >= RETURN_DELAY_S and (pan != 0.0 or tilt != 0.0):
                        returning = True
                        state = "RETURNING (to centre)"
                    else:
                        state = "SEARCHING (rig holds)"

            # ---- 3. move the rig: pixels -> -1 .. 0 .. +1 -> pan / tilt ----
            sent_now = False
            if not rig_on:                                  # rig disabled: only drive to the centre once, then stay silent
                if parking:
                    step = RETURN_SPEED * dt
                    pan -= math.copysign(min(abs(pan), step), pan)
                    tilt -= math.copysign(min(abs(tilt), step), tilt)
                    if pan == 0.0 and tilt == 0.0:
                        sent_now = rig.send(0, 0)           # arrived: exact centre, then nothing more is sent
                        last_sent = t
                        parking = False
                    elif t - last_sent > SEND_INTERVAL:
                        sent_now = rig.send(pan, tilt)
                        last_sent = t
            elif px is not None:
                ex = clamp((px - w / 2) / (w / 2))          # -1 (left) .. 0 .. +1 (right)
                ey = clamp((py - h / 2) / (h / 2))          # -1 (top)  .. 0 .. +1 (bottom)
                pan_dir = 1.0 if invert_pan else -1.0       # normal: object to the right -> pan decreases
                tilt_dir = -1.0 if invert_tilt else 1.0     # normal: object below -> tilt increases
                if abs(ex) > deadzone:
                    pan = clamp(pan + pan_dir * kp * ex * dt)
                if abs(ey) > deadzone:
                    tilt = clamp(tilt + tilt_dir * kp * ey * dt)
                if t - last_sent > SEND_INTERVAL:
                    sent_now = rig.send(pan, tilt)
                    last_sent = t
            elif returning:                                 # nobody found: drive back to the centre
                step = RETURN_SPEED * dt
                pan -= math.copysign(min(abs(pan), step), pan)
                tilt -= math.copysign(min(abs(tilt), step), tilt)
                if pan == 0.0 and tilt == 0.0:              # arrived: make sure the rig gets the exact centre
                    sent_now = rig.send(0, 0)
                    last_sent = t
                elif t - last_sent > SEND_INTERVAL:
                    sent_now = rig.send(pan, tilt)
                    last_sent = t
            proc_ms = (time.perf_counter() - frame_start) * 1000    # detection -> command: the latency

            # ---- centring error of the detection (0 = in the middle of the frame) ----
            if found is not None:
                err_x = (found[0] - w / 2) / (w / 2)
                err_y = (found[1] - h / 2) / (h / 2)
                err_px = math.hypot(found[0] - w / 2, found[1] - h / 2)
            else:
                err_x = err_y = err_px = None

            if log.active:
                def fmt(v, n=4):
                    return "" if v is None else round(v, n)
                log.write([round(t - t_first, 4), frame_no, obj["name"], state.split()[0], source,
                           fmt(found and found[0], 1), fmt(found and found[1], 1), fmt(px, 1), fmt(py, 1),
                           fmt(err_x), fmt(err_y), fmt(err_px, 1), round(pan, 4), round(tilt, 4),
                           int(sent_now), round(fps, 1), round(proc_ms, 2)])

            if show:
                # ---- drawing ----
                if obj["mode"] == "colour":
                    if hit is not None:
                        cv.drawContours(frame, [hit[2]], -1, (0, 255, 0), 2)
                        cv.circle(frame, (hit[0], hit[1]), 20, (0, 0, 255), -1)          # red = detected centre
                        ring = circle_around(hit[2], gray_circles)
                        cv.circle(frame, (ring[0], ring[1]), ring[2], (0, 255, 0), 2)    # green outline
                        cv.circle(frame, (ring[0], ring[1]), 2, (0, 0, 255), 3)
                else:
                    for (x, y, r, pents) in candidates:                                  # every round shape: yellow
                        cv.circle(frame, (x, y), r, (0, 255, 255), 1)
                        for p in pents:
                            cv.polylines(frame, [p], True, (255, 0, 0), 2)
                    if ball is not None:
                        cv.circle(frame, (ball[0], ball[1]), ball[2], (0, 255, 0), 2)
                        cv.circle(frame, (ball[0], ball[1]), 3, (0, 0, 255), -1)
                if source == "camshift" and camshift.rect is not None:                   # magenta box = CamShift
                    cv.polylines(frame, [cv.boxPoints(camshift.rect).astype(np.int32)], True, (255, 0, 255), 2)
                if px is not None:
                    cv.circle(frame, (px, py), 20, (255, 0, 0), 4)                       # blue ring = Kalman estimate
                unused = "shape" if obj["mode"] == "colour" else "colour"
                cv.drawMarker(frame, (w // 2, h // 2), (0, 255, 0), cv.MARKER_CROSS, 24, 1)   # frame centre
                title = "Object %d: %s (%s)" % (current, obj["name"], obj["mode"].capitalize())
                title_colour = TITLE_COLOURS.get(obj["name"], (255, 255, 255))
                ring = (255, 255, 255) if sum(title_colour) < 200 else (0, 0, 0)       # outline: white for dark text, else black
                for dx in (-1, 0, 1):                       # outline = the same text 1 px to every side (stays perfectly aligned)
                    for dy in (-1, 0, 1):
                        if dx or dy:
                            cv.putText(frame, title, (10 + dx, 25 + dy), cv.FONT_HERSHEY_SIMPLEX, 0.7, ring, 1, cv.LINE_AA)
                cv.putText(frame, title, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.7, title_colour, 1, cv.LINE_AA)
                cv.putText(frame, "%s sliders are not used for this object" % unused.capitalize(),
                           (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                if not rig_on:
                    put_outlined(frame, "RIG OFF - centring" if parking else "RIG OFF", (w - 230, 25), (0, 215, 255))
                if rig.error:
                    cv.putText(frame, rig.error[:70], (10, 72), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                if show_info and px is not None:                                         # key i: arrow = Kalman prediction
                    vel = kf.velocity()
                    if vel is not None and math.hypot(vel[0], vel[1]) >= ARROW_MIN_SPEED:
                        tip = (int(px + ARROW_FRAMES * vel[0]), int(py + ARROW_FRAMES * vel[1]))
                        cv.arrowedLine(frame, (px, py), tip, (255, 0, 0), 3, cv.LINE_AA, 0, 0.3)
                if show_info:                                                            # key i
                    state_colour = {"TRACKING": (0, 255, 0), "COASTING": (0, 165, 255),
                                    "RETURNING (to centre)": (255, 200, 0)}.get(state, (0, 255, 255))
                    white = (255, 255, 255)
                    if source == "camshift":
                        src_text = "CamShift (match %.0f %%, angle %d deg)" % (100 * camshift.conf, camshift.rect[2])
                    else:
                        src_text = {"detector": "detector", "none": "-"}[source]
                    info = [("State:  %s" % state, state_colour),
                            ("Pan: %s    Tilt: %s" % ("inverted" if invert_pan else "normal", "inverted" if invert_tilt else "normal"), white),
                            ("Source:  %s    CamShift: %s" % (src_text, "on" if obj.get("camshift", 0) else "off"), white),
                            ("Command sent:  pan %+.3f   tilt %+.3f" % rig.last, white)]
                    if found is not None:
                        info.append(("Detected:  (%d, %d)    Centre:  (%d, %d)" % (found[0], found[1], w // 2, h // 2), white))
                        info.append(("Centring error:  x %+.2f   y %+.2f   (%d px)" % (err_x, err_y, err_px), white))
                    else:
                        info.append(("Detected:  none    Centre:  (%d, %d)" % (w // 2, h // 2), white))
                        info.append(("Centring error:  -", white))
                    info.append(("FPS: %.0f     Latency: %.1f ms" % (fps, proc_ms), white))
                    info.append(("Rig: %s%s     Commands sent: %d" % ("mock (nothing sent)" if rig.mock else "connected", "" if rig_on else "  DISABLED", rig.count), white))
                    if replay:
                        info.append(("Replay:  t = %.1f s   frame %d" % (t - t_first, frame_no), white))
                    if log.active:
                        info.append(("LOG  " + os.path.basename(log.path), (0, 255, 0)))
                    if recorder.active:
                        info.append(("REC  " + os.path.basename(recorder.path), (0, 255, 0)))
                    draw_info(frame, info)
                cv.putText(frame, "1-%d object | i info | k camshift | p t invert | d rig on/off | v rec | l log | s save | r reset | c centre | q quit"
                           % len(objects), (10, h - 10), cv.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1)

                cv.imshow(WIN_VIEW, frame)
                cv.imshow(WIN_MASK, view)

                # ---- keys (a replay plays at the recorded speed) ----
                delay = 1
                if replay:
                    period = (times[frame_no + 1] - times[frame_no]) if times and frame_no + 1 < len(times) else 1.0 / video_fps
                    delay = max(1, int(period * 1000 - (time.perf_counter() - frame_start) * 1000))
                key = cv.waitKey(delay) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif ord('1') <= key <= ord('9') and key - ord('0') <= len(objects):
                    cv.setTrackbarPos(obj_slider, WIN_CTRL, key - ord('0'))
                elif key == ord('i'):
                    show_info = not show_info
                elif key == ord('k'):
                    label = LABEL_OF[("camshift", None)]
                    cv.setTrackbarPos(label, WIN_CTRL, 1 - cv.getTrackbarPos(label, WIN_CTRL))
                elif key == ord('p'):
                    cv.setTrackbarPos(INVERT_PAN_LABEL, WIN_CTRL, 1 - cv.getTrackbarPos(INVERT_PAN_LABEL, WIN_CTRL))
                elif key == ord('t'):
                    cv.setTrackbarPos(INVERT_TILT_LABEL, WIN_CTRL, 1 - cv.getTrackbarPos(INVERT_TILT_LABEL, WIN_CTRL))
                elif key == ord('d'):
                    cv.setTrackbarPos(RIG_LABEL, WIN_CTRL, 1 - cv.getTrackbarPos(RIG_LABEL, WIN_CTRL))
                elif key == ord('v'):
                    if recorder.active:
                        print("Recording saved to", recorder.stop())
                    else:
                        recorder.start(timestamped(RECORD_DIR, "rec", ".mp4"), (w, h), t)
                elif key == ord('l'):
                    if log.active:
                        print("Log saved to", log.stop())
                    else:
                        log.start(timestamped(LOG_DIR, "log", ".csv"))
                elif key == ord('s'):
                    if save_settings(objects, obj["name"], args.settings):
                        print("Saved the settings to", args.settings)
                elif key == ord('r'):
                    objects[current - 1] = copy.deepcopy(OBJECTS[current - 1])
                    push_to_sliders(objects[current - 1])
                    print("Reset %s to the values written in the code." % obj["name"])
                elif key == ord('m'):
                    print("\n--- %s: paste this into OBJECTS in the code ---" % obj["name"])
                    print(as_code(obj))
                elif key == ord('c'):
                    pan = tilt = 0.0
                    rig.send(0, 0)
            frame_no += 1
        if replay:
            print("Replay finished after %d frames." % frame_no)
    except KeyboardInterrupt:
        pass
    finally:
        if recorder.active:
            print("Recording saved to", recorder.stop())
        if log.active:
            print("Log saved to", log.stop())
        if AUTO_SAVE and not args.headless:
            if save_settings(objects, objects[current - 1]["name"], args.settings):
                print("Settings remembered in", args.settings)
        rig.close()                      # returns the rig to the centre once, after the loop
        cap.release()
        if show:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
