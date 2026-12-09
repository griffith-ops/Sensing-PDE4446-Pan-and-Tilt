#!/usr/bin/env python3
"""
Pan-tilt tracker with switchable objects.

  Object 1  Orange Ball  - found by COLOUR   (HSV range)
  Object 2  Soccer Ball  - found by SHAPE    (circle + pentagons)

Every frame:  camera -> find the active object -> Kalman filter smooths its position ->
              position as -1..0..+1 -> pan / tilt commands from -1 to +1 -> serial -> rig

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

Mouse: click on the object (colour objects) to set its colour range from the pixels you click.

Keys:  1 2 3    switch object (or use the Object slider)      s  save the settings now
       i        show / hide the info overlay                  v  start / stop recording the camera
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

# One entry per object. "mode" decides how it is found: "colour" or "shape".
# To add an Object 3, copy one of the entries, give it a new name and edit the values.
OBJECTS = [
    {
        "name": "Orange Ball",
        "mode": "colour",
        "hsv_low":  (0, 0, 221),     # lowest  H (0-179), S (0-255), V (0-255) that counts as the object
        "hsv_high": (34, 81, 255),   # highest H, S, V that counts as the object
        "min_area": 8000,            # blobs smaller than this many pixels are ignored
        "min_roundness": 40,         # % : blobs less round than this are ignored (0 = off). Raise it if the rig
                                     #     follows a long or odd-shaped patch of the same colour
        "gain": 10,                  # follow speed x0.1  (10 = 1.0 rig-unit per second per unit of error)
        "deadzone": 5,               # % of the half-frame: no movement while the object is this close to the centre
    },
    {
        "name": "Soccer Ball",
        "mode": "shape",
        "hough_param2": 40,          # circle detection threshold (lower finds more circles)
        "min_pentagons": 1,          # pentagons needed to FIND the ball (0 = accept any circle)
        "corner_tolerance": 4,       # % tolerance of the 5-corner test
        "gain": 15,                  # follow speed x0.1
        "deadzone": 5,               # %
    },
    {
        "name": "Random",            # any object: tune the colour sliders on it, like the plain colour tracker
        "mode": "colour",
        "hsv_low":  (0, 0, 0),
        "hsv_high": (179, 255, 255),
        "min_area": 8000,
        "min_roundness": 0,          # 0 = any shape (this slot is for a non-round object)
        "gain": 10,
        "deadzone": 5,
    },
]

# ---- tracking quality ----
COLOUR_BLUR = 5           # blur this many pixels (odd number) before the colour test: less speckle in the mask (0 = off)
GATE_PX = 150             # colour: once following an object, prefer a blob within this many pixels of where it should be
LEAD_SECONDS = 0.1        # aim this far AHEAD of the moving object, to cancel the delay in the system (0 = off)
MAX_LEAD_PX = 60          # never aim further ahead than this many pixels
CLICK_MARGIN = (10, 60, 60)   # click on an object to set its colour: accepted range above and below the clicked
                              # colour, as (H, S, V). Smaller = stricter
# Camera settings applied at start-up (live camera only). Empty = leave the camera as it is.
# Fixing the automatic settings stops the colours drifting and the picture blurring as the light changes.
# Not every camera accepts every setting: the program prints which ones were accepted.
#   CAMERA_SETTINGS = {"fourcc": "MJPG", "width": 640, "height": 480, "fps": 30,   # often a higher frame rate
#                      "autofocus": 0,                                              # 0 = off
#                      "auto_wb": 0,                                                # 0 = fixed white balance
#                      "auto_exposure": 1, "exposure": 150}                         # 1 = manual exposure (value varies)
CAMERA_SETTINGS = {}

# ---- advanced (normally leave as they are) ----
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
    ("Colour: Min roundness %", "min_roundness", None, 100),
    ("Shape: Hough param2",  "hough_param2",     None, 100),
    ("Shape: Min pentagons", "min_pentagons",    None, 3),
    ("Shape: Corner tol %",  "corner_tolerance", None, 10),
    ("Gain x0.1",            "gain",             None, 50),
    ("Deadzone %",           "deadzone",         None, 20),
]
LABEL_OF = {(key, idx): label for label, key, idx, _ in SLIDERS}
WIN_VIEW, WIN_CTRL, WIN_MASK = 'Tracker', 'Controls', 'Detection view'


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


def find_candidates(gray_circles, gray_detail, param2, eps_pct, with_pentagons=True):
    """Every round shape in the frame as (cx, cy, r, pentagons).
    with_pentagons=False skips the (slow) pentagon search: used while the ball is already being followed."""
    out = []
    circles = hough(gray_circles, param2)
    if circles is not None:
        for (x, y, r) in np.around(circles[0]).astype(int):
            pents = find_pentagons(gray_detail, int(x), int(y), int(r), eps_pct) if with_pentagons else []
            out.append((int(x), int(y), int(r), pents))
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
def roundness(contour):
    """How circular the blob's outline is, 0..1 (1 = a circle, about 0.78 = a square, small = long and thin).
    Measured on the convex hull, so a ragged edge in the mask does not count against the blob."""
    hull = cv.convexHull(contour)
    perimeter = cv.arcLength(hull, True)
    return 4 * math.pi * cv.contourArea(hull) / (perimeter * perimeter) if perimeter > 0 else 0.0


def detect_colour(frame, obj, pred=None):
    """Find the object inside its HSV range. Returns ((cx, cy, contour) or None, mask).
    Blobs must be bigger than min_area and at least min_roundness % round. Normally the biggest blob wins;
    but once the object is being followed (pred = where it should be), a blob near that spot wins, so the
    tracker does not jump to some other big blob of the same colour."""
    src = cv.GaussianBlur(frame, (COLOUR_BLUR, COLOUR_BLUR), 0) if COLOUR_BLUR > 1 else frame   # less speckle
    frame_HSV = cv.cvtColor(src, cv.COLOR_BGR2HSV)
    mask = cv.inRange(frame_HSV, tuple(obj["hsv_low"]), tuple(obj["hsv_high"]))
    # Clean image
    mask = cv.erode(mask, cv.getStructuringElement(cv.MORPH_RECT, (5, 5)), iterations=1)
    mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_RECT, (5, 5)), iterations=1)
    contours, _ = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    min_round = obj.get("min_roundness", 0) / 100.0
    blobs = []                                           # (area, cx, cy, contour)
    for contour in contours:
        area = cv.contourArea(contour)
        if area <= obj["min_area"]:
            continue                                     # too small
        if min_round > 0 and roundness(contour) < min_round:
            continue                                     # wrong shape
        M = cv.moments(contour)
        if M['m00'] == 0:
            continue
        blobs.append((area, int(M['m10'] / M['m00']), int(M['m01'] / M['m00']), contour))
    if not blobs:
        return None, mask

    if pred is not None:                                 # followed before: stay with the blob near the prediction
        near = [b for b in blobs if math.hypot(b[1] - pred[0], b[2] - pred[1]) <= GATE_PX]
        if near:
            blobs = near
    area, cx, cy, contour = max(blobs, key=lambda b: b[0])
    return (cx, cy, contour), mask


def sample_colour(frame, x, y, margin):
    """HSV range that covers the colour around the pixel (x, y): the median of an 11 x 11 patch,
    plus and minus the margin (H, S, V). Returns (low, high)."""
    patch = frame[max(y - 5, 0):y + 6, max(x - 5, 0):x + 6]
    if patch.size == 0:
        return None
    median = np.median(cv.cvtColor(patch, cv.COLOR_BGR2HSV).reshape(-1, 3), axis=0)
    limits = (179, 255, 255)
    low = tuple(int(max(0, median[i] - margin[i])) for i in range(3))
    high = tuple(int(min(limits[i], median[i] + margin[i])) for i in range(3))
    return low, high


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
        """The estimated speed of the object in pixels per frame (vx, vy)."""
        if not self.initialised:
            return 0.0, 0.0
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
LOG_COLUMNS = ["t", "frame", "object", "state", "det_x", "det_y", "est_x", "est_y",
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


def apply_camera_settings(cap, settings):
    """Apply CAMERA_SETTINGS to the camera and print what the camera accepted."""
    props = {"width": cv.CAP_PROP_FRAME_WIDTH, "height": cv.CAP_PROP_FRAME_HEIGHT, "fps": cv.CAP_PROP_FPS,
             "autofocus": cv.CAP_PROP_AUTOFOCUS, "focus": cv.CAP_PROP_FOCUS,
             "auto_wb": cv.CAP_PROP_AUTO_WB, "wb_temperature": cv.CAP_PROP_WB_TEMPERATURE,
             "auto_exposure": cv.CAP_PROP_AUTO_EXPOSURE, "exposure": cv.CAP_PROP_EXPOSURE,
             "brightness": cv.CAP_PROP_BRIGHTNESS}
    for name, value in settings.items():
        if name == "fourcc":
            accepted = cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*str(value)))
        elif name in props:
            accepted = cap.set(props[name], value)
        else:
            print("Unknown camera setting '%s' (known: fourcc, %s)" % (name, ", ".join(props)))
            continue
        print("Camera %s = %s: %s" % (name, value, "accepted" if accepted else "NOT supported by this camera"))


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
def draw_info(frame, lines, top=100):
    """Draw the monitoring lines on a dark panel. lines = [(text, (b, g, r)), ...]"""
    line_h = 20
    shade = frame.copy()
    cv.rectangle(shade, (5, top - 18), (385, top - 18 + line_h * len(lines) + 8), (0, 0, 0), -1)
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
    args = parser.parse_args()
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
    if not replay and CAMERA_SETTINGS:
        apply_camera_settings(cap, CAMERA_SETTINGS)
    video_fps = (cap.get(cv.CAP_PROP_FPS) or 30.0) if replay else 30.0
    times = load_times(args.video) if replay else None
    if replay:
        print("Replaying %s (%s)" % (args.video, "original frame times" if times else "%.0f fps assumed" % video_fps))

    # ---- windows and sliders ----
    obj_slider = 'Object (1-%d)' % len(objects)
    clicks = []                                         # mouse clicks on the video, handled in the loop
    if show:
        cv.namedWindow(WIN_VIEW)
        cv.namedWindow(WIN_CTRL)
        cv.namedWindow(WIN_MASK)
        cv.setMouseCallback(WIN_VIEW, lambda event, x, y, flags, param:
                            clicks.append((x, y)) if event == cv.EVENT_LBUTTONDOWN else None)
        cv.createTrackbar(obj_slider, WIN_CTRL, current, len(objects), lambda v: None)
        for label, key, idx, vmax in SLIDERS:
            cv.createTrackbar(label, WIN_CTRL, 0, vmax, lambda v: None)
        push_to_sliders(objects[current - 1])

    kf = KalmanFilter()
    log, recorder = CsvLog(), Recorder()
    record_request, log_request = args.record, args.log
    show_info = False               # key i
    locked = False                  # True while we know where the object is (or just was)
    last_r = 0.0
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
                    print("Switched to Object %d: %s" % (current, objects[current - 1]["name"]))
                else:
                    pull_from_sliders(objects[current - 1])
            obj = objects[current - 1]
            kp = obj["gain"] / 10.0
            deadzone = obj["deadzone"] / 100.0

            # ---- click on the video: set the colour of a colour object from the pixels clicked ----
            while clicks:
                cx_click, cy_click = clicks.pop()
                if obj["mode"] != "colour":
                    print("Clicking sets the colour of a colour object; %s is found by shape." % obj["name"])
                elif 0 <= cx_click < w and 0 <= cy_click < h:
                    rng = sample_colour(frame, cx_click, cy_click, CLICK_MARGIN)
                    if rng:
                        obj["hsv_low"], obj["hsv_high"] = rng
                        push_to_sliders(obj)
                        kf.reset()
                        locked = False
                        print("%s colour set from (%d, %d): low %s  high %s" % (obj["name"], cx_click, cy_click, rng[0], rng[1]))

            # ---- 1. find the object ----
            found = None                                    # (x, y) of the object, if seen this frame
            pred = kf.position() if locked else None        # where it should be, if we have been following it

            if obj["mode"] == "colour":
                hit, mask = detect_colour(frame, obj, pred)
                view = cv.bitwise_not(mask) if show else None   # object shows black on white
                candidates, ball = [], None
                if hit is not None:
                    found = (hit[0], hit[1])
            else:
                gray_raw = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                gray_circles = cv.GaussianBlur(gray_raw, (13, 13), 2)
                gray_detail = cv.GaussianBlur(gray_raw, (5, 5), 0)
                min_pent = obj["min_pentagons"]
                eps = max(obj["corner_tolerance"], 1) / 100.0
                # Following the ball: only the circles are needed (the pentagon search is the slow part).
                candidates = find_candidates(gray_circles, gray_detail, obj["hough_param2"], eps,
                                             with_pentagons=not locked)
                ball = choose_ball(candidates, pred, last_r, min_pent)
                if ball is None and locked:
                    ball = hough_near(gray_circles, pred, last_r, obj["hough_param2"])
                    if ball is None:                        # nothing near: look for the pentagons again
                        candidates = find_candidates(gray_circles, gray_detail, obj["hough_param2"], eps)
                        ball = choose_ball(candidates, None, last_r, min_pent)
                view = gray_circles                         # what the circle search sees
                hit = None
                if ball is not None:
                    found = (ball[0], ball[1])
                    if len(ball[3]) >= min_pent:
                        locked = True                       # a pentagon was seen: lock on
                    last_r = ball[2] if last_r == 0 else 0.8 * last_r + 0.2 * ball[2]

            # ---- 2. estimate where it is (Kalman) ----
            if found is not None:
                px, py = kf.predict(found[0], found[1])
                locked = True
                state = "TRACKING"
            elif locked and t - kf.last_time <= COAST_SECONDS:
                px, py = kf.coast()
                state = "COASTING"
            else:
                if locked:                                  # lost for too long: search again
                    locked, last_r = False, 0.0
                    kf.reset()
                px = py = None
                state = "SEARCHING (rig holds)"

            # ---- 3. move the rig: pixels -> -1 .. 0 .. +1 -> pan / tilt ----
            sent_now = False
            if px is not None:
                aim_x, aim_y = px, py
                if state == "TRACKING" and LEAD_SECONDS > 0:
                    # aim ahead of a moving object by the system's delay (speed from the Kalman filter)
                    vx, vy = kf.velocity()                   # pixels per frame
                    frames_ahead = LEAD_SECONDS / dt
                    aim_x += max(-MAX_LEAD_PX, min(MAX_LEAD_PX, vx * frames_ahead))
                    aim_y += max(-MAX_LEAD_PX, min(MAX_LEAD_PX, vy * frames_ahead))
                ex = clamp((aim_x - w / 2) / (w / 2))       # -1 (left) .. 0 .. +1 (right)
                ey = clamp((aim_y - h / 2) / (h / 2))       # -1 (top)  .. 0 .. +1 (bottom)
                if abs(ex) > deadzone:
                    pan = clamp(pan - kp * ex * dt)
                if abs(ey) > deadzone:
                    tilt = clamp(tilt + kp * ey * dt)
                if t - last_sent > SEND_INTERVAL:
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
                log.write([round(t - t_first, 4), frame_no, obj["name"], state.split()[0],
                           fmt(found and found[0], 1), fmt(found and found[1], 1), fmt(px, 1), fmt(py, 1),
                           fmt(err_x), fmt(err_y), fmt(err_px, 1), round(pan, 4), round(tilt, 4),
                           int(sent_now), round(fps, 1), round(proc_ms, 2)])

            if show:
                # ---- drawing ----
                if obj["mode"] == "colour":
                    if hit is not None:
                        cv.drawContours(frame, [hit[2]], -1, (0, 255, 0), 2)
                        cv.circle(frame, (hit[0], hit[1]), 20, (0, 0, 255), -1)          # red = detected centre
                        (rx, ry), rr = cv.minEnclosingCircle(hit[2])
                        cv.circle(frame, (int(rx), int(ry)), int(rr), (0, 255, 0), 2)    # green outline round the blob
                        cv.circle(frame, (int(rx), int(ry)), 2, (0, 0, 255), 3)
                else:
                    for (x, y, r, pents) in candidates:                                  # every round shape: yellow
                        cv.circle(frame, (x, y), r, (0, 255, 255), 1)
                        for p in pents:
                            cv.polylines(frame, [p], True, (255, 0, 0), 2)
                    if ball is not None:
                        cv.circle(frame, (ball[0], ball[1]), ball[2], (0, 255, 0), 2)
                        cv.circle(frame, (ball[0], ball[1]), 3, (0, 0, 255), -1)
                if px is not None:
                    cv.circle(frame, (px, py), 20, (255, 0, 0), 4)                       # blue ring = Kalman estimate
                unused = "shape" if obj["mode"] == "colour" else "colour"
                cv.drawMarker(frame, (w // 2, h // 2), (0, 255, 0), cv.MARKER_CROSS, 24, 1)   # frame centre
                cv.putText(frame, "Object %d: %s (%s)" % (current, obj["name"], obj["mode"]),
                           (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv.putText(frame, "%s sliders are not used for this object" % unused.capitalize(),
                           (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                if rig.error:
                    cv.putText(frame, rig.error[:70], (10, 72), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                if show_info:                                                            # key i
                    state_colour = {"TRACKING": (0, 255, 0), "COASTING": (0, 165, 255)}.get(state, (0, 255, 255))
                    white = (255, 255, 255)
                    info = [("State:  %s" % state, state_colour),
                            ("Command sent:  pan %+.3f   tilt %+.3f" % rig.last, white)]
                    if found is not None:
                        info.append(("Detected:  (%d, %d)    Centre:  (%d, %d)" % (found[0], found[1], w // 2, h // 2), white))
                        info.append(("Centring error:  x %+.2f   y %+.2f   (%d px)" % (err_x, err_y, err_px), white))
                    else:
                        info.append(("Detected:  none    Centre:  (%d, %d)" % (w // 2, h // 2), white))
                        info.append(("Centring error:  -", white))
                    info.append(("FPS: %.0f     Latency: %.1f ms" % (fps, proc_ms), white))
                    info.append(("Rig: %s     Commands sent: %d" % ("mock (nothing sent)" if rig.mock else "connected", rig.count), white))
                    if replay:
                        info.append(("Replay:  t = %.1f s   frame %d" % (t - t_first, frame_no), white))
                    if log.active:
                        info.append(("LOG  " + os.path.basename(log.path), (0, 255, 0)))
                    if recorder.active:
                        info.append(("REC  " + os.path.basename(recorder.path), (0, 255, 0)))
                    draw_info(frame, info)
                cv.putText(frame, "1-%d object | click colour | i info | v rec | l log | s save | r reset | c centre | q quit"
                           % len(objects), (10, h - 10), cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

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
