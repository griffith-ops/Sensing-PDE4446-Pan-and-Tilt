<div align="center">

<a href="https://drive.google.com/file/d/1DVsSshj7_ZNhqEsRD26wfBqMYU9KwelG/view?usp=drive_link"><img src="media/thumbnail_animated.gif" alt="PDE4446 Motion Control and Sensing - Vision Assessment: the pan-tilt rig" width="85%"></a>

# 🎯 Pan-Tilt Object Tracker
### PDE4446 Sensing and Control

[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Arduino](https://img.shields.io/badge/Arduino-Uno%20R3-00979D?logo=arduino&logoColor=white)](https://www.arduino.cc/)
[![Rigs](https://img.shields.io/badge/tested%20on-lab%20rig%20%2B%20home%20rig-orange)](#the-home-built-rig)
[![Firmware](https://img.shields.io/badge/firmware-unmodified-brightgreen)](https://github.com/MrRox1337/PanTiltSerial)

**▶ [Watch the 5-minute demo](https://drive.google.com/file/d/1DVsSshj7_ZNhqEsRD26wfBqMYU9KwelG/view?usp=drive_link)  ·  🛠 [Home-built rig video](https://drive.google.com/file/d/1ErW44qN2H1tsnF6XxVF3M2oz0_Qrx62G/view?usp=drive_link)**

<sub>Animated title image made from a photo of the rig (an illustration, not real footage); the real demos are in the videos above.</sub>

</div>

A Python vision system that detects an object in a live camera feed and drives a two-servo pan-tilt rig so the object stays centred in the picture while it is moved around by hand.

> [!NOTE]
> **The Arduino firmware was not changed.** Everything is computer-side Python, and the lab tests used the provided [PanTiltSerial](https://github.com/MrRox1337/PanTiltSerial) firmware exactly as supplied.

- 📷 **Rig:** a USB camera on two servos, controlled by an Arduino running the provided, unmodified [PanTiltSerial](https://github.com/MrRox1337/PanTiltSerial) firmware (115200 baud, `pan tilt` values from -1.0 to +1.0, `0 0` = centre).
- 🐍 **Everything is computer-side Python.** The firmware was not changed.
- 🟠⚽🍌 **Objects:** three switchable objects, found by colour, by shape, or by a user-tuned colour range (see [Objects](#objects)).
- 🔧 **Also built and tested on a second, home-built rig** (see [The home-built rig](#the-home-built-rig)).

### ⚡ At a glance

| | Lab rig | Home-built rig |
|---|---|---|
| **Frame rate** (mean) | 22 to 23 fps | 22 to 23 fps |
| **Processing latency** (mean) | 5 to 22 ms | 9 to 16 ms |
| **Centring error** (mean, detected frames) | 127 to 130 px | 95 to 112 px |
| **Object found** (Orange / Soccer / Banana) | 55% / 72% / 11%* | 99% / 85% / 72% |

\* the banana lab logs are mostly idle time with the banana out of view. Details and how these were measured: [Performance measurements](#performance-measurements).

**Demo videos and photos:** see [Videos and photos](#videos-and-photos). The 5-minute presentation video (lab rig demo of all three objects, with the screen recording) is [here](https://drive.google.com/file/d/1DVsSshj7_ZNhqEsRD26wfBqMYU9KwelG/view?usp=drive_link); the home-built rig demo is [here](https://drive.google.com/file/d/1ErW44qN2H1tsnF6XxVF3M2oz0_Qrx62G/view?usp=drive_link).

## Contents

1. 🎥 [Videos and photos](#videos-and-photos)
2. 🚀 [Quick start](#quick-start)
3. 🧩 [Design and architecture](#design-and-architecture)
4. 🟠 [Objects](#objects)
5. 🎛️ [Control and serial communication](#control-and-serial-communication)
6. 🛡️ [Safety and lost-object behaviour](#safety-and-lost-object-behaviour)
7. 🖥️ [User interface](#user-interface)
8. 🧪 [Development and testing tools](#development-and-testing-tools)
9. 📊 [Performance measurements](#performance-measurements)
10. 🔧 [The home-built rig](#the-home-built-rig)
11. 📚 [Libraries used](#libraries-used)
12. 🗂️ [Repository layout and git history](#repository-layout-and-git-history)
13. ⚠️ [Known limitations](#known-limitations)
14. 🤖 [AI assistance declaration](#ai-assistance-declaration)

---

## Videos and photos

| What | Link |
|---|---|
| **5-minute presentation video: lab rig demo of all three objects, with the screen recording** (Google Drive video) | [Watch](https://drive.google.com/file/d/1DVsSshj7_ZNhqEsRD26wfBqMYU9KwelG/view?usp=drive_link) |
| **Home-built rig demo** (video) | [Watch](https://drive.google.com/file/d/1ErW44qN2H1tsnF6XxVF3M2oz0_Qrx62G/view?usp=drive_link) |
| **Home-built rig** (photo) | [View](https://drive.google.com/file/d/1lv_MpU7zySAUYT8RHi5mI7RBH7DVffRo/view?usp=drive_link) |
| **Object 1, the orange ball** (photo) | [View](https://drive.google.com/file/d/12qbFz6vQm7EewULzKH7gS4CFHP_1XgCz/view?usp=drive_link) |
| **Object 2, the soccer ball** (photo) | [View](https://drive.google.com/file/d/1fbRcOzVgJ90ZRjvGpczs09eZ2ecNoyfg/view?usp=drive_link) |

The links open Google Drive. The files are shared as "Anyone with the link can view".

---

## Quick start

**Install** (Python 3, tested on Ubuntu):

```bash
pip install opencv-python numpy pyserial matplotlib
```

**Run** the final program ([`Merged Codes/Iteration_12/pan_tilt_tracker_v12.py`](Merged%20Codes/Iteration_12/pan_tilt_tracker_v12.py); use your own path if you moved it):

```bash
cd "Merged Codes/Iteration_12"
python3 pan_tilt_tracker_v12.py --port /dev/ttyACM0 --camera 0
```

| Option | Meaning |
|---|---|
| `--port /dev/ttyACM0` | Serial port of the Arduino (default is set at the top of the code). |
| `--camera 0` | Camera number. The code default is `32`; use `0` for an ordinary webcam. |
| `--no-rig` | **Mock rig.** No serial port is opened. Commands are clamped, counted and logged but go nowhere. |
| `--rig-off` | Start with the rig disabled (press `d` to enable). |
| `--video FILE` | Replay a recorded video through the same pipeline (never moves a real rig). |
| `--headless` | With `--video`: no windows, as fast as possible. |
| `--object N` | Start with object 1, 2 or 3. |
| `--log FILE` / `--record FILE` | Write a measurement CSV / record the raw camera frames. |
| `--invert-pan 0\|1`, `--invert-tilt 0\|1` | Override the default pan and tilt direction. |
| `--settings FILE` | File that remembers the slider values (default `tracker_settings.json`). |

**Test with no rig connected:** `python3 pan_tilt_tracker_v12.py --no-rig --camera 0`

### Keys

| Key | Action | Key | Action |
|---|---|---|---|
| `1` `2` `3` | Switch object (or use the Object slider) | `p` / `t` | Invert pan / tilt direction |
| `i` | Show / hide the info overlay | `d` | Disable / enable the rig (it centres first) |
| `k` | CamShift on / off for this object | `v` | Start / stop recording the camera |
| `s` | Save the slider values now | `l` | Start / stop the measurement log |
| `r` | Reset this object to the values in the code | `c` | Recentre the rig |
| `m` | Print this object's values to paste into the code | `q` / `Esc` | Quit |

---

## Design and architecture

### Flow of information

Every frame goes through the same pipeline, from camera capture to the serial command:

```mermaid
flowchart LR
    CAM[USB camera frame] --> DET[1. Detector<br/>colour blob OR<br/>circle + pentagons]
    DET -->|position or miss| CS[1b. CamShift<br/>appearance tracker]
    CS -->|raw position or none| KF[2. Kalman filter<br/>smooth, predict, bridge gaps]
    KF -->|estimated position| CTRL[3. Controller<br/>error to pan / tilt]
    CTRL -->|clamp -1..+1, rate limit| SER[Serial<br/>'pan tilt' lines]
    SER --> RIG[Arduino + servos]
    KF -.prediction guides.-> CS
    KF -.prediction guides.-> DET
```

1. **Capture.** OpenCV reads the newest camera frame (buffer size 1, so the program works on current pictures, not queued ones).
2. **Detect.** The active object's detector looks for the object (colour or shape, see [Objects](#objects)).
3. **CamShift (bridging).** While the detector sees the object, CamShift learns what it looks like. On frames where the detector misses it (hand covering part of it, motion blur, glare), CamShift follows that appearance, starting its search window at the Kalman filter's predicted position.
4. **Kalman filter.** A 4-state constant-velocity filter (x, y, vx, vy) takes the raw position from the detector or CamShift and produces the estimated position. When neither finds the object it keeps predicting the path (coasting).
5. **Control.** The estimate is converted to an error from the frame centre, scaled to -1..+1, and drives a proportional controller that adjusts the pan and tilt values.
6. **Serial.** Commands are clamped to -1..+1, rate limited and sent as `"{pan:.3f} {tilt:.3f}\n"` at 115200 baud.

The Kalman filter and CamShift help each other: the filter's prediction places CamShift's search window and gates its answer, and CamShift supplies measurements the filter would otherwise miss.

### Program structure

All code is in one Python file with these parts:

| Part | Role |
|---|---|
| `Rig` | Serial connection (or the mock rig). Clamps and sends commands, reports serial errors without crashing. |
| `find_pentagons`, `find_candidates`, `choose_ball`, `hough_near` | Shape detection (circle + pentagon patches). |
| `detect_colour`, `circle_around` | Colour detection (HSV mask, largest blob). |
| `KalmanFilter` | Constant-velocity Kalman filter with `predict`, `coast`, `position`, `velocity`. |
| `CamShiftTracker` | Learns an appearance histogram, follows it, and gives up when the match cannot be trusted. |
| `push_to_sliders`, `pull_from_sliders` | Keep the sliders and the active object's settings in step. |
| `load_saved`, `save_settings` | Remember slider values between runs. |
| `CsvLog`, `Recorder`, `load_times` | Development tools: measurement log, video recorder, replay times. |
| `draw_info`, `put_outlined` | On-screen overlay text. |
| `main` | The per-frame loop: detect, CamShift, Kalman, control, send, draw, handle keys. |

---

## Objects

Three objects can be switched with keys `1`, `2`, `3` or the Object slider. Each has its own saved settings.

| # | Name | Method | Coursework object |
|---|---|---|---|
| 1 | Orange Ball | Colour (HSV range) | Object 1 ([photo](https://drive.google.com/file/d/12qbFz6vQm7EewULzKH7gS4CFHP_1XgCz/view?usp=drive_link)) |
| 2 | Soccer Ball | Shape (circle + pentagon patches) | Object 2 ([photo](https://drive.google.com/file/d/1fbRcOzVgJ90ZRjvGpczs09eZ2ecNoyfg/view?usp=drive_link)) |
| 3 | Random (banana) | Colour, tuned live with the sliders | Object 3 (non-spherical) |

### Colour detection (Objects 1 and 3)

1. Convert the frame to HSV and keep pixels inside the object's low and high H, S, V values (`cv.inRange`).
2. Clean the mask with an erosion then a dilation (5x5 rectangle), which removes specks.
3. Take the largest contour above a minimum area (8000 px) and use its centroid as the object position.

HSV is used instead of RGB because hue stays fairly stable when the brightness changes. The values for each object are in the `OBJECTS` list at the top of the code and can be changed live with the sliders.

### Shape detection (Object 2, the soccer ball)

1. Blur the grey image and find circles with the Hough transform (radius 15 to 150 px; sensitivity set by the `Hough param2` slider).
2. Look inside each circle for the ball's dark pentagon patches: threshold the pixels inside the circle with Otsu's method, clean with an opening, then keep contours that are 1 to 25% of the ball's area, have exactly 5 corners (`approxPolyDP`, tolerance set by the `Corner tol %` slider), are convex, and fill at least 85% of their convex hull.
3. A circle with at least `Min pentagons` pentagons is accepted and the tracker **locks on**. Once locked, the circle nearest to the Kalman prediction (with a consistent radius) is followed even if its pentagons are hidden, and a second, more permissive Hough search near the prediction helps with motion blur.

### Object C: the banana (Object 3)

- **Why a banana:** I chose it for its saturated, distinct colour and shape, which stay unique against the noise in the lab background during testing. I found it while testing on my home-built rig: I was trying various random objects at home, thought of a banana, and it worked well when I tried it.
- **How its shape affects detection and tracking:** it is clearly non-spherical, so its outline changes as it rotates and a circle-based detector (like the one for Object 2) does not fit. Colour does not depend on the outline, so the colour detector keeps working as it turns. Its centroid shifts a little as the visible part changes, which the Kalman filter smooths.
- **Why CamShift helps here:** CamShift reports a rotated box, which follows the banana's orientation, and it bridges frames where part of the banana is covered by a hand.
- **Why no learned detector (for example YOLO):** I did not use one. The system must run in real time on a normal computer, and the colour pipeline costs only a few milliseconds per frame (see [measurements](#performance-measurements)), leaving most of the frame time for the rest of the system.
- **What went wrong or was hard:**
  - **Orange ball (Object 1):** recognition was difficult and inconsistent. It changed from one lighting condition to another, and the way the ball was held also affected whether it was found.
  - **Background clutter:** the detector could latch onto objects with many holes or a mesh-like texture, such as a fabric chair, or a pattern on the shirt of someone in the background.

---

## Control and serial communication

**Position to error.** The Kalman estimate `(px, py)` is converted to an error from the frame centre, scaled to -1 (left or top) to +1 (right or bottom):

```
ex = (px - width/2)  / (width/2)
ey = (py - height/2) / (height/2)
```

**Proportional control, time-based.** The pan and tilt values are adjusted gradually, not jumped to the object's position:

```
pan  = clamp(pan  + direction * kp * ex * dt)
tilt = clamp(tilt + direction * kp * ey * dt)
```

- `kp` is the per-object **gain** (slider `Gain x0.1`, so 8 means 0.8 rig units per second per unit of error).
- `dt` is the real time between frames (capped at 0.1 s), so the movement speed does not depend on the frame rate.
- A **deadzone** (slider, default 5% of the half-frame) stops the rig from moving while the object is already near the centre, which removes small oscillations.
- Pan and tilt directions can be inverted (keys `p` and `t`, sliders, or `INVERT_PAN` / `INVERT_TILT` in the code). The code default is pan normal, tilt inverted. The lab rig's tilt axis moves the opposite way to the home-built rig's, so these switches let the same program drive both (see [the home-built rig](#the-home-built-rig)). The code default (tilt inverted) was set for the home-built rig, so on the lab rig tilt is switched to normal.

**Serial rules.**
- Values are clamped to -1.0 .. +1.0 before sending.
- At most one command every 0.04 s (25 per second), so the board is not flooded.
- After opening the port the program waits 2 s for the Arduino to reset, then clears the input buffer.
- Serial errors (for example an unplugged cable) are caught: the window stays open and the error is shown on screen.
- The rig is returned to the centre (`0 0`) when the program quits.

---

## Safety and lost-object behaviour

When the object is not found, the rig does not move erratically:

| State | What happens |
|---|---|
| `TRACKING` | Object found (by the detector or CamShift). The rig follows it. |
| `COASTING` | Not found. The rig keeps following the Kalman **predicted path** for 0.4 s, or 1.0 s if the object was heading out of the picture (predicted position within 15% of an edge). The estimated speed decays by 10% per frame. |
| `SEARCHING` | The prediction has run out. **The rig holds still** for 0.5 s in case the object comes back. |
| `RETURNING` | Still not found. The rig drives gently back to the centre (0.5 rig units per second) and sends an exact `0 0` on arrival. |

If the object is seen again at any point, tracking resumes from wherever the rig is. The return to centre can be switched off (`RETURN_TO_CENTRE = False`), which makes the rig hold its last position instead. All the timings are settings at the top of the code.

Other safety measures:
- **Disable switch (`d`):** the rig drives to the centre, then no further commands are sent, so settings can be changed or the detector trained without the rig moving. Detection, the overlay and logging keep running.
- **CamShift gives up** when its match is poor (below 20%), the area around it matches nearly as well (the object does not stand out), its window grows beyond 2.5 times its learned size, it strays more than 100 px from the Kalman prediction, or 2 s pass without the detector confirming the object.
- **The Kalman filter restarts** if the object is lost for more than 0.5 s or a new detection jumps more than 120 px from the estimate.

---

## User interface

Three windows run together:

- **Tracker:** the live picture with the overlay.
- **Controls:** sliders for the object, the colour range (H, S, V low and high), shape settings, CamShift on/off, gain, deadzone, and the invert and rig on/off switches.
- **Detection view:** what the detector sees (black object on white for colour objects; the blurred grey image for the shape detector).

**Overlay symbols**

| Symbol | Meaning |
|---|---|
| Green cross | Frame centre (the target). |
| Red dot, green outline | Detector's position and shape (colour objects). |
| Yellow circles, blue pentagons | Candidate circles and the pentagons found in them (shape object). |
| Blue ring | The Kalman filter's estimated position. |
| Magenta rotated box | CamShift is following the object (the detector missed it). |
| Coloured title | Active object, named in its own colour (orange, black, yellow). |
| Yellow "RIG OFF" | The rig is disabled. |

**Info panel (`i`).** Shows the state, pan/tilt direction, where the position came from (detector or CamShift), the last command sent, the detected position and centring error, frames per second, latency, the rig mode and number of commands sent. With it on, a **blue arrow** from the Kalman ring shows where the filter expects the object to go next, so the prediction is visible.

**Remembered settings.** Slider values are saved to `tracker_settings.json` on quit (or with `s`) and loaded next time. The values written in the `OBJECTS` list in the code are the defaults. Press `r` to reset an object to them, or `m` to print its current values to paste into the code.

---

## Development and testing tools

These let the system be checked without the rig, as the brief suggests.

1. **Record.** Run with `--no-rig` and press `v` (or use `--record FILE`) to save the raw camera frames to `recordings/`. A `.times.txt` file beside the video stores each frame's time.
2. **Replay.** `python3 pan_tilt_tracker_v12.py --video recordings/NAME.mp4 --log logs/NAME.csv` runs the video through the same pipeline. A virtual clock uses the recorded frame times, so a replay behaves as the original run did, however fast it is processed. Add `--headless --object 1` for a fast run with no windows. A replay never uses the real rig.
3. **Mock rig.** `--no-rig` (and every replay) uses a mock rig that counts, clamps and logs the commands but sends nothing.
4. **Measurement log.** Press `l` (or `--log FILE`) to write one CSV row per frame with: time, frame number, object, state, source (detector / CamShift / none), raw detection x and y, Kalman estimate x and y, centring error (x, y and in pixels), pan, tilt, whether a command was sent, frames per second and processing time.
5. **Statistics and plots.** [`plot_log.py`](Merged%20Codes/Iteration_12/plot_log.py) turns a log into the numbers and plots used in this README:

```bash
python3 plot_log.py logs/NAME.csv                  # statistics + plots
python3 plot_log.py logs/NAME.csv --no-plot        # statistics only
python3 plot_log.py logs/NAME.csv --save plot.png  # save the plots
```

**Evidence of use:** the files I kept from testing are:

- Recording [`Merged Codes/Iteration_10/recordings/rec_20261210_101440.mp4`](Merged%20Codes/Iteration_10/recordings/rec_20261210_101440.mp4) (with its `.times.txt`) and the log [`Merged Codes/Iteration_10/logs/log_20261210_101410.csv`](Merged%20Codes/Iteration_10/logs/log_20261210_101410.csv).
- The CSV logs from my later testing, kept in [`Merged Codes/Iteration_12/logs/`](Merged%20Codes/Iteration_12/logs/).

---

## Performance measurements

### How they were obtained

Each measurement comes from a CSV log written by the program itself (`l` key), processed with [`plot_log.py`](Merged%20Codes/Iteration_12/plot_log.py). The lab results come from two logging sessions on 10 December 2026 ([`log_20261210_195613.csv`](Merged%20Codes/Iteration_12/logs/log_20261210_195613.csv) and [`log_20261210_200403.csv`](Merged%20Codes/Iteration_12/logs/log_20261210_200403.csv)), recorded with the **lab rig connected** under the default lab ceiling lighting, with the object held and moved by hand. The two sessions are pooled per object (Orange Ball 2,524 frames, Soccer Ball 1,674 frames, banana 14,129 frames). The object was moved at normal hand speed at first. Later in the sessions I deliberately moved it fast to check whether the Kalman filter was estimating its position.

- **Centring error:** the distance of the detected object from the frame centre, in pixels and as -1..+1 per axis, on frames where the object was seen.
- **Frame rate:** frames per second, measured per frame from the real clock.
- **Latency:** processing time from the arrival of a frame to the command being handed to the serial port. It does not include the camera's own delay or the servos' movement time.

### Results

**Centring error, frame rate and latency (rig connected).** The error is measured only on frames where the object was detected. Lab rows are from the two logs above; the home rows are from one log, [`log_20261211_232058.csv`](Merged%20Codes/Iteration_12/logs/log_20261211_232058.csv) (11 December 2026), recorded with the **home-built rig connected** under the home ceiling lighting, with about 45 seconds per object (Orange Ball 960 frames, Soccer Ball 1,020, banana 1,094). In this log the object was found on 98.5%, 85.2% and 71.7% of frames respectively.

| Object | Rig | Centring error mean (px) | RMS (px) | 95th percentile (px) | FPS mean | Latency mean / 95th (ms) |
|---|---|---|---|---|---|---|
| 1 Orange Ball | Lab | 127.3 | 145.3 | 257.3 | 23.1 | 9.7 / 14.0 |
| 2 Soccer Ball | Lab | 130.4 | 147.3 | 256.4 | 22.2 | 21.5 / 33.4 |
| 3 Banana | Lab | 128.5 | 144.5 | 254.6 | 23.4 | 5.4 / 10.7 |
| 1 Orange Ball | Home | 112.3 | 126.1 | 199.2 | 22.4 | 9.0 / 10.8 |
| 2 Soccer Ball | Home | 108.2 | 119.6 | 203.5 | 23.0 | 15.9 / 21.2 |
| 3 Banana | Home | 94.9 | 104.8 | 157.0 | 22.9 | 8.8 / 10.9 |

**Frame rate and latency from the development log [`log_20261210_200403.csv`](Merged%20Codes/Iteration_12/logs/log_20261210_200403.csv)** (79% of the rows in this log are the Random object; processing only, the lab rig was connected):

| Object | FPS mean (minimum) | Latency mean / 95th percentile / max (ms) |
|---|---|---|
| Orange Ball | 23.7 (18.2) | 9.4 / 11.5 / 13.8 |
| Soccer Ball | 23.1 (16.0) | 20.6 / 28.9 / 33.8 |
| Random (banana) | 23.9 (17.5) | 5.3 / 10.0 / 14.6 |

The shape detector costs about twice the processing time of the colour detector because of the Hough circle search and pentagon test.

### The effect of the Kalman filter

**Frames bridged.** In the same log, when the detector and CamShift found nothing, the Kalman prediction carried the rig through **150 frames** for the Orange Ball (12.9% of its frames) and **100 frames** for the Soccer Ball (11.4%), instead of the rig stopping.

**Smoothing.** [`plot_log.py`](Merged%20Codes/Iteration_12/plot_log.py) compares how much the raw detections and the Kalman estimate move from one frame to the next (third panel of its plot: red dots = raw detections, blue line = Kalman estimate, orange = bridged frames). In my logs the estimate moved **112 to 120% as much as the raw detection** (lab log [`log_20261210_200403.csv`](Merged%20Codes/Iteration_12/logs/log_20261210_200403.csv): Orange Ball 112%, Soccer Ball 115%, banana 114%; home log [`log_20261211_232058.csv`](Merged%20Codes/Iteration_12/logs/log_20261211_232058.csv): Orange Ball 117%, Soccer Ball 116%, banana 120%). So with OpenCV's default noise settings the filter **does not smooth the position**; this measure also includes real hand movement, so it is a rough indicator only. Where the filter helps is the bridging above: in the home log it carried the rig through 2 (Orange Ball), 57 (Soccer Ball) and 73 (banana) frames in which nothing was detected. A simulation on my logged detections (not a test with the rig) suggested that smaller process noise and larger measurement noise would reduce the jitter for the Soccer Ball to roughly 60 to 65% of the raw value, but I did not apply this to the final settings; see [Known limitations](#known-limitations).

**Delay compensation.** The filter's output is the position one frame ahead, which at about 23 frames per second is roughly 43 ms and offsets part of the camera-to-command delay. I did not measure the benefit separately. The measured processing latency is 5 to 22 ms (see the table above); the camera's own delay and the servo movement time are not included in that figure and were not measured.

---

## The home-built rig

I built my own pan-tilt rig at home ([photo](https://drive.google.com/file/d/1lv_MpU7zySAUYT8RHi5mI7RBH7DVffRo/view?usp=drive_link), [demo video](https://drive.google.com/file/d/1ErW44qN2H1tsnF6XxVF3M2oz0_Qrx62G/view?usp=drive_link)). **The reason was to test the code for versatility and redundancy.** Running the same program on a second, different rig shows that it does not depend on one particular set of hardware, and gives a backup for testing when the lab rig is not available. The system was tested on both rigs.

| | Lab rig | Home-built rig |
|---|---|---|
| Camera | Logitech C270 HD webcam | Logitech C270 HD webcam (the same model as the lab rig) |
| Servos | 2 x MG996R | 2 x MG996R |
| Board | Arduino with the provided, unmodified PanTiltSerial firmware | Arduino Uno R3 |
| Firmware | PanTiltSerial, unmodified | Own sketch (see below) |
| Mounting / frame | Stainless steel (SS), shaped by CNC cutting | Fully 3D printed |
| Lighting / room | Default lab ceiling lighting | Home ceiling lighting |

**Build and problems solved.** The frame is fully 3D printed, with two MG996R servos for the two axes. Two problems took the most time:

- **Loose connections.** Because the rig moves on two axes and the servo wires were plugged into a breadboard, wires often worked loose, and testing had to be stopped several times to reconnect them.
- **Fixing the servo horns to the printed parts.** Too loose and the horn is not held securely; too tight and the 3D printed part cracks. I had to find the balance by trial and error.

Photo: [home-built rig](https://drive.google.com/file/d/1lv_MpU7zySAUYT8RHi5mI7RBH7DVffRo/view?usp=drive_link). Demo: [home rig video](https://drive.google.com/file/d/1ErW44qN2H1tsnF6XxVF3M2oz0_Qrx62G/view?usp=drive_link).

**Wiring and calibration (from the home-rig sketch, [`Color_Tracking/Iteration_2/Calibrated Pan Tilt controller.ino`](Color_Tracking/Iteration_2/Calibrated%20Pan%20Tilt%20controller.ino)).** Pan servo on pin D9 and tilt servo on D10, servos on an external 5 V supply with a common ground. The sketch limits the servos to a calibrated range (pan 10 to 150 degrees, home 90; tilt 50 to 170 degrees, home 140) and inverts tilt. These values match my build.

> [!IMPORTANT]
> The home-rig sketch is **my own**, not the coursework firmware. The coursework firmware was **not modified**: the lab tests used it exactly as provided.

**Firmware.** **The code for the home rig is the Arduino sketch [`Color_Tracking/Iteration_2/Calibrated Pan Tilt controller.ino`](Color_Tracking/Iteration_2/Calibrated%20Pan%20Tilt%20controller.ino).** It is my own sketch, written because the coursework firmware was written for the lab board. It accepts the same `pan tilt` lines (-1.0 to +1.0, `0 0` = home) and replies `OK`, so **the same Python program runs on both rigs without changes**. It is not the coursework firmware, and the coursework firmware was **not modified**: the lab tests used it exactly as provided.

**Problems faced when moving between the lab rig and the home rig, and how the code handles them.**

- **The tilt axis was inverted on the lab rig compared with the home rig.** The same command moved the camera up on one rig and down on the other, so the tracker drove the camera away from the object instead of towards it. The code default (tilt inverted) matches the home rig; the lab rig needs tilt switched to normal. I added an **invert toggle** for each axis (keys `p` and `t`, the `Invert pan` and `Invert tilt` sliders, or `INVERT_PAN` / `INVERT_TILT` in the code), so the same program works on both rigs without editing the code.
- **The gain had to be re-tuned on the lab rig.** The two rigs have different servos, mounting and camera weight, so a gain that was steady on the home rig was too slow or too jumpy in the lab. I added a **gain slider** (`Gain x0.1`) so it can be adjusted while the program runs, and each object remembers its own gain between runs.

**Results on both rigs.** See the [measurement table](#results). The two rigs show that the tracking program is flexible and redundant: the same program ran on both, and moving between them only needed two slider adjustments, the gain and the tilt inversion.

---

## Libraries used

| Library | Used for | Why it fits |
|---|---|---|
| **OpenCV** (`opencv-python`) | Camera capture, HSV colour masking, contours, Hough circles, CamShift, Kalman filter, windows and sliders | One library covers the whole vision pipeline and is fast enough for real time. |
| **NumPy** | Array handling for images and filter matrices | Required by OpenCV's Python interface and the log analysis. |
| **pyserial** | Serial communication with the Arduino | The standard Python serial library. |
| **matplotlib** | Plots in [`plot_log.py`](Merged%20Codes/Iteration_12/plot_log.py) | Used only for the analysis tool, not the live program. |

No pre-trained or learned models are used.

---

## Repository layout and git history

```
README.md                         this file
TIMELINE.md                       when each file was last saved
Given Programs & Materials/       the coursework brief
Color_Tracking/  Shape_Detection/ early single-object experiments (Iteration_1 ...)
    Color_Tracking/Iteration_2/Calibrated Pan Tilt controller.ino   Arduino sketch for the home-built rig
    Color_Tracking/Iteration_1/pan_tilt_calibrated.ino              early experiment (Arduino-side tracking), not used in the final design
Merged Codes/                     the combined tracker, one folder per version:
    Iteration_1 (2 Toggles), Iteration_2 (3 Toggles), Iteration_3 ... Iteration_12
    Iteration_12/pan_tilt_tracker_v12.py   the final program
    Iteration_12/plot_log.py               log statistics and plots
    Iteration_12/logs/                     measurement logs
```

**Key files (click to open).**

| File | What it is |
|---|---|
| [`pan_tilt_tracker_v12.py`](Merged%20Codes/Iteration_12/pan_tilt_tracker_v12.py) | The final tracker program |
| [`plot_log.py`](Merged%20Codes/Iteration_12/plot_log.py) | Statistics and plots from a measurement log |
| [`logs/`](Merged%20Codes/Iteration_12/logs/) | Measurement logs from the lab and home rigs |
| [`Calibrated Pan Tilt controller.ino`](Color_Tracking/Iteration_2/Calibrated%20Pan%20Tilt%20controller.ino) | Arduino sketch for the home-built rig |
| [`TIMELINE.md`](TIMELINE.md) | When each file was last saved |
| [`media/`](media/) | Pictures and animation used in this README |
| [`Given Programs & Materials/`](Given%20Programs%20%26%20Materials/) | The coursework brief |

**Development history.** The project went through these main stages (see [`TIMELINE.md`](TIMELINE.md) for dates):

1. Single-object trackers: colour tracking, then adding a Kalman filter, then circle detection ([`Color_Tracking/`](Color_Tracking/)); and soccer-ball shape detection ([`Shape_Detection/`](Shape_Detection/)).
2. Merged tracker with switchable objects and a slider UI ([`Merged Codes/Iteration_1 (2 Toggles)`](Merged%20Codes/Iteration_1%20%282%20Toggles%29) and `Iteration_2 (3 Toggles)`).
3. Recording, replay and CSV logging added (Iteration 3 and 4).
4. CamShift added as an appearance tracker alongside the Kalman filter (Iteration 5).
5. Direction-inversion experiments (Iteration 6 and 7), then the pan and tilt invert switches and the prediction when the object leaves the frame, with return to centre (Iteration 8 and 9).
6. Iteration 10 to 12: the final tracker, with the Kalman prediction arrow (Iteration 11) and the rig disable switch (Iteration 12).

**Git workflow.** Development is on the `main` branch. The branch `backup-before-history` is a local safety copy that I made before rebuilding the commit history, so the original files could be restored if the rebuild went wrong. The earlier commit history was rebuilt from file modification times on 2026-12-10, as explained in [`TIMELINE.md`](TIMELINE.md), so those commit dates show when each file was last saved, not when I started working on it.

---

## Known limitations

- **The rig's `OK` replies are read and discarded.** They are not yet used for flow control; the program relies on the 0.04 s send interval instead.
- **Single-file program.** All code is in one file with clearly separated sections, not separate modules.
- **Frame rate** is about 22 to 24 fps on the development computer, limited by the camera and processing, and the shape detector is the slowest part.
- **CamShift is weakest on the soccer ball** (white and black), where the appearance histogram is less distinctive. It can be switched off per object (`k`).
- **Colour detection depends on lighting.** The HSV range for each object needs re-tuning if the lighting changes.
- **Replays cannot measure closed-loop centring error**, because the camera does not move in a replay. Those numbers come from live runs with the rig connected.
- The Kalman filter uses OpenCV's default noise settings.

---

## AI assistance declaration

Claude, an AI assistant developed by Anthropic, was used as a supplementary development tool during this project. The project concept, objectives, system design decisions, hardware development, experimental work, testing, evaluation, and final implementation decisions were undertaken by me. I led the development process through an iterative approach, defining requirements, implementing and testing the system on both the laboratory and home-built rigs, evaluating performance, and determining the necessary modifications.

The AI assistance was primarily used in the following areas:

**1. Software Development Support**

Claude assisted with writing, refining, and troubleshooting sections of the Python application, including the object-tracking functionality, CamShift and Kalman filter implementations, control loop, user interface, and recording, replay, and logging tools. It also helped implement additional features based on requirements I identified during physical testing, such as pan and tilt inversion controls, object-loss prediction and return-to-centre functionality, the Kalman prediction arrow, rig-disable functionality, and the on-screen title display.

**2. Technical Troubleshooting and Explanations**

Claude was used to assist with debugging based on issues I identified during testing and to explain technical concepts related to OpenCV, CamShift, and Kalman filtering. I evaluated the suggested solutions and verified the resulting behaviour on the physical rigs.

**3. Data Analysis Assistance**

Claude assisted in developing the log analysis script (`plot_log.py`) and processing the two laboratory test logs to produce the results table. The experimental data itself was generated through my own testing and recorded measurements.

**4. Documentation and Review**

Claude assisted in reviewing the project repository, preparing the README documentation based on my technical notes, experimental logs, and explanations, and editing the demonstration video thumbnail.

**5. Automated Software Checks**

Claude developed and executed additional automated checks using synthetic video and a simulated serial port within its own working environment. These checks did not involve either physical rig and are not included in the project repository.

### My Independent Work and Contributions

The primary work on this project was carried out by me. My contributions included:

- Defining the project requirements, objectives, and overall approach.
- Selecting the objects and determining the object-tracking methodology.
- Designing, constructing, and wiring the home-built rig, including its 3D-printed frame.
- Integrating the software with the physical hardware.
- Conducting all experimental testing and parameter tuning on both the laboratory and home-built rigs.
- Identifying system limitations, evaluating performance, and determining the modifications required.
- Making the final decisions regarding system behaviour and implemented features.
- Recording all experimental measurements, maintaining the test logs, and producing the demonstration videos.
- Verifying the final system functionality on both physical rigs and ensuring that the reported results accurately represented its actual performance.

The coursework firmware was provided and was not modified.

I retain full responsibility for the project, including its design decisions, physical implementation, experimental validation, interpretation of results, and final submitted work. AI assistance was used as a supporting tool within a development process that I directed and controlled.
