# https://docs.opencv.org/trunk/da/d97/tutorial_threshold_inRange.html

import cv2 as cv
import argparse
import time
import serial
import numpy as np

max_value = 255
max_value_H = 360//2
low_H = 0
low_S = 0
low_V = 0
high_H = max_value_H
high_S = max_value
high_V = max_value
window_capture_name = 'Video Capture'
window_detection_name = 'Object Detection'
low_H_name = 'Low H'
low_S_name = 'Low S'
low_V_name = 'Low V'
high_H_name = 'High H'
high_S_name = 'High S'
high_V_name = 'High V'

def on_low_H_thresh_trackbar(val):
    global low_H
    global high_H
    low_H = val
    low_H = min(high_H-1, low_H)
    cv.setTrackbarPos(low_H_name, window_detection_name, low_H)
def on_high_H_thresh_trackbar(val):
    global low_H
    global high_H
    high_H = val
    high_H = max(high_H, low_H+1)
    cv.setTrackbarPos(high_H_name, window_detection_name, high_H)
def on_low_S_thresh_trackbar(val):
    global low_S
    global high_S
    low_S = val
    low_S = min(high_S-1, low_S)
    cv.setTrackbarPos(low_S_name, window_detection_name, low_S)
def on_high_S_thresh_trackbar(val):
    global low_S
    global high_S
    high_S = val
    high_S = max(high_S, low_S+1)
    cv.setTrackbarPos(high_S_name, window_detection_name, high_S)
def on_low_V_thresh_trackbar(val):
    global low_V
    global high_V
    low_V = val
    low_V = min(high_V-1, low_V)
    cv.setTrackbarPos(low_V_name, window_detection_name, low_V)
def on_high_V_thresh_trackbar(val):
    global low_V
    global high_V
    high_V = val
    high_V = max(high_V, low_V+1)
    cv.setTrackbarPos(high_V_name, window_detection_name, high_V)

parser = argparse.ArgumentParser(description='Code for Thresholding Operations using inRange tutorial.')
parser.add_argument('--camera', help='Camera device number.', default=32, type=int)
parser.add_argument('--port', help='Rig serial port, e.g. /dev/ttyACM0 or COM3.', default='/dev/ttyACM0')
args = parser.parse_args()
ser = serial.Serial(args.port, 115200, timeout=0.05)
time.sleep(2)
ser.reset_input_buffer()

pan = tilt = 0.0
last_sent = 0.0

def clamp(v):
    return max(-1.0, min(1.0, v))

def send(p, t):
    ser.write(f"{clamp(p):.3f} {clamp(t):.3f}\n".encode())
    ser.read_all()

send(0, 0)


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
cap = cv.VideoCapture(args.camera)

cv.namedWindow(window_capture_name)
cv.namedWindow(window_detection_name)

cv.createTrackbar(low_H_name, window_detection_name , low_H, max_value_H, on_low_H_thresh_trackbar)
cv.createTrackbar(high_H_name, window_detection_name , high_H, max_value_H, on_high_H_thresh_trackbar)
cv.createTrackbar(low_S_name, window_detection_name , low_S, max_value, on_low_S_thresh_trackbar)
cv.createTrackbar(high_S_name, window_detection_name , high_S, max_value, on_high_S_thresh_trackbar)
cv.createTrackbar(low_V_name, window_detection_name , low_V, max_value, on_low_V_thresh_trackbar)
cv.createTrackbar(high_V_name, window_detection_name , high_V, max_value, on_high_V_thresh_trackbar)

# H: 0, 6; S; 200, 255; V: 032, 084

while True:
    
    ret, frame = cap.read()
    if frame is None:
        break
    
    frame_HSV = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    #frame_first_pass_blur = cv.blur(frame, (13,13))
    #frame_second_pass_blur = cv.blur(frame_first_pass_blur,(13,13))
    #frame_blur = frame_second_pass_blur
    frame_blur = cv.blur(frame, (7, 7))
    # Hough circle detection (settings from the circle-detection program)
    gray_blurred = cv.GaussianBlur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (13, 13), 2)
    circles = cv.HoughCircles(gray_blurred, cv.HOUGH_GRADIENT, dp=1, minDist=50,
                              param1=100, param2=40, minRadius=15, maxRadius=150)
    frame_threshold = cv.inRange(frame_HSV, (low_H, low_S, low_V), (high_H, high_S, high_V))
    
    # Clean image
    
    bn_img = cv.erode (frame_threshold,cv.getStructuringElement(cv.MORPH_RECT,(5,5)),iterations = 1)
    bn_img = cv.dilate (bn_img,cv.getStructuringElement(cv.MORPH_RECT,(5,5)),iterations = 1)
    bn_img_inv = cv.bitwise_not(bn_img)

    contours, hierarchy = cv.findContours(bn_img, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    #cv.drawContours(frame, contours, -1, (0,255,0), 3)

    for contour in contours:
        area = cv.contourArea(contour)
        if area > 8000:
            cv.drawContours(frame, [contour], -1, (0, 255, 0), 2)
            M = cv.moments(contour)    
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
            h, w = frame.shape[:2]
            px, py = kf.predict(cx, cy)                  # Kalman-filtered position (pixels)
            ex = (px - w/2) / (w/2)                      # -1 .. 0 .. +1
            ey = (py - h/2) / (h/2)
            if abs(ex) > 0.05: pan  = clamp(pan  - 0.03 * ex)
            if abs(ey) > 0.05: tilt = clamp(tilt + 0.03 * ey)
            if time.time() - last_sent > 0.05:
                send(pan, tilt)
                last_sent = time.time()
            # Circle the object
            cv.circle (frame,(cx,cy),20,(0,0,255), -1)
            cv.circle (frame,(px,py),20,(255,0,0), 4)     # blue ring = Kalman estimate
            # Green circle outline around the tracked object: a Hough circle whose centre lies inside
            # the colour blob; if Hough finds none there, use the blob's own enclosing circle.
            ring = None
            if circles is not None:
                for (hx, hy, hr) in np.around(circles[0]).astype(int):
                    if cv.pointPolygonTest(contour, (float(hx), float(hy)), False) >= 0:
                        ring = (int(hx), int(hy), int(hr))
                        break
            if ring is None:
                (ex_c, ey_c), er = cv.minEnclosingCircle(contour)
                ring = (int(ex_c), int(ey_c), int(er))
            cv.circle (frame,(ring[0], ring[1]),ring[2],(0, 255, 0), 2)
            cv.circle (frame,(ring[0], ring[1]),2,(0, 0, 255), 3)
            
    
    # Find object in raneg
    

    cv.imshow(window_capture_name, frame)
    cv.imshow(window_detection_name, bn_img_inv)
    
    key = cv.waitKey(30)
    if key == ord('m'):
        print("lowH = %f, lowS = %f, lowV = %f, highH = %f, highS = %f, highV = %f" % (low_H, low_S, low_V, high_H, high_S, high_V))
    if key == ord('q') or key == 27:
        break

send(0, 0)
ser.close()
cv.destroyAllWindows()
