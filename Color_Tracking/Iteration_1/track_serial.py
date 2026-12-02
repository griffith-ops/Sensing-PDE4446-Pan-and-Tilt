# https://docs.opencv.org/trunk/da/d97/tutorial_threshold_inRange.html
# Your inRange tutorial script + serial output to the Arduino (pan_tilt_calibrated.ino)
#
# Run:  python3 track_serial.py
#       python3 track_serial.py --port /dev/ttyACM0 --camera 32

import cv2 as cv
import argparse
import serial
import time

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
parser.add_argument('--port', help='Arduino serial port.', default='/dev/ttyACM0')
parser.add_argument('--baud', help='Serial baud rate.', default=115200, type=int)
args = parser.parse_args()

# ---------------- Serial connection to the Arduino ----------------
ser = serial.Serial(args.port, args.baud, timeout=0.1)
time.sleep(2)   # the Arduino resets when the port opens
print("Serial connected on", args.port)

cap = cv.VideoCapture(args.camera)
if not cap.isOpened():
    raise SystemExit("Could not open camera %d" % args.camera)

cv.namedWindow(window_capture_name)
cv.namedWindow(window_detection_name)

cv.createTrackbar(low_H_name, window_detection_name , low_H, max_value_H, on_low_H_thresh_trackbar)
cv.createTrackbar(high_H_name, window_detection_name , high_H, max_value_H, on_high_H_thresh_trackbar)
cv.createTrackbar(low_S_name, window_detection_name , low_S, max_value, on_low_S_thresh_trackbar)
cv.createTrackbar(high_S_name, window_detection_name , high_S, max_value, on_high_S_thresh_trackbar)
cv.createTrackbar(low_V_name, window_detection_name , low_V, max_value, on_low_V_thresh_trackbar)
cv.createTrackbar(high_V_name, window_detection_name , high_V, max_value, on_high_V_thresh_trackbar)

# H: 0, 6; S; 200, 255; V: 032, 084

MIN_AREA = 8000
SEND_INTERVAL = 0.03     # seconds between serial lines (~33 per second)
last_sent = 0.0

try:
    while True:
        ret, frame = cap.read()
        if frame is None:
            break
        frame_HSV = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        frame_blur = cv.blur(frame, (7, 7))
        frame_threshold = cv.inRange(frame_HSV, (low_H, low_S, low_V), (high_H, high_S, high_V))
        # Clean image
        bn_img = cv.erode (frame_threshold,cv.getStructuringElement(cv.MORPH_RECT,(5,5)),iterations = 1)
        bn_img = cv.dilate (bn_img,cv.getStructuringElement(cv.MORPH_RECT,(5,5)),iterations = 1)
        bn_img_inv = cv.bitwise_not(bn_img)

        contours, hierarchy = cv.findContours(bn_img, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

        # Use only the LARGEST blob above the area threshold
        best = None
        best_area = MIN_AREA
        for contour in contours:
            area = cv.contourArea(contour)
            if area > best_area:
                best, best_area = contour, area

        if best is not None:
            M = cv.moments(best)
            if M['m00'] != 0:
                cx = int(M['m10']/M['m00'])
                cy = int(M['m01']/M['m00'])
                cv.drawContours(frame, [best], -1, (0, 255, 0), 2)
                # Circle the object
                cv.circle (frame,(cx,cy),20,(0,0,255), -1)

                # ---- Send the object position to the Arduino ----
                h, w = frame.shape[:2]
                now = time.time()
                if now - last_sent >= SEND_INTERVAL:
                    ser.write(f"O {cx},{cy},{w},{h}\n".encode())
                    last_sent = now

        cv.imshow(window_capture_name, frame)
        cv.imshow(window_detection_name, bn_img_inv)
        key = cv.waitKey(30)
        if key == ord('m'):
            print("lowH = %f, lowS = %f, lowV = %f, highH = %f, highS = %f, highV = %f" % (low_H, low_S, low_V, high_H, high_S, high_V))
        if key == ord('c'):
            ser.write(b"C\n")    # go to the home position
        if key == ord('q') or key == 27:
            break
finally:
    try:
        ser.write(b"C\n")        # return to home on exit
        time.sleep(0.3)
    except Exception:
        pass
    ser.close()
    cap.release()
    cv.destroyAllWindows()
