
"""
Red Object Follower with Raspberry Pi + AUPPBot
Uses ONNX model for inference and HSV tracking to control 4-wheel robot
"""

import cv2, time, numpy as np
from threading import Thread, Lock
from flask import Flask, Response, make_response, jsonify
import onnxruntime as ort
from auppbot import AUPPBot
import os

# ---------------- CONFIG ----------------
MODEL_PATH   = "/home/aupp/Documents/Team_6_Afternoon/red_classifier.onnx"
CAM_INDEX    = 0
ROBOT_PORT   = "/dev/ttyUSB0"

SCORE_THRESHOLD = 0.5
CAM_WIDTH  = 640
CAM_HEIGHT = 480
JPEG_QUALITY = 70

# HSV thresholds
AREA_THRESHOLD = 300
LOWER_RED1 = np.array([0, 120, 70])
UPPER_RED1 = np.array([10, 255, 255])
LOWER_RED2 = np.array([170, 120, 70])
UPPER_RED2 = np.array([180, 255, 255])

# ---------------- ROBOT INIT ----------------
try:
    robot = AUPPBot(port=ROBOT_PORT, baud=115200, auto_safe=True)
    ROBOT_ENABLED = True
    print(f"✓ Robot connected on {ROBOT_PORT}")
except Exception as e:
    print(f"⚠️ Robot connection failed: {e}")
    robot = None
    ROBOT_ENABLED = False

# ---------------- ROBOT MOVEMENT (4 MOTOR VERSION) ----------------
def stop():
    if ROBOT_ENABLED and robot:
        robot.motor1.speed(0)
        robot.motor2.speed(0)
        robot.motor3.speed(0)
        robot.motor4.speed(0)

def forward():
    if ROBOT_ENABLED and robot:
        robot.motor1.speed(20)
        robot.motor2.speed(20)
        robot.motor3.speed(20)
        robot.motor4.speed(20)

def turn_left():
    if ROBOT_ENABLED and robot:
        robot.motor1.speed(-20)
        robot.motor2.speed(-20)
        robot.motor3.speed(20)
        robot.motor4.speed(20)

def turn_right():
    if ROBOT_ENABLED and robot:
        robot.motor1.speed(20)
        robot.motor2.speed(20)
        robot.motor3.speed(-20)
        robot.motor4.speed(-20)

# ---------------- MODEL ----------------
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
print(f"✓ Model loaded: {MODEL_PATH}")

# ---------------- CAMERA THREAD ----------------
class Camera:
    def __init__(self, index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.ok, self.frame = self.cap.read()
        self.lock = Lock()
        self.running = True

        Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.ok, self.frame = ok, frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()

cam = Camera(index=CAM_INDEX, width=CAM_WIDTH, height=CAM_HEIGHT)

# ---------------- FLASK APP ----------------
app = Flask(__name__)

INDEX_HTML = """
<!doctype html>
<html><head><title>Red Follower Robot</title></head>
<body style="background:black;color:white;text-align:center;">
<h1>Red Object Follower</h1>
<img src="/stream" style="width:80%;"/>
</body></html>
"""

@app.route("/")
def index():
    return make_response(INDEX_HTML, 200)

# ---------------- MJPEG STREAM + INFERENCE LOOP ----------------
def gen_mjpeg():
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue

        frame = cv2.rotate(frame, cv2.ROTATE_180)
        annotated = frame.copy()

        # ---------------- INFERENCE (ONNX) ----------------
        small = cv2.resize(frame, (128,128))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        input_tensor = np.expand_dims(rgb.transpose(2,0,1), axis=0).astype(np.float32) / 255.0

        outputs = session.run(None, {input_name: input_tensor})
        pred_class = int(np.argmax(outputs[0], axis=1)[0])
        red_detected = (pred_class == 1)


# ---------------- HSV DETECTION ----------------
        position = "N/A"
        HSV = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(cv2.inRange(HSV, LOWER_RED1, UPPER_RED1),
                              cv2.inRange(HSV, LOWER_RED2, UPPER_RED2))

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > AREA_THRESHOLD:
                x, y, w, h = cv2.boundingRect(largest)
                cx = x + w // 2

                cv2.rectangle(annotated, (x,y), (x+w,y+h), (0,0,255), 2)

                left_thr = 0.4 * frame.shape[1]
                right_thr = 0.6 * frame.shape[1]

                if cx < left_thr:
                    position = "Left"
                elif cx > right_thr:
                    position = "Right"
                else:
                    position = "Center"

        # ---------------- ROBOT CONTROL ----------------
        if red_detected:
            if position == "Center":
                forward()
                action = "Forward"
            elif position == "Left":
                turn_left()
                action = "Turn Left"
            elif position == "Right":
                turn_right()
                action = "Turn Right"
            else:
                stop()
                action = "Stop / Scan"
        else:
            stop()
            action = "Stop / Scan"

        # ---------------- DRAW INFO ----------------
        cv2.putText(annotated, f"Red Detected: {red_detected}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(annotated, f"Position: {position}", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(annotated, f"Action: {action}", (10,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # ---------------- STREAM ----------------
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            continue

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               jpg.tobytes() + b"\r\n")

@app.route("/stream")
def stream():
    return Response(gen_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/status")
def api_status():
    return jsonify({"robot_enabled": ROBOT_ENABLED})

# ---------------- MAIN ----------------
if __name__ == "__main__":
    
    print("Red Follower Robot running...")
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True)
    finally:
        stop()
        cam.release()
        if ROBOT_ENABLED and robot:
            robot.close()