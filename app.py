from flask import Flask, render_template, request, jsonify
import pandas as pd
import cv2
import numpy as np
import os
from ultralytics import YOLO

app = Flask(__name__)

model = YOLO("yolov8n.pt")

SAFE_LIMITS = {
    "wind_speed":25,
    "rotor_speed":25,
    "gearbox_temp":80,
    "generator_temp":75,
    "power_output":2000,
    "vibration_x":0.6,
    "vibration_y":0.6,
    "vibration_z":0.6,
    "ambient_temp":50,
    "humidity":90
}

@app.route("/")
def index():
    return render_template("index.html")


# ---------------- SENSOR PREDICTION ----------------

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    alerts=[]

    for param,value in data.items():

        limit = SAFE_LIMITS.get(param)

        if limit and float(value) > limit:
            alerts.append(param)

    anomaly_count = len(alerts)

    health_score = max(0, 100 - anomaly_count * 10)

    if health_score > 85:
        status = "Excellent Condition"
    elif health_score > 70:
        status = "Good Condition"
    elif health_score > 50:
        status = "Warning"
    else:
        status = "Critical Failure Risk"

    return jsonify({
        "inputs":data,
        "limits":SAFE_LIMITS,
        "alerts":alerts,
        "status":status,
        "health_score":health_score
    })


# ---------------- SCADA DATASET ----------------

@app.route("/upload_csv",methods=["POST"])
def upload_csv():

    file=request.files["file"]
    df=pd.read_csv(file)
    row=df.iloc[0].to_dict()

    return jsonify(row)


# ---------------- OPENCV MOTION DETECTION ----------------

@app.route("/analyze_video", methods=["POST"])
def analyze_video():

    file = request.files["video"]

    path = "temp_video.mp4"
    file.save(path)

    cap = cv2.VideoCapture(path)

    frame_count = 0
    motion_score = 0
    prev_gray = None

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:

            diff = cv2.absdiff(prev_gray, gray)
            score = np.sum(diff)
            motion_score += score

        prev_gray = gray
        frame_count += 1

    cap.release()

    avg_motion = motion_score / max(frame_count,1)

    if avg_motion > 5000000:
        result = "⚠ Motion anomaly detected"
    else:
        result = "✔ Normal turbine motion"

    return jsonify({"result": result})


# ---------------- YOLO AI DETECTION ----------------

@app.route("/detect_ai", methods=["POST"])
def detect_ai():

    file = request.files["video"]

    path = "ai_video.mp4"
    file.save(path)

    cap = cv2.VideoCapture(path)

    anomaly_frames = 0
    total_frames = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        results = model(frame)

        for r in results:

            if len(r.boxes) > 5:
                anomaly_frames += 1

        total_frames += 1

    cap.release()

    if anomaly_frames > total_frames * 0.2:
        result = "⚠ AI detected abnormal turbine behavior"
    else:
        result = "✔ AI inspection shows normal turbine"

    return jsonify({"result": result})


if __name__=="__main__":
    app.run(debug=True)