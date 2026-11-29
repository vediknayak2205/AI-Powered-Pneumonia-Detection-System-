import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import tensorflow as tf
import numpy as np
import json
import math
import re

from flask import (
    Flask, render_template, request,
    send_from_directory, send_file, abort
)
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from datetime import datetime, timezone, timedelta
from uuid import uuid4
from io import BytesIO
from threading import Lock
from textwrap import wrap

app = Flask(__name__)

# ==========================================
# Configuration
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
REPORT_FOLDER = os.path.join(BASE_DIR, "reports")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["REPORT_FOLDER"] = REPORT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

Image.MAX_IMAGE_PIXELS = 20_000_000

VALIDATOR_THRESHOLD = 0.99999
TEMPERATURE = 1.3124024672068606

ALLOWED_FORMATS = {"JPEG", "PNG"}

IST = timezone(timedelta(hours=5, minutes=30))

# ==========================================
# Load Pneumonia Model
# ==========================================

model = tf.keras.models.load_model(
    os.path.join(
        BASE_DIR,
        "models",
        "pneumonia_model_new.keras"
    ),
    compile=False
)

model_lock = Lock()

# ==========================================
# Load Chest X-Ray Validator V2
# ==========================================

validator_path = os.path.join(
    BASE_DIR,
    "xray_validator_v2.tflite"
)

interpreter = tf.lite.Interpreter(
    model_path=validator_path,
    num_threads=1
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

validator_lock = Lock()

# ==========================================
# Chest X-Ray Validation
# ==========================================

def is_chest_xray(filepath):

    with Image.open(filepath) as img:

        img = img.convert("L")

        img = img.resize(
            (96, 96),
            Image.Resampling.BICUBIC
        )

        arr = np.asarray(
            img,
            dtype=np.float32
        ).reshape(1, 96, 96, 1)

    with validator_lock:

        interpreter.set_tensor(
            input_details[0]["index"],
            arr
        )

        interpreter.invoke()

        prediction = interpreter.get_tensor(
            output_details[0]["index"]
        )

        score = float(prediction[0][0])

    app.logger.warning(
        "Chest X-Ray Validation Score: %.10f",
        score
    )

    return (
        np.isfinite(score)
        and VALIDATOR_THRESHOLD <= score <= 1.0
    )

# ==========================================
# Confidence Calibration
# ==========================================

def calibrate_probability(score):

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid prediction score")

    score = float(
        np.clip(score, 1e-7, 1 - 1e-7)
    )

    logit = math.log(score / (1 - score))

    calibrated_score = 1 / (
        1 + math.exp(-logit / TEMPERATURE)
    )

    return calibrated_score

# ==========================================
# Utility Functions
# ==========================================

def remove_file(filepath):

    try:
        os.remove(filepath)

    except OSError:
        pass


def invalid_image():

    return render_template(
        "index.html",
        result="Invalid Image",
        confidence=None,
        image_file=None,
        report=None
    )


def valid_filename(filename):

    return bool(
        filename and re.fullmatch(
            r"[a-f0-9]{32}\.png",
            filename
        )
    )


def metadata_path(filename):

    return os.path.join(
        REPORT_FOLDER,
        filename + ".json"
    )


def get_saved_report(filename):

    if not valid_filename(filename):
        abort(404)

    try:

        with open(
            metadata_path(filename),
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except (OSError, ValueError):
        abort(404)

# ==========================================
# Security Headers
# ==========================================

@app.after_request
def security_headers(response):

    response.headers["Cache-Control"] = (
        "no-store, private"
    )

    response.headers["X-Content-Type-Options"] = (
        "nosniff"
    )

    response.headers["Referrer-Policy"] = (
        "no-referrer"
    )

    return response

# ==========================================
# Show Uploaded Image
# ==========================================

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    get_saved_report(filename)

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )

# ==========================================
# Generate PDF Report
# ==========================================

@app.route("/download_report")
def download_report():

    image_file = request.args.get("image")

    saved_report = get_saved_report(image_file)

    result = saved_report["result"]
    confidence = saved_report["confidence"]
    finding = saved_report["finding"]
    recommendation = saved_report["recommendation"]

    image_path = os.path.join(
        UPLOAD_FOLDER,
        image_file
    )

    if not os.path.isfile(image_path):
        abort(404)

    buffer = BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    # ======================================
    # Header
    # ======================================

    pdf.setFont("Helvetica-Bold", 20)

    pdf.drawCentredString(
        width / 2,
        height - 60,
        "AI PNEUMONIA DETECTION REPORT"
    )

    pdf.setFont("Helvetica", 10)

    pdf.drawCentredString(
        width / 2,
        height - 80,
        "AI-Powered Chest X-Ray Analysis"
    )

    # ======================================
    # Date and Time (IST)
    # ======================================

    current_time = datetime.now(IST).strftime(
        "%d-%m-%Y | %I:%M:%S %p IST"
    )

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        60,
        height - 120,
        f"Report Date & Time: {current_time}"
    )

    # ======================================
    # X-Ray Image
    # ======================================

    with Image.open(image_path) as img:

        img = img.convert("RGB")

        img.thumbnail((350, 300))

        pdf.drawImage(
            ImageReader(img),
            120,
            height - 450,
            width=350,
            height=280,
            preserveAspectRatio=True,
            anchor="c"
        )

    # ======================================
    # Prediction Result
    # ======================================

    pdf.setFont("Helvetica-Bold", 15)

    pdf.drawString(
        60,
        height - 480,
        "Prediction Result"
    )

    pdf.setFont("Helvetica", 12)

    pdf.drawString(
        60,
        height - 505,
        f"Prediction: {result}"
    )

    pdf.drawString(
        60,
        height - 527,
        f"Calibrated Model Confidence: {confidence}%"
    )

    # ======================================
    # AI Findings
    # ======================================

    pdf.setFont("Helvetica-Bold", 15)

    pdf.drawString(
        60,
        height - 560,
        "AI Findings"
    )

    pdf.setFont("Helvetica", 10)

    y = height - 580

    for line in wrap(finding, width=85):

        pdf.drawString(60, y, line)
        y -= 15

    # ======================================
    # Recommendation
    # ======================================

    y -= 15

    pdf.setFont("Helvetica-Bold", 13)

    pdf.drawString(
        60,
        y,
        "Recommendation"
    )

    y -= 20

    pdf.setFont("Helvetica", 10)

    for line in wrap(recommendation, width=85):

        pdf.drawString(60, y, line)
        y -= 15

    # ======================================
    # Medical Disclaimer
    # ======================================

    y -= 15

    pdf.setFont("Helvetica-Bold", 11)

    pdf.drawString(
        60,
        y,
        "Medical Disclaimer"
    )

    y -= 17

    pdf.setFont("Helvetica", 9)

    disclaimer = (
        "Educational and research use only. "
        "The pneumonia model was trained on pediatric "
        "chest X-rays. Clinical and adult performance "
        "are not established. Confidence is a model "
        "score, not a verified probability of disease. "
        "This result does not replace medical diagnosis."
    )

    for line in wrap(disclaimer, width=100):

        pdf.drawString(60, y, line)
        y -= 12

    # ======================================
    # Footer
    # ======================================

    pdf.setFont("Helvetica", 8)

    pdf.drawCentredString(
        width / 2,
        25,
        "AI Pneumonia Detection System"
    )

    pdf.save()

    buffer.seek(0)

    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="AI_Pneumonia_Report.pdf"
    )

# ==========================================
# Upload Size Error
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return invalid_image(), 413

# ==========================================
# Main Prediction Route
# ==========================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    confidence = None
    image_file = None
    report = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:
            return invalid_image()

        image_file = uuid4().hex + ".png"

        filepath = os.path.join(
            UPLOAD_FOLDER,
            image_file
        )

        # ==================================
        # Image Format Verification
        # ==================================

        try:

            with Image.open(file.stream) as img:

                if img.format not in ALLOWED_FORMATS:
                    return invalid_image()

                if img.width * img.height > 20_000_000:
                    return invalid_image()

                img.verify()

            file.stream.seek(0)

            with Image.open(file.stream) as img:

                clean_image = img.convert("L")

                # Remove embedded image metadata
                clean_image.info.clear()

                clean_image.save(
                    filepath,
                    format="PNG"
                )

        except Exception:

            remove_file(filepath)

            return invalid_image()

        # ==================================
        # Chest X-Ray Validator V2
        # ==================================

        try:

            valid_xray = is_chest_xray(filepath)

        except Exception:

            app.logger.exception(
                "X-Ray validator failed"
            )

            remove_file(filepath)

            return (
                "Image validation temporarily unavailable",
                503
            )

        if not valid_xray:

            remove_file(filepath)

            return invalid_image()

        # ==================================
        # Pneumonia Image Preprocessing
        # ==================================

        try:

            with Image.open(filepath) as img:

                img = img.convert("L")

                img = img.resize(
                    (128, 128),
                    Image.Resampling.BICUBIC
                )

                img_array = np.asarray(
                    img,
                    dtype=np.float32
                ).reshape(1, 128, 128, 1)

            # ==================================
            # Pneumonia Prediction
            # ==================================

            app.logger.warning(
                "Starting model inference"
            )

            with model_lock:

                prediction = model(
                    img_array,
                    training=False
                ).numpy()

            app.logger.warning(
                "Model inference completed"
            )

            raw_score = float(prediction[0][0])

            # ==================================
            # Calibrated Confidence
            # ==================================

            score = calibrate_probability(raw_score)

            app.logger.warning(
                "Raw score: %.8f | Calibrated score: %.8f",
                raw_score,
                score
            )

            # ==================================
            # Classification
            # ==================================

            if score >= 0.5:

                result = "PNEUMONIA"

                confidence = round(
                    score * 100,
                    2
                )

                finding = (
                    "The AI model detected patterns "
                    "associated with pneumonia."
                )

            else:

                result = "NORMAL"

                confidence = round(
                    (1 - score) * 100,
                    2
                )

                finding = (
                    "The AI model did not detect "
                    "patterns strongly associated "
                    "with pneumonia."
                )

            recommendation = (
                "Research model trained on pediatric "
                "chest X-rays. Adult performance is "
                "not established. Consult a qualified "
                "medical professional."
            )

            report = {
                "title": "AI X-Ray Analysis Report",
                "finding": finding,
                "confidence": f"{confidence}%",
                "recommendation": recommendation
            }

            # ==================================
            # Save Trusted Report Metadata
            # ==================================

            saved_report = {
                "result": result,
                "confidence": confidence,
                "finding": finding,
                "recommendation": recommendation
            }

            with open(
                metadata_path(image_file),
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(saved_report, f)

        except Exception:

            app.logger.exception(
                "Pneumonia prediction failed"
            )

            remove_file(filepath)

            remove_file(
                metadata_path(image_file)
            )

            return (
                "Prediction temporarily unavailable",
                503
            )

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_file=image_file,
        report=report
    )

# ==========================================
# Run Application
# ==========================================

if __name__ == "__main__":

    app.run(debug=False)
