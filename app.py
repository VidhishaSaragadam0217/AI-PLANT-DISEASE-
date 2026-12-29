
from flask import (
    Flask, request, jsonify, render_template,
    redirect, url_for, session, flash
)
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

import tensorflow as tf
import numpy as np
import sqlite3
import os
import uuid


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

app.secret_key = os.environ.get(
    "PLANT_DOCTOR_SECRET",
    "change-this-secret-key-before-deployment"
)

DEVICE_TOKEN = os.environ.get(
    "PLANT_DOCTOR_DEVICE_TOKEN",
    "change-this-device-token"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB = os.path.join(BASE_DIR, "plantdoctor.db")

STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")

os.makedirs(UPLOAD_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD EFFICIENTNET MODEL
# --------------------------------------------------

MODEL_PATH = os.path.join(
    BASE_DIR, "plant_disease_efficientnet.keras"
)

CLASS_PATH = os.path.join(
    BASE_DIR, "class_names.txt"
)

model = tf.keras.models.load_model(MODEL_PATH)


def load_classes():

    result = {}

    with open(CLASS_PATH, "r", encoding="utf-8") as f:

        for line in f:

            if ":" in line:

                index, name = line.strip().split(":", 1)

                result[int(index.strip())] = name.strip()

    if len(result) != model.output_shape[-1]:

        raise ValueError(
            "Model output and class_names.txt count do not match."
        )

    return result


classes = load_classes()


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def db():

    con = sqlite3.connect(DB)

    con.row_factory = sqlite3.Row

    con.execute("PRAGMA foreign_keys = ON")

    return con


# --------------------------------------------------
# DATABASE TABLES
# --------------------------------------------------

def init_db():

    with db() as con:

        con.executescript("""

        CREATE TABLE IF NOT EXISTS farmers (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL

        );


        CREATE TABLE IF NOT EXISTS disease_info (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            symptoms TEXT NOT NULL DEFAULT '',
            causes TEXT NOT NULL DEFAULT '',
            treatment TEXT NOT NULL DEFAULT '',
            prevention TEXT NOT NULL DEFAULT '',
            fertilizer TEXT NOT NULL DEFAULT '',
            organic_care TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL

        );


        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id INTEGER NOT NULL,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            image_path TEXT NOT NULL DEFAULT '',
            time TEXT NOT NULL,

            FOREIGN KEY (farmer_id)
            REFERENCES farmers(id)
            ON DELETE CASCADE

        );


        CREATE INDEX IF NOT EXISTS idx_predictions_farmer_time

        ON predictions(farmer_id, id DESC);

        """)


init_db()


# --------------------------------------------------
# LOGIN REQUIRED DECORATOR
# --------------------------------------------------

def login_required(fn):

    @wraps(fn)

    def wrapper(*args, **kwargs):

        if "farmer_id" not in session:

            if request.path.startswith("/api/") or request.path == "/predict":

                return jsonify({
                    "error": "Please log in first."
                }), 401

            return redirect(url_for("login"))

        return fn(*args, **kwargs)

    return wrapper


# --------------------------------------------------
# DEFAULT DISEASE ADVICE
# --------------------------------------------------

def advice_for(disease):

    if "healthy" in disease.lower():

        return {

            "description":
                "The model classified this image as healthy.",

            "symptoms":
                "No disease symptoms were identified by the model.",

            "causes":
                "Not applicable based on this prediction.",

            "treatment":
                "Continue regular watering, suitable sunlight, and routine inspection.",

            "prevention":
                "Keep tools clean and inspect new leaves regularly.",

            "fertilizer":
                "Use fertilizer according to crop, soil test, and local agricultural guidance.",

            "organic_care":
                "Maintain healthy soil with mature compost where suitable."

        }

    return {

        "description":
            "The model detected a possible plant disease. Confirm the result before treatment.",

        "symptoms":
            "Inspect leaves, stems, and nearby plants for matching symptoms.",

        "causes":
            "Possible causes vary by crop and disease; the image prediction alone cannot confirm the cause.",

        "treatment":
            "Remove severely affected plant material only when appropriate. Confirm diagnosis with an agriculture expert before applying chemicals.",

        "prevention":
            "Avoid unnecessary leaf wetness, keep tools clean, and monitor nearby plants.",

        "fertilizer":
            "Do not apply fertilizer solely because of this prediction; follow crop and soil-test recommendations.",

        "organic_care":
            "Use clean cultivation practices and seek local agricultural advice before using any remedy."

    }


# --------------------------------------------------
# GET DISEASE INFORMATION
# --------------------------------------------------

def get_disease_info(disease):

    with db() as con:

        row = con.execute(

            "SELECT * FROM disease_info WHERE disease = ?",

            (disease,)

        ).fetchone()


    if row:

        return {

            "description": row["description"],
            "symptoms": row["symptoms"],
            "causes": row["causes"],
            "treatment": row["treatment"],
            "prevention": row["prevention"],
            "fertilizer": row["fertilizer"],
            "organic_care": row["organic_care"]

        }

    return advice_for(disease)


# --------------------------------------------------
# HOME DASHBOARD
# --------------------------------------------------

@app.route("/")
def home():

    if "farmer_id" not in session:

        return redirect(url_for("login"))

    return render_template(

        "index.html",

        farmer_name=session.get("farmer_name", "Farmer")

    )


# --------------------------------------------------
# FARMER REGISTRATION
# --------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()

        email = request.form.get("email", "").strip().lower()

        password = request.form.get("password", "")


        if not name or not email or not password:

            flash("All fields are required.", "error")

            return render_template("register.html")


        if len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "error"
            )

            return render_template("register.html")


        try:

            with db() as con:

                con.execute(

                    """
                    INSERT INTO farmers
                    (name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,

                    (
                        name,
                        email,
                        generate_password_hash(password),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    )

                )


            flash("Account created. Please log in.", "success")

            return redirect(url_for("login"))


        except sqlite3.IntegrityError:

            flash("This email is already registered.", "error")


    return render_template("register.html")


# --------------------------------------------------
# FARMER LOGIN
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()

        password = request.form.get("password", "")


        with db() as con:

            farmer = con.execute(

                "SELECT * FROM farmers WHERE email = ?",

                (email,)

            ).fetchone()


        if farmer and check_password_hash(
            farmer["password_hash"], password
        ):

            session.clear()

            session["farmer_id"] = farmer["id"]

            session["farmer_name"] = farmer["name"]

            return redirect(url_for("home"))


        flash("Email or password is incorrect.", "error")


    return render_template("login.html")


# --------------------------------------------------
# LOGOUT
# --------------------------------------------------

@app.route("/logout", methods=["POST"])
def logout():

    session.clear()

    return redirect(url_for("login"))


# --------------------------------------------------
# CAMERA PAGE
# --------------------------------------------------

@app.route("/camera")
@login_required
def camera():

    if os.path.exists(
        os.path.join(BASE_DIR, "templates", "camera.html")
    ):

        return render_template("camera.html")

    return redirect(url_for("home"))


# --------------------------------------------------
# HISTORY PAGE
# --------------------------------------------------

@app.route("/history")
@login_required
def history():

    return render_template("history.html")


# --------------------------------------------------
# PROFILE PAGE
# --------------------------------------------------

@app.route("/profile")
@login_required
def profile():

    with db() as con:

        farmer = con.execute(

            """
            SELECT name, email, created_at
            FROM farmers
            WHERE id = ?
            """,

            (session["farmer_id"],)

        ).fetchone()


        total_scans = con.execute(

            """
            SELECT COUNT(*)
            FROM predictions
            WHERE farmer_id = ?
            """,

            (session["farmer_id"],)

        ).fetchone()[0]


    return render_template(

        "profile.html",

        farmer=farmer,

        total_scans=total_scans

    )


# --------------------------------------------------
# LATEST PREDICTION API
# --------------------------------------------------

@app.route("/api/latest")
@login_required
def api_latest():

    with db() as con:

        row = con.execute("""

            SELECT
                p.id,
                p.disease,
                p.confidence,
                p.image_path,
                p.time

            FROM predictions p

            WHERE p.farmer_id = ?

            ORDER BY p.id DESC

            LIMIT 1

        """, (session["farmer_id"],)).fetchone()


    # No prediction available
    if not row:

        return jsonify({

            "id": None,

            "disease": "Waiting for image...",

            "confidence": 0,

            "description": "Waiting for prediction.",

            "advice": "Waiting for prediction.",

            "advice_te": "Prediction kosam wait chesthunnam.",

            "image": "",

            "low_confidence": False,

            "time": ""

        })


    data = dict(row)

    info = get_disease_info(data["disease"])

    data.update(info)

    data["image"] = data.pop("image_path")

    data["advice"] = info["treatment"]

    data["advice_te"] = (
        "Treatment mundhu disease ni confirm chesukondi."
    )

    data["low_confidence"] = data["confidence"] < 60

    return jsonify(data)


# --------------------------------------------------
# PREDICTION HISTORY API
# --------------------------------------------------

@app.route("/api/history")
@login_required
def api_history():

    with db() as con:

        rows = con.execute("""

            SELECT

                id,
                disease,
                confidence,
                image_path AS image,
                time

            FROM predictions

            WHERE farmer_id = ?

            ORDER BY id DESC

            LIMIT 100

        """, (session["farmer_id"],)).fetchall()


    return jsonify([dict(r) for r in rows])


# --------------------------------------------------
# ESP32-CAM IMAGE PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    # DEVICE AUTHENTICATION

    supplied_token = request.headers.get(
        "X-Device-Token", ""
    )

    device_authorized = (
        bool(DEVICE_TOKEN)
        and supplied_token == DEVICE_TOKEN
    )


    if not device_authorized and "farmer_id" not in session:

        return jsonify({

            "error":
                "Login required, or provide a valid X-Device-Token."

        }), 401


    # IDENTIFY FARMER ACCOUNT

    farmer_id = session.get("farmer_id")


    if device_authorized:

        try:

            configured_id = int(
                os.environ.get(
                    "PLANT_DOCTOR_DEVICE_FARMER_ID",
                    "0"
                )
            )

        except ValueError:

            configured_id = 0


        with db() as con:

            if configured_id:

                owner = con.execute(

                    "SELECT id FROM farmers WHERE id = ?",

                    (configured_id,)

                ).fetchone()

            else:

                owner = con.execute(

                    """
                    SELECT id FROM farmers
                    ORDER BY id LIMIT 1
                    """

                ).fetchone()


        if not owner:

            return jsonify({

                "error":
                    "Create a farmer account in the dashboard before using the camera."

            }), 400


        farmer_id = owner["id"]


    try:

        # READ IMAGE DIMENSIONS

        width = int(
            request.headers.get("X-Image-Width", "0")
        )

        height = int(
            request.headers.get("X-Image-Height", "0")
        )


        data = request.get_data()


        if width <= 0 or height <= 0:

            return jsonify({

                "error": "Missing image dimensions"

            }), 400


        # CHECK RGB565 IMAGE DATA

        if len(data) != width * height * 2:

            return jsonify({

                "error": "Invalid RGB565 image data",

                "received_bytes": len(data),

                "expected_bytes": width * height * 2

            }), 400


        # CONVERT RGB565 TO RGB

        rgb565 = np.frombuffer(
            data,
            dtype=">u2"
        ).reshape(height, width)


        r = (
            ((rgb565 >> 11) & 0x1F) * 255 // 31
        )

        g = (
            ((rgb565 >> 5) & 0x3F) * 255 // 63
        )

        b = (
            (rgb565 & 0x1F) * 255 // 31
        )


        rgb = np.stack(
            [r, g, b],
            axis=-1
        ).astype(np.uint8)


        img = Image.fromarray(rgb)


        # SAVE CAPTURED IMAGE

        filename = (
            f"farmer_{farmer_id}_{uuid.uuid4().hex}.jpg"
        )

        disk_path = os.path.join(
            UPLOAD_DIR,
            filename
        )

        img.save(
            disk_path,
            format="JPEG",
            quality=92
        )


        image_url = "/static/uploads/" + filename


        # PREPROCESS IMAGE FOR EFFICIENTNET

        model_img = img.resize((224, 224))

        arr = np.expand_dims(

            np.asarray(
                model_img,
                dtype=np.float32
            ),

            axis=0

        )

        arr = preprocess_input(arr)


        # MODEL PREDICTION

        preds = model.predict(
            arr,
            verbose=0
        )[0]


        idx = int(np.argmax(preds))

        confidence = round(
            float(preds[idx]) * 100,
            2
        )


        # REJECT LOW CONFIDENCE PREDICTIONS

        if confidence < 70:

            return jsonify({

                "error":
                    "Unable to identify the disease reliably.",

                "message":
                    "Please capture a clear plant leaf image.",

                "confidence": confidence

            }), 422


        # GET DISEASE NAME

        disease = classes.get(
            idx,
            f"Class {idx}"
        )


        now = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )


        # SAVE PREDICTION IN DATABASE

        with db() as con:

            cursor = con.execute("""

                INSERT INTO predictions

                (
                    farmer_id,
                    disease,
                    confidence,
                    image_path,
                    time
                )

                VALUES (?, ?, ?, ?, ?)

            """, (

                farmer_id,
                disease,
                confidence,
                image_url,
                now

            ))

            prediction_id = cursor.lastrowid


        print(
            f"Farmer {farmer_id} | {disease} | {confidence}%"
        )


        # RETURN PREDICTION RESULT

        return jsonify({

            "id": prediction_id,

            "disease": disease,

            "confidence": confidence,

            "image": image_url,

            "time": now

        })


    except Exception as e:

        app.logger.exception(
            "Prediction failed"
        )

        return jsonify({

            "error": str(e)

        }), 500


# --------------------------------------------------
# DISEASE INFORMATION API
# --------------------------------------------------

@app.route("/api/disease-info")
@login_required
def api_disease_info():

    disease = request.args.get(
        "disease", ""
    ).strip()


    if not disease:

        return jsonify({

            "error":
                "Provide disease query parameter"

        }), 400


    return jsonify({

        "disease": disease,

        **get_disease_info(disease)

    })


# --------------------------------------------------
# RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    print("Database:", DB)

    print("Model classes:", len(classes))

    print("RUNNING FILE:", os.path.abspath(__file__))

    print("TEMPLATE FOLDER:", app.template_folder)

    app.run(

        host="0.0.0.0",

        port=5001,

        debug=False

    )