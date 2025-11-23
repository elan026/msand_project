# Quick: how to use a Python venv (pyvenv equivalent) for this project:
# 1) Create:   python -m venv venv
# Alternate methods to create a venv with a specific Python version:
# - On Windows with the py launcher (recommended if multiple versions installed):
#     py -3.10 -m venv venv310
# - Using a specific Python executable (full path):
#     C:\Python310\python.exe -m venv venv310
# - On Unix / macOS if python3.10 is on PATH:
#     python3.10 -m venv venv310
# - Using virtualenv and specifying interpreter:
#     python -m pip install --user virtualenv
#     virtualenv -p C:\Path\to\python3.10.exe venv310
# - Using pyenv / pyenv-win:
#     pyenv install 3.10.12
#     pyenv local 3.10.12
#     python -m venv venv
# - Using conda:
#     conda create -n msand_py310 python=3.10
#     conda activate msand_py310
# 2) Activate: (CMD)    venv\Scripts\activate.bat
#              (PowerShell) .\venv\Scripts\Activate.ps1
#              (Git Bash/WSL) source venv/bin/activate
# 3) Upgrade pip/install deps:
#              pip install --upgrade pip setuptools wheel
#              pip install -r requirements.txt
# 4) Run:      python flask_msand.py
# Notes: On Windows if TensorFlow fails to load:
#  - Install MSVC redistributable (Visual Studio 2015-2022 x64) and reboot.
#  - If using Python 3.12 and TF has issues, create venv with Python 3.10 or install tensorflow-cpu:
#      pip uninstall tensorflow -y
#      pip install tensorflow-cpu
#  - Conda often avoids native DLL problems: conda create -n tf python=3.10; conda activate tf; pip install tensorflow

# flask_msand.py
from flask import Flask, request, jsonify, send_from_directory
from flask_socketio import SocketIO
from datetime import datetime
import sqlite3
import os
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, 'msand.db')

app = Flask(__name__, static_folder='static', static_url_path='/')
socketio = SocketIO(app, cors_allowed_origins="*")

# ---- DB helpers ----
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
      CREATE TABLE IF NOT EXISTS readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        device_id TEXT,
        ts DATETIME,
        temperature REAL,
        humidity REAL,
        weight_g REAL,
        moisture_adc INTEGER,
        moisture_pct REAL,
        predicted_fm REAL,
        fm_zone TEXT
      );
    ''')
    conn.commit()
    conn.close()

def insert_reading(device_id, ts, temperature, humidity, weight_g, moisture_adc, moisture_pct, predicted_fm=None, fm_zone=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
      INSERT INTO readings (device_id, ts, temperature, humidity, weight_g, moisture_adc, moisture_pct, predicted_fm, fm_zone)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
      (device_id, ts, temperature, humidity, weight_g, moisture_adc, moisture_pct, predicted_fm, fm_zone))
    conn.commit()
    rowid = c.lastrowid
    conn.close()
    return rowid

def get_recent(limit=100):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, device_id, ts, temperature, humidity, weight_g, moisture_adc, moisture_pct, predicted_fm, fm_zone FROM readings ORDER BY ts DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    cols = ['id','device_id','ts','temperature','humidity','weight_g','moisture_adc','moisture_pct','predicted_fm','fm_zone']
    results = [dict(zip(cols, r)) for r in rows]
    return results

# ---- load FM model if present ----
model_path = os.path.join(APP_DIR, "fm_predictor.h5")
fm_model = None
if os.path.exists(model_path):
    try:
        fm_model = load_model(model_path, compile=False)
        print("✅ FM Model loaded")
    except Exception as e:
        print("Failed to load model:", e)

# ---- routes ----
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/sensor-data', methods=['POST'])
def sensor_data():
    data = request.get_json(force=True)
    device_id = data.get('device_id', 'unknown')
    ts = datetime.utcnow().isoformat()
    temperature = float(data.get('temperature') or 0.0)
    humidity = float(data.get('humidity') or 0.0)
    weight_g = float(data.get('weight_g') or 0.0)
    moisture_adc = int(data.get('moisture_adc') or 0)
    moisture_pct = float(data.get('moisture_pct') or 0.0)

    # insert without fm (can be updated later)
    rowid = insert_reading(device_id, ts, temperature, humidity, weight_g, moisture_adc, moisture_pct)
    payload = {
        'id': rowid,
        'device_id': device_id,
        'ts': ts,
        'temperature': temperature,
        'humidity': humidity,
        'weight_g': weight_g,
        'moisture_adc': moisture_adc,
        'moisture_pct': moisture_pct
    }
    socketio.emit('new_reading', payload)
    return jsonify({"status":"ok", "id": rowid}), 201

@app.route('/api/readings', methods=['GET'])
def api_readings():
    limit = int(request.args.get('limit', 100))
    results = get_recent(limit)
    return jsonify(results)

@app.route('/upload')
def upload_page():
    return send_from_directory(app.static_folder, 'upload.html')

@app.route('/api/predict-fm', methods=['POST'])
def predict_fm():
    if fm_model is None:
        return jsonify({"error": "Model not loaded"}), 500
    file = request.files.get('image')
    if not file:
        return jsonify({"error": "No file uploaded"}), 400
    img = Image.open(file).convert('RGB').resize((224, 224))
    x = np.array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    fm_pred = float(fm_model.predict(x)[0][0])
    if fm_pred >= 3.1:
        zone = "Zone I (Coarse)"
    elif fm_pred >= 2.6:
        zone = "Zone II (Medium)"
    elif fm_pred >= 2.2:
        zone = "Zone III (Fine)"
    else:
        zone = "Zone IV (Very Fine)"

    # Save prediction as a reading entry (device 'image_upload')
    ts = datetime.utcnow().isoformat()
    rowid = insert_reading("image_upload", ts, 0.0, 0.0, 0.0, 0, 0.0, predicted_fm=fm_pred, fm_zone=zone)

    return jsonify({
        "predicted_fm": round(fm_pred, 2),
        "zone": zone,
        "db_id": rowid
    })

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(os.path.join(APP_DIR, 'static'), filename)

if __name__ == '__main__':
    init_db()
    socketio.run(app, host='0.0.0.0', port=5000)
