from flask import Flask, request, jsonify
import os, threading, subprocess, time, joblib
import pandas as pd
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_extraction import extract_features  # đường dẫn tuỳ bạn

app = Flask(__name__)

DATA_PATH = "data/dataset_malwares.csv"
MODEL_PATH = "models/malwareclassifier.pkl"
os.makedirs("models", exist_ok=True)

# --- Monitoring ---
os.makedirs("monitoring", exist_ok=True)
MONITOR_FILE = "monitoring/current.csv"

def append_monitoring_row(features_df, pred):
    """Ghi lại features + dự đoán + timestamp vào monitoring/current.csv"""
    row = features_df.copy()
    row["__prediction__"] = pred[0]
    row["__ts__"] = int(time.time())

    if os.path.exists(MONITOR_FILE):
        pd.concat([pd.read_csv(MONITOR_FILE), row], ignore_index=True) \
          .to_csv(MONITOR_FILE, index=False)
    else:
        row.to_csv(MONITOR_FILE, index=False)

# --- Model loader có hot-reload ---
class ModelHolder:
    def __init__(self, path):
        self.path = path
        self._model = joblib.load(path) if os.path.exists(path) else None
        self._mtime = os.path.getmtime(path) if os.path.exists(path) else None
        self._lock = threading.Lock()

    def _load(self):
        if os.path.exists(self.path):
            self._model = joblib.load(self.path)
            self._mtime = os.path.getmtime(self.path)
            print("Model loaded:", self.path)
        else:
            self._model = None
            self._mtime = None
            print("Model not found yet")

    def get(self):
        with self._lock:
            if os.path.exists(self.path):
                mtime = os.path.getmtime(self.path)
                if self._mtime != mtime:
                    self._load()
            return self._model

model_holder = ModelHolder(MODEL_PATH)

# --- Trigger DVC train ở background ---
def run_training_async():
    def job():
        try:
            subprocess.run(["dvc", "repro"], check=False)
            print("Training finished.")
        except Exception as e:
            print("Training error:", e)
    threading.Thread(target=job, daemon=True).start()

@app.route("/update_csv", methods=["POST"])
def update_csv():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "File must be CSV"}), 400

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    f.save(DATA_PATH)

    subprocess.run(["dvc", "add", DATA_PATH], check=False)
    subprocess.run(["git", "add", f"{DATA_PATH}.dvc", ".gitignore"], check=False)
    subprocess.run(["git", "commit", "-m", "Update dataset via API"], check=False)

    run_training_async()
    return jsonify({"status": "ok", "message": "Dataset updated. Training started."})

@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    save_path = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(save_path)

    model = model_holder.get()
    if model is None:
        return jsonify({"error": "Model not ready yet"}), 503

    features = extract_features(save_path)  # DataFrame (1 row)
    prediction = model.predict(features)

    # --- Ghi log monitoring ---
    append_monitoring_row(features, prediction)

    return jsonify({"prediction": "Malware" if prediction[0] == 1 else "Safe"})

@app.route("/")
def ok():
    return "Service OK"

# --- Update model thủ công ---
@app.route("/update_model", methods=["POST"])
def update_model():
    token = request.args.get("token", "")
    if token != os.environ.get("DEPLOY_TOKEN", ""):
        return jsonify({"error": "unauthorized"}), 401

    f = request.files.get("file")
    if not f:
        return jsonify({"error": "no file"}), 400

    tmp_path = "models/_incoming.pkl"
    f.save(tmp_path)
    try:
        new_model = joblib.load(tmp_path)  # sanity check
    except Exception as e:
        os.remove(tmp_path)
        return jsonify({"error": f"invalid model: {e}"}), 400

    os.replace(tmp_path, MODEL_PATH)

    # hot reload vào holder
    with model_holder._lock:
        model_holder._model = new_model
        model_holder._mtime = os.path.getmtime(MODEL_PATH)

    return jsonify({"status": "ok", "message": "model updated"})

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        run_training_async()
        time.sleep(1)
    app.run(host="0.0.0.0", port=5001, debug=True)
