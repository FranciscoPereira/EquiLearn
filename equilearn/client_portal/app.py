"""EquiLearn Client Portal — institution-side interface for feeding the federated model."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, jsonify, session

from equilearn.model import StudentRiskModel, FEATURES, LABEL, _deserialize

BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXT = {".csv"}

app = Flask(__name__, template_folder="templates")
app.secret_key = "equilearn-client-portal-secret"

# In-memory store of submitted weights per session (simulates federation queue)
SUBMISSION_STORE: list[dict] = []


def _allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXT


def _load_global_params() -> bytes | None:
    p = MODEL_DIR / "global_model.bin"
    return p.read_bytes() if p.exists() else None


def _validate_csv(df: pd.DataFrame) -> list[str]:
    errors = []
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
    if LABEL not in df.columns:
        errors.append(f"Missing label column: '{LABEL}'")
    if len(df) < 10:
        errors.append("Dataset must have at least 10 rows.")
    return errors


@app.route("/")
def index():
    global_ready = (MODEL_DIR / "global_model.bin").exists()
    submissions = len(SUBMISSION_STORE)
    return render_template("client_index.html", global_ready=global_ready, submissions=submissions)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("client_upload.html", error=None, preview=None)

    f = request.files.get("dataset")
    school_name = request.form.get("school_name", "").strip()

    if not f or not f.filename:
        return render_template("client_upload.html", error="No file selected.", preview=None)
    if not _allowed(f.filename):
        return render_template("client_upload.html", error="Only CSV files are accepted.", preview=None)
    if not school_name:
        return render_template("client_upload.html", error="Institution name is required.", preview=None)

    # Save upload
    uid = uuid.uuid4().hex[:8]
    save_path = UPLOAD_DIR / f"{uid}_{Path(f.filename).name}"
    f.save(save_path)

    try:
        df = pd.read_csv(save_path)
    except Exception as e:
        save_path.unlink(missing_ok=True)
        return render_template("client_upload.html", error=f"Could not parse CSV: {e}", preview=None)

    errors = _validate_csv(df)
    if errors:
        save_path.unlink(missing_ok=True)
        return render_template("client_upload.html", error=" | ".join(errors), preview=None)

    # Add school column if missing
    if "school" not in df.columns:
        df["school"] = school_name
        df.to_csv(save_path, index=False)

    session["upload_path"] = str(save_path)
    session["school_name"] = school_name
    session["n_rows"] = len(df)

    preview = {
        "rows": len(df),
        "at_risk": int(df[LABEL].sum()),
        "risk_pct": round(df[LABEL].mean() * 100, 1),
        "features": {f: round(float(df[f].mean()), 3) for f in FEATURES if f in df.columns},
        "school": school_name,
    }
    return render_template("client_upload.html", error=None, preview=preview)


@app.route("/train", methods=["POST"])
def train():
    upload_path = session.get("upload_path")
    school_name = session.get("school_name", "Unknown")

    if not upload_path or not Path(upload_path).exists():
        return redirect(url_for("upload"))

    global_params = _load_global_params()

    client = StudentRiskModel(max_iter=200, random_state=42)
    client.init_dataset(upload_path)
    trained_params = client.train(global_params)
    metrics = client.get_metrics(trained_params)
    predictions = client.predict_proba_test(trained_params)

    # Store result in session (base64-safe JSON)
    import base64
    session["trained_params_b64"] = base64.b64encode(trained_params).decode()
    session["local_metrics"] = metrics
    session["school_name"] = school_name

    top_risk = sorted(predictions, key=lambda x: x[1], reverse=True)[:10]
    risk_rows = [
        {
            "student_id": sid,
            "risk_score": round(score * 100, 1),
            "true_label": label,
            "predicted": int(score >= 0.5),
        }
        for sid, score, label in top_risk
    ]

    return render_template(
        "client_train.html",
        metrics=metrics,
        school_name=school_name,
        risk_rows=risk_rows,
        n_train=len(client.y_train),
        n_test=len(client.y_test),
        used_global=global_params is not None,
    )


@app.route("/submit", methods=["POST"])
def submit():
    import base64
    b64 = session.get("trained_params_b64")
    school_name = session.get("school_name", "Unknown")
    metrics = session.get("local_metrics", {})

    if not b64:
        return redirect(url_for("upload"))

    params_bytes = base64.b64decode(b64)

    # Simulate submitting to federation server
    SUBMISSION_STORE.append({
        "school": school_name,
        "metrics": metrics,
        "submitted_at": __import__("datetime").datetime.now().isoformat(),
    })

    # If we have ≥2 submissions, trigger a local FedAvg round and update global model
    agg_done = False
    if len(SUBMISSION_STORE) >= 2:
        # Collect all params submitted this session (simplified: just use current)
        all_params = [base64.b64decode(b64)]  # real system would collect all clients
        agg_client = StudentRiskModel()
        agg_client.init_dataset(session["upload_path"])
        agg = agg_client.aggregate(all_params)
        MODEL_DIR.mkdir(exist_ok=True)
        (MODEL_DIR / "global_model.bin").write_bytes(agg)
        agg_done = True

    return render_template(
        "client_submit.html",
        school_name=school_name,
        metrics=metrics,
        total_submissions=len(SUBMISSION_STORE),
        agg_done=agg_done,
    )


@app.route("/api/submissions")
def api_submissions():
    return jsonify(SUBMISSION_STORE)


@app.route("/api/validate", methods=["POST"])
def api_validate():
    """Quick CSV validation endpoint (AJAX)."""
    f = request.files.get("file")
    if not f:
        return jsonify({"ok": False, "error": "No file"})
    try:
        df = pd.read_csv(f)
        errors = _validate_csv(df)
        return jsonify({
            "ok": len(errors) == 0,
            "errors": errors,
            "rows": len(df),
            "columns": list(df.columns),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


if __name__ == "__main__":
    print("\n  EquiLearn Client Portal → http://localhost:5051\n")
    app.run(debug=True, port=5051)
