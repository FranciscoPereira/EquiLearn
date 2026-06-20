"""EquiLearn Flask Dashboard."""
from __future__ import annotations

import json
import random
from pathlib import Path

from flask import Flask, render_template, jsonify

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__, template_folder="templates")


def _load_json(name: str) -> dict | list | None:
    path = MODEL_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _intervention(risk_score: float) -> str:
    if risk_score >= 0.75:
        return "Parent meeting + tutoring"
    elif risk_score >= 0.55:
        return "Tutoring + advisor check-in"
    elif risk_score >= 0.40:
        return "Increased engagement prompts"
    else:
        return "Monitor — no action needed"


def _risk_level(risk_score: float) -> str:
    if risk_score >= 0.75:
        return "Critical"
    elif risk_score >= 0.55:
        return "High"
    elif risk_score >= 0.40:
        return "Medium"
    else:
        return "Low"


@app.route("/")
def index():
    risk_scores = _load_json("risk_scores.json")
    fl_history = _load_json("fl_history.json")

    if risk_scores is None:
        return render_template("not_ready.html")

    # One random student per school for the summary cards
    from collections import defaultdict
    by_school: dict[str, list] = defaultdict(list)
    for s in risk_scores:
        by_school[s["school"]].append(s)

    sampled = []
    for school, students in by_school.items():
        pick = random.choice(students)
        sampled.append({
            "student_id": pick["student_id"],
            "school": school,
            "risk_score": pick["risk_score"],
            "risk_level": _risk_level(pick["risk_score"]),
            "intervention": _intervention(pick["risk_score"]),
        })

    # Summary stats
    total = len(risk_scores)
    at_risk = sum(1 for s in risk_scores if s["predicted_label"] == 1)

    # Latest global metrics
    last_round = fl_history[-1] if fl_history else None
    avg_f1 = None
    if last_round:
        gm = last_round["global_metrics"]
        avg_f1 = round(sum(m["f1"] for m in gm) / len(gm), 4)

    return render_template(
        "index.html",
        sampled=sampled,
        total=total,
        at_risk=at_risk,
        avg_f1=avg_f1,
        n_schools=len(by_school),
        n_rounds=len(fl_history) if fl_history else 0,
    )


@app.route("/dashboard")
def dashboard():
    risk_scores = _load_json("risk_scores.json")
    fl_history = _load_json("fl_history.json")

    if risk_scores is None or fl_history is None:
        return render_template("not_ready.html")

    # --- Panel 1: bar chart data (local vs global risk rate per school) ---
    last_round = fl_history[-1]
    local_risk = {m["school"]: round(m["risk_rate"] * 100, 1) for m in last_round["local_metrics"]}
    global_risk = {m["school"]: round(m["risk_rate"] * 100, 1) for m in last_round["global_metrics"]}
    schools = list(local_risk.keys())

    chart_data = {
        "labels": schools,
        "local": [local_risk[s] for s in schools],
        "global": [global_risk[s] for s in schools],
    }

    # --- Panel 2: intervention table (top 20 highest risk) ---
    top_students = sorted(risk_scores, key=lambda s: s["risk_score"], reverse=True)[:20]
    intervention_rows = [
        {
            "student_id": s["student_id"],
            "school": s["school"],
            "risk_score": f"{s['risk_score']:.2%}",
            "risk_level": _risk_level(s["risk_score"]),
            "action": _intervention(s["risk_score"]),
        }
        for s in top_students
    ]

    # --- Panel 3: model performance (local vs global, last round) ---
    perf_local = [
        {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in m.items()}
        for m in last_round["local_metrics"]
    ]
    perf_global = [
        {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in m.items()}
        for m in last_round["global_metrics"]
    ]

    # F1 over rounds for line chart
    rounds_chart = {
        "rounds": [r["round"] for r in fl_history],
        "avg_local_f1": [
            round(sum(m["f1"] for m in r["local_metrics"]) / len(r["local_metrics"]), 4)
            for r in fl_history
        ],
        "avg_global_f1": [
            round(sum(m["f1"] for m in r["global_metrics"]) / len(r["global_metrics"]), 4)
            for r in fl_history
        ],
    }

    return render_template(
        "dashboard.html",
        chart_data=json.dumps(chart_data),
        intervention_rows=intervention_rows,
        perf_local=perf_local,
        perf_global=perf_global,
        rounds_chart=json.dumps(rounds_chart),
        n_rounds=len(fl_history),
    )


@app.route("/privacy")
def privacy():
    return render_template("privacy.html")


@app.route("/api/risk_scores")
def api_risk_scores():
    data = _load_json("risk_scores.json")
    return jsonify(data or [])


@app.route("/api/fl_history")
def api_fl_history():
    data = _load_json("fl_history.json")
    return jsonify(data or [])


if __name__ == "__main__":
    app.run(debug=True, port=5050)
