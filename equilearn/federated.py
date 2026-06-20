"""Local federated learning simulation for EquiLearn.

Simulates the full FL workflow (without needing a running Flock chain):
  1. Each school client trains a local model on its CSV.
  2. The server aggregates (FedAvg) model parameters.
  3. Aggregated global model is redistributed.
  4. Repeat for N rounds.
"""

from __future__ import annotations

import json
from pathlib import Path

from .model import StudentRiskModel, FEATURES, _deserialize


def run_federation(
    data_dir: str = "data",
    model_dir: str = "models",
    rounds: int = 3,
) -> dict:
    data_path = Path(data_dir)
    model_path = Path(model_dir)
    model_path.mkdir(exist_ok=True)

    csv_files = sorted(data_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{data_dir}'. Run generate_data.py first.")

    print(f"\n[FL] Starting EquiLearn Federation — {len(csv_files)} schools, {rounds} rounds\n")

    # Initialize one model instance per school (client)
    clients: list[StudentRiskModel] = []
    for csv in csv_files:
        client = StudentRiskModel(max_iter=200, random_state=42)
        client.init_dataset(str(csv))
        clients.append(client)
        print(f"  [client] Loaded {client.school_name}: "
              f"{len(client.y_train)} train / {len(client.y_test)} test samples")

    global_params = None
    round_history = []

    for round_num in range(1, rounds + 1):
        print(f"\n{'─'*50}")
        print(f"  Round {round_num}/{rounds}")
        print(f"{'─'*50}")

        # Local training
        local_params_list: list[bytes] = []
        local_metrics: list[dict] = []

        for client in clients:
            trained = client.train(global_params)
            metrics = client.get_metrics(trained)
            local_params_list.append(trained)
            local_metrics.append({
                "school": client.school_name,
                **metrics,
            })
            print(f"  [{client.school_name}] acc={metrics['accuracy']:.4f}  "
                  f"f1={metrics['f1']:.4f}  risk_rate={metrics['risk_rate']:.2%}")

        # Aggregation (FedAvg) — use first client's aggregate method
        global_params = clients[0].aggregate(local_params_list)

        # Evaluate global model on each client's test set
        global_metrics: list[dict] = []
        for client in clients:
            gm = client.get_metrics(global_params)
            global_metrics.append({"school": client.school_name, **gm})

        avg_global_acc = sum(m["accuracy"] for m in global_metrics) / len(global_metrics)
        avg_global_f1 = sum(m["f1"] for m in global_metrics) / len(global_metrics)
        print(f"\n  [global] avg_acc={avg_global_acc:.4f}  avg_f1={avg_global_f1:.4f}")

        round_history.append({
            "round": round_num,
            "local_metrics": local_metrics,
            "global_metrics": global_metrics,
        })

    # Save global model parameters
    global_model_path = model_path / "global_model.bin"
    global_model_path.write_bytes(global_params)

    # Save round history as JSON for dashboard
    history_path = model_path / "fl_history.json"
    history_path.write_text(json.dumps(round_history, indent=2))

    # Save per-school local params (last round) for dashboard
    for client, params in zip(clients, local_params_list):
        slug = client.school_name.lower().replace(" ", "_")
        (model_path / f"{slug}_local.bin").write_bytes(params)

    # Save student-level risk scores for dashboard
    risk_scores: list[dict] = []
    for client in clients:
        predictions = client.predict_proba_test(global_params)
        for sid, score, label in predictions:
            risk_scores.append({
                "student_id": sid,
                "school": client.school_name,
                "risk_score": round(score, 4),
                "true_label": label,
                "predicted_label": int(score >= 0.5),
            })
    risk_path = model_path / "risk_scores.json"
    risk_path.write_text(json.dumps(risk_scores, indent=2))

    print(f"\n[FL] Federation complete!")
    print(f"  Global model  → {global_model_path}")
    print(f"  Round history → {history_path}")
    print(f"  Risk scores   → {risk_path}\n")

    return {
        "rounds": round_history,
        "global_model_path": str(global_model_path),
    }


if __name__ == "__main__":
    run_federation()
