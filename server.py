from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request

from src.data_utils import collect_all_texts
from src.model_utils import FederatedRumorModel, average_weights


app = Flask(__name__)

EXPECTED_CLIENTS = 2
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)
GLOBAL_MODEL_PATH = ARTIFACTS_DIR / "global_model.json"
ROUND_HISTORY_PATH = ARTIFACTS_DIR / "round_history.json"

server_model = FederatedRumorModel()
server_model.fit_vectorizer(
    collect_all_texts([DATA_DIR / "client_1.csv", DATA_DIR / "client_2.csv"])
)

state = {
    "current_round": 1,
    "received_updates": [],
    "global_weights": None,
    "round_history": [],
}


def persist_state() -> None:
    GLOBAL_MODEL_PATH.write_text(
        json.dumps(
            {
                "round": state["current_round"],
                "global_weights": state["global_weights"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ROUND_HISTORY_PATH.write_text(
        json.dumps(state["round_history"], indent=2),
        encoding="utf-8",
    )


@app.get("/health")
def health():
    return jsonify(
        {
            "ok": True,
            "expected_clients": EXPECTED_CLIENTS,
            "model_ready": state["global_weights"] is not None,
        }
    )


@app.get("/global-model")
def global_model():
    return jsonify(
        {
            "round": state["current_round"],
            "global_weights": state["global_weights"],
        }
    )


@app.get("/history")
def history():
    return jsonify(
        {
            "rounds_completed": len(state["round_history"]),
            "history": state["round_history"],
        }
    )


@app.post("/predict")
def predict():
    payload = request.get_json(force=True)
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"message": "text is required"}), 400
    if state["global_weights"] is None:
        return jsonify({"message": "Global model is not trained yet"}), 409

    prediction = server_model.predict_one(text)
    return jsonify(
        {
            "label": prediction.label,
            "label_name": "fake" if prediction.label == 1 else "real",
            "confidence": prediction.confidence,
            "fake_probability": prediction.fake_probability,
        }
    )


@app.post("/submit-update")
def submit_update():
    payload = request.get_json(force=True)
    state["received_updates"].append(payload)

    if len(state["received_updates"]) < EXPECTED_CLIENTS:
        return jsonify(
            {
                "status": "waiting",
                "round": state["current_round"],
                "received": len(state["received_updates"]),
                "expected": EXPECTED_CLIENTS,
            }
        )

    global_weights = average_weights(state["received_updates"])
    round_summary = {
        "round": state["current_round"],
        "clients": [
            {
                "client_id": update["client_id"],
                "num_samples": update["num_samples"],
                "metrics": update["metrics"],
            }
            for update in state["received_updates"]
        ],
    }

    state["global_weights"] = global_weights
    server_model.set_weights(global_weights)
    state["round_history"].append(round_summary)
    state["received_updates"] = []
    state["current_round"] += 1
    persist_state()

    return jsonify(
        {
            "status": "aggregated",
            "round_completed": round_summary["round"],
            "global_weights": global_weights,
            "history": state["round_history"],
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
