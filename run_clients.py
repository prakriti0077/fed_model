from __future__ import annotations

from pathlib import Path

import requests

from src.client import IoTClient, IoTClientConfig
from src.data_utils import collect_all_texts


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SERVER_URL = "http://127.0.0.1:5000"
ROUNDS = 3


def build_global_vocabulary() -> list[str]:
    return collect_all_texts([DATA_DIR / "client_1.csv", DATA_DIR / "client_2.csv"])


def main():
    vocabulary_texts = build_global_vocabulary()

    clients = [
        IoTClient(
            IoTClientConfig(
                client_id="client_1",
                dataset_path=str(DATA_DIR / "client_1.csv"),
                server_url=SERVER_URL,
            ),
            vocabulary_texts,
        ),
        IoTClient(
            IoTClientConfig(
                client_id="client_2",
                dataset_path=str(DATA_DIR / "client_2.csv"),
                server_url=SERVER_URL,
            ),
            vocabulary_texts,
        ),
    ]

    for client in clients:
        client.bootstrap()

    for round_number in range(1, ROUNDS + 1):
        print(f"\nRound {round_number}")
        aggregated_response = None

        for client in clients:
            response = client.train_one_round(round_number)
            if response["status"] == "aggregated":
                aggregated_response = response
            print(f"{client.config.client_id}: {response['status']}")

        if not aggregated_response:
            raise RuntimeError("Aggregation did not complete for the round.")

        for client in clients:
            client.apply_global_weights(aggregated_response["global_weights"])
            metrics = client.evaluate_global()
            print(
                f"{client.config.client_id} global accuracy={metrics['accuracy']:.3f} "
                f"f1={metrics['f1']:.3f}"
            )

    sample_prediction = requests.post(
        f"{SERVER_URL}/predict",
        json={"text": "A viral message claims all banks are closing forever tomorrow."},
        timeout=30,
    )
    sample_prediction.raise_for_status()
    print("\nSample server prediction:")
    print(sample_prediction.json())


if __name__ == "__main__":
    main()
