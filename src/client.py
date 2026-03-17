from __future__ import annotations

from dataclasses import dataclass

import requests

from .data_utils import load_dataset, split_dataset
from .model_utils import FederatedRumorModel


@dataclass
class IoTClientConfig:
    client_id: str
    dataset_path: str
    server_url: str
    local_epochs: int = 3


class IoTClient:
    def __init__(self, config: IoTClientConfig, global_vocabulary_texts: list[str]):
        self.config = config
        self.model = FederatedRumorModel()
        self.model.fit_vectorizer(global_vocabulary_texts)

        frame = load_dataset(config.dataset_path)
        train_texts, train_labels, test_texts, test_labels = split_dataset(frame)
        self.train_texts = train_texts
        self.train_labels = train_labels
        self.test_texts = test_texts
        self.test_labels = test_labels

    def bootstrap(self) -> None:
        self.model.local_train(self.train_texts, self.train_labels, epochs=1)

    def train_one_round(self, round_number: int) -> dict:
        self.model.local_train(
            self.train_texts,
            self.train_labels,
            epochs=self.config.local_epochs,
        )
        metrics = self.model.evaluate(self.test_texts, self.test_labels)
        payload = {
            "client_id": self.config.client_id,
            "round": round_number,
            "num_samples": len(self.train_labels),
            "metrics": {
                "accuracy": metrics.accuracy,
                "f1": metrics.f1,
                "samples": metrics.samples,
            },
            "weights": self.model.get_weights(),
        }
        response = requests.post(
            f"{self.config.server_url}/submit-update",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def apply_global_weights(self, weights: dict[str, list]) -> None:
        self.model.set_weights(weights)

    def evaluate_global(self) -> dict[str, float]:
        metrics = self.model.evaluate(self.test_texts, self.test_labels)
        return {
            "accuracy": metrics.accuracy,
            "f1": metrics.f1,
            "samples": metrics.samples,
        }
