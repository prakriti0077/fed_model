from __future__ import annotations

import math
import re
from dataclasses import dataclass


TOKEN_PATTERN = re.compile(r"[a-z0-9']+")


@dataclass
class Metrics:
    accuracy: float
    f1: float
    samples: int


@dataclass
class Prediction:
    label: int
    confidence: float
    fake_probability: float


class FederatedRumorModel:
    def __init__(self, max_features: int = 3000, learning_rate: float = 0.2):
        self.max_features = max_features
        self.learning_rate = learning_rate
        self.vocabulary: dict[str, int] = {}
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.vectorizer_ready = False
        self.model_ready = False

    def fit_vectorizer(self, texts: list[str]) -> None:
        token_counts: dict[str, int] = {}
        for text in texts:
            for token in self.tokenize(text):
                token_counts[token] = token_counts.get(token, 0) + 1

        sorted_tokens = sorted(
            token_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[: self.max_features]
        self.vocabulary = {token: index for index, (token, _) in enumerate(sorted_tokens)}
        self.weights = [0.0 for _ in range(len(self.vocabulary))]
        self.bias = 0.0
        self.vectorizer_ready = True

    def tokenize(self, text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text.lower())

    def vectorize(self, text: str) -> dict[int, float]:
        features: dict[int, float] = {}
        for token in self.tokenize(text):
            index = self.vocabulary.get(token)
            if index is None:
                continue
            features[index] = features.get(index, 0.0) + 1.0
        return features

    def sigmoid(self, value: float) -> float:
        if value >= 0:
            exponent = math.exp(-value)
            return 1.0 / (1.0 + exponent)
        exponent = math.exp(value)
        return exponent / (1.0 + exponent)

    def predict_probability(self, text: str) -> float:
        score = self.bias
        for index, value in self.vectorize(text).items():
            score += self.weights[index] * value
        return self.sigmoid(score)

    def local_train(self, texts: list[str], labels: list[int], epochs: int = 3) -> None:
        for _ in range(epochs):
            for text, label in zip(texts, labels):
                prediction = self.predict_probability(text)
                error = float(label) - prediction
                features = self.vectorize(text)
                for index, value in features.items():
                    self.weights[index] += self.learning_rate * error * value
                self.bias += self.learning_rate * error
        self.model_ready = True

    def evaluate(self, texts: list[str], labels: list[int]) -> Metrics:
        predictions = [1 if self.predict_probability(text) >= 0.5 else 0 for text in texts]
        correct = sum(1 for actual, pred in zip(labels, predictions) if actual == pred)

        true_positive = sum(
            1 for actual, pred in zip(labels, predictions) if actual == 1 and pred == 1
        )
        false_positive = sum(
            1 for actual, pred in zip(labels, predictions) if actual == 0 and pred == 1
        )
        false_negative = sum(
            1 for actual, pred in zip(labels, predictions) if actual == 1 and pred == 0
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive)
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative)
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        return Metrics(
            accuracy=correct / len(labels) if labels else 0.0,
            f1=f1,
            samples=len(labels),
        )

    def predict_one(self, text: str) -> Prediction:
        fake_probability = self.predict_probability(text)
        predicted_label = 1 if fake_probability >= 0.5 else 0
        confidence = fake_probability if predicted_label == 1 else 1.0 - fake_probability
        return Prediction(
            label=predicted_label,
            confidence=confidence,
            fake_probability=fake_probability,
        )

    def get_weights(self) -> dict[str, object]:
        return {
            "weights": self.weights[:],
            "bias": self.bias,
            "vocabulary": self.vocabulary,
        }

    def set_weights(self, payload: dict[str, object]) -> None:
        incoming_vocab = {
            str(token): int(index) for token, index in dict(payload["vocabulary"]).items()
        }
        if self.vocabulary and self.vocabulary != incoming_vocab:
            raise ValueError("Incoming vocabulary does not match the local vocabulary")
        self.vocabulary = incoming_vocab
        self.weights = [float(value) for value in list(payload["weights"])]
        self.bias = float(payload["bias"])
        self.vectorizer_ready = True
        self.model_ready = True


def average_weights(client_updates: list[dict]) -> dict[str, object]:
    total_samples = sum(int(update["num_samples"]) for update in client_updates)
    if total_samples <= 0:
        raise ValueError("total_samples must be positive")

    first_weights = client_updates[0]["weights"]
    aggregated_weights = [0.0 for _ in list(first_weights["weights"])]
    aggregated_bias = 0.0

    for update in client_updates:
        sample_weight = int(update["num_samples"]) / total_samples
        local_weights = [float(value) for value in list(update["weights"]["weights"])]
        local_bias = float(update["weights"]["bias"])
        aggregated_weights = [
            current + sample_weight * local
            for current, local in zip(aggregated_weights, local_weights)
        ]
        aggregated_bias += sample_weight * local_bias

    return {
        "weights": aggregated_weights,
        "bias": aggregated_bias,
        "vocabulary": first_weights["vocabulary"],
    }
