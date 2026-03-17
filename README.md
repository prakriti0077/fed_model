# Federated Learning With 2 IoT Clients and Flask Server

This project simulates two IoT clients that train local fake-rumor detection models and send weights to a Flask aggregation server.

## Architecture

- `client_1` and `client_2` each train on private local CSV data.
- The Flask server accepts local weights and performs weighted averaging.
- The server returns a global model to the clients for the next round.
- The server exposes a prediction API backed by the latest aggregated model.

## Files

- `requirements.txt`
- `server.py`
- `run_clients.py`
- `src/data_utils.py`
- `src/model_utils.py`
- `src/client.py`
- `data/client_1.csv`
- `data/client_2.csv`
- `artifacts/global_model.json`
- `artifacts/round_history.json`

## Dataset Format

```csv
text,label
"This rumor is false",1
"This official update is true",0
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Start the Flask server:

```bash
python server.py
```

Run the two IoT clients in another terminal:

```bash
python run_clients.py
```

The server prints the aggregated round state and the clients print local and global metrics.

## APIs

- `GET /health`
- `GET /global-model`
- `GET /history`
- `POST /submit-update`
- `POST /predict`

Prediction request:

```json
{
  "text": "A viral message says the election has been cancelled."
}
```

Prediction response:

```json
{
  "label": 1,
  "label_name": "fake",
  "confidence": 0.87,
  "fake_probability": 0.87
}
```

## Notes

- The aggregation rule is weighted averaging by each client's local sample count.
- The global weights and round history are persisted into `artifacts/`.
- Runtime verification still requires a local Python environment with the listed dependencies installed.
