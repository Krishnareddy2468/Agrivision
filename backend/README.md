# AgriVision Flask API

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Default backend URL: `http://127.0.0.1:5001`

## Structure

- `agri_api/__init__.py`: Flask app factory
- `agri_api/routes/*`: API route blueprints
- `agri_api/services/*`: model/chat/weather/analytics logic
- `run.py`: local entrypoint

## API prefix

All routes are mounted under `API_PREFIX` (default: `/api`).

## Core endpoints

- `GET /api/health`
- `POST /api/predict`
- `POST /api/predict-media`
- `GET /api/model-status?load=true`
- `POST /api/chat`
- `GET /api/weather?city=...`
- `GET /api/analytics/summary`

## Tests

```bash
python -m unittest discover -s tests -v
```

## Cloud Run

A Dockerfile is included in this directory and deployment scripts live in `../deploy/cloudrun/`.
