# AgriVision Flask API

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

## Structure

- `agri_api/__init__.py`: Flask app factory
- `agri_api/routes/*`: API route blueprints
- `agri_api/services/*`: model/chat/weather service logic
- `run.py`: entrypoint

## API prefix

All routes are mounted under `API_PREFIX` (default: `/api`).
