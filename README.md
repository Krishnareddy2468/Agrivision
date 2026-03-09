# AgriVision (Next.js + Flask API)

AgriVision provides:

- Plant disease prediction from images
- Coconut counting from images/videos
- Agriculture chat assistant
- Weather-based field advisory
- Analytics dashboard backed by backend prediction events

Project layout:

- `frontend/`: Next.js frontend (App Router)
- `backend/`: Flask API (app factory + blueprints)
- `deploy/cloudrun/`: Google Cloud Run deployment scripts/config

## 1) Backend (Local)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Backend URL: `http://127.0.0.1:5001`

### Backend API endpoints

- `GET /api/health`
- `POST /api/predict` (form-data key: `image`)
- `POST /api/predict-media` (form-data key: `file`)
- `GET /api/model-status?load=true`
- `POST /api/chat` (JSON: `{ "message": "..." }`)
- `GET /api/weather?city=Vijayawada`
- `GET /api/analytics/summary`

## 2) Frontend (Local)

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Frontend URL: `http://localhost:3000`

Default frontend API target is `http://127.0.0.1:5001/api`.

## 3) Tests & Quality

Backend tests:

```bash
cd backend
source .venv/bin/activate
python -m unittest discover -s tests -v
```

Frontend tests:

```bash
cd frontend
npm run test
npm run lint
```

## 4) Environment Variables

### `backend/.env`

- `FLASK_DEBUG`
- `API_PREFIX` (default `/api`)
- `CORS_ORIGINS`
- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `OPENWEATHER_API_KEY`
- `PLANT_MODEL_PATH`
- `MEDIA_MODEL_PATH`
- `PLANT_MODEL_BLOB` (GCS object path)
- `MEDIA_MODEL_BLOB` (GCS object path)
- `PLANT_MIN_CONFIDENCE` (default `35`, marks low-confidence outputs as uncertain)
- `MODEL_GCS_BUCKET` (optional; if set, backend can download model files on demand)

### `frontend/.env.local`

- `NEXT_PUBLIC_API_BASE_URL`

## 5) Deploy to Google Cloud Run

Prerequisites:

- `gcloud` CLI installed and authenticated
- Artifact Registry repo created (example: `agrivision`)
- Cloud Run API enabled

Deploy backend:

```bash
PROJECT_ID="your-gcp-project" \
REGION="us-central1" \
SERVICE_NAME="agrivision-backend" \
REPO_NAME="agrivision" \
MODEL_GCS_BUCKET="your-model-bucket" \
GEMINI_API_KEY="your-gemini-key" \
OPENWEATHER_API_KEY="your-openweather-key" \
./deploy/cloudrun/deploy_backend.sh
```

Deploy frontend (use backend Cloud Run URL + `/api`):

```bash
PROJECT_ID="your-gcp-project" \
REGION="us-central1" \
SERVICE_NAME="agrivision-frontend" \
REPO_NAME="agrivision" \
BACKEND_API_URL="https://YOUR_BACKEND_URL.a.run.app/api" \
./deploy/cloudrun/deploy_frontend.sh
```

## Notes

- Model files are ignored by git and expected locally (`backend/models`) or in GCS for Cloud Run.
- For production, prefer storing API keys in Secret Manager and wiring them to Cloud Run.
