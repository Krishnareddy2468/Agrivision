# AgriVision (Next.js + Flask API)

This project is now structured as:

- `frontend/`: Next.js frontend (App Router)
- `backend/`: Modular Flask API (app factory + blueprints)

## 1) Backend setup (Flask API)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Backend runs at: `http://127.0.0.1:5000`

Available endpoints:

- `GET /api/health`
- `POST /api/predict` (form-data key: `image`)
- `POST /api/predict-media` (form-data key: `file`)
- `POST /api/chat` (JSON body: `{ "message": "..." }`)
- `GET /api/weather?city=Vijayawada`

## 2) Frontend setup (Next.js)

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Frontend runs at: `http://localhost:3000`

Set `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local` if your Flask API is not running on `http://127.0.0.1:5000/api`.

## Notes

- Update model paths in `backend/.env`:
  - `PLANT_MODEL_PATH`
  - `MEDIA_MODEL_PATH`
- Add API keys in `backend/.env`:
  - `GEMINI_API_KEY`
  - `OPENWEATHER_API_KEY`
