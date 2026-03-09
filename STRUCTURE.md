# Project Structure

## Runtime apps

- `backend/` Flask API
- `frontend/` Next.js app

## Environment files

- `backend/.env` local secrets/config (not committed)
- `backend/.env.example` backend template (committed)
- `frontend/.env.local` local frontend config (not committed)
- `frontend/.env.local.example` frontend template (committed)

## Large local assets

- `backend/models/` inference model files used by Flask
- `models/` optional training/export artifacts kept local

## Optional research notebooks

- `notebooks/`
