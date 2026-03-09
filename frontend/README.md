# AgriVision Frontend (Next.js)

## Run locally

```bash
npm install
cp .env.local.example .env.local
npm run dev
```

UI URL: `http://localhost:3000`

Required env:

```bash
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:5001/api
```

## Commands

```bash
npm run dev
npm run build
npm run start
npm run lint
npm run test
```

## Cloud Run

- Dockerfile included in this directory
- Deployment scripts live in `../deploy/cloudrun/`
