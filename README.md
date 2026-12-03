# Work Description AI Service

FastAPI service and compact web UI for generating and refining **Nature of Work** and **Scope of Work** using `nvidia/nemotron-3.5-lightning-30b-a3b`.

## Features

- **Minimal Inputs:** Provide `department`, `role`, and optional `experience` / `content`.
- **Single or Both Fields:** Choose `both`, `nature_of_work`, or `scope_of_work` without modifying the unselected field.
- **Five AI Actions:** `generate`, `regenerate`, `elaborate`, `improve`, and `custom_instructions`.
- **Clean Swagger Docs:** Interactive `action` and `target_field` dropdowns at `/docs`.
- **CORS Enabled:** Configurable via `CORS_ALLOWED_ORIGINS`.

## Local Setup & Run

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8033
```

Or run directly (`APP_PORT=8033` from `.env`):

```bash
python -m app.main
```

Open `http://127.0.0.1:8033/` for the compact UI or `http://127.0.0.1:8033/docs` for Swagger.

## Example Request (`POST /api/v1/work-descriptions`)

```json
{
  "action": "generate",
  "target_field": "both",
  "job_details": {
    "department": "Software",
    "role": ".NET Developer"
  }
}
```

## Deploy to Vercel

This project includes [vercel.json](vercel.json), [.vercelignore](.vercelignore), and [api/index.py](api/index.py) for serverless FastAPI deployment on Vercel.

### Option 1: Deploy via GitHub + Vercel Dashboard

1. Push this repository to GitHub (`.env` is excluded by `.gitignore`).
2. In Vercel, click **Add New Project** and import your repository.
3. Keep the default root directory and add these **Environment Variables** in **Project Settings → Environment Variables**:
   - `NVIDIA_API_KEY` = your NVIDIA NIM API key
   - `NVIDIA_MODEL_NAME` = `nvidia/nemotron-3.5-lightning-30b-a3b`
   - `NVIDIA_API_BASE_URL` = `https://integrate.api.nvidia.com/v1`
   - `NVIDIA_ENABLE_THINKING` = `false`
   - `CORS_ALLOWED_ORIGINS` = `*` (or your frontend domain)
4. Click **Deploy**. Once deployed, visit:
   - `https://<your-app>.vercel.app/` (UI)
   - `https://<your-app>.vercel.app/docs` (Swagger)
   - `https://<your-app>.vercel.app/health` (Health check)

### Option 2: Deploy via Vercel CLI

```bash
npm i -g vercel
vercel login
vercel env add NVIDIA_API_KEY
vercel --prod
```

## Unit Tests

```bash
python -m pytest -v
```
