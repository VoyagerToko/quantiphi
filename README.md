# Employee Intelligence Backend

Minimal FastAPI backend with a built-in dashboard UI for employee analytics and reasoning-heavy summaries.

## Setup

1. Copy `.env.example` to `.env` and point `EMPLOYEE_DATASET_PATH` at the dataset.
2. Install dependencies.
3. Run `uvicorn app.main:app --reload`.

## Endpoints

- `GET /`
- `GET /health`
- `GET /insights`
- `GET /insights/{section}`

## UI

Open `/` in the browser to load the dashboard. It shows text-based narrative panels, metric cards, and visual section summaries instead of raw JSON.
