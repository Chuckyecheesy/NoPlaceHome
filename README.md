# NoPlaceForHome (GTA)

A **decision-support dashboard** for Greater Toronto Area shelter capacity. It maps **regional shelter risk** using City of Toronto open data, compares **current observed risk** with **forecast risk** (from batch ML outputs), and includes an optional **“Ask Shelter Risk Agent”** panel that answers questions via a deployed IBM watsonx agent proxied through a small local server.

The UI is static HTML, CSS, and JavaScript (Leaflet map). A Python HTTP server serves those files and exposes `POST /ask-agent` for the chat feature.

---

## What it does

- **Map** — GTA regions (Toronto, Mississauga, Etobicoke, Scarborough, North York, Vaughan) with markers colored by risk level. Red markers correspond to **current** risk; yellow markers to **forecast** risk when that view is selected.
- **Regional risk summary** — Side panel lists regions with metrics derived from daily shelter overnight occupancy (pressure on capacity, offline rooms, funding mismatch) and a composite **risk score**:
  - `risk_score = 0.40 × pressure + 0.35 × offline_pct + 0.25 × funding_mismatch` (each normalized to 0–1 where applicable).
- **Current vs forecast** — Toggle between **Current Data** and **Forecast**; the app loads precomputed JSON under the project root (see [Updating dashboard data](#updating-dashboard-data)).
- **Methodology** — In-app modal summarizes how risk is computed and how regions are chosen (latest day per shelter, 7-day trailing mean, etc.).
- **Ask Shelter Risk Agent** — Sends questions to IBM watsonx through `agent_server.py`. Requires API credentials and a deployment ID (see [Configuration](#configuration)).

Data are **extracted from City of Toronto open data** (Daily shelter overnight occupancy). The dashboard is for **planning context only** — verify with shelter operators before operational use.

---

## Prerequisites

- **Python 3.10+** (3.11+ recommended) with `pip`.
- **Google Geocoding API key** (optional but recommended) — set in `.env` as `GOOGLE_GEOCODE_API_KEY` and/or embed in `index.html` via the `google-geocode-api-key` meta tag so addresses can be placed on the map when coordinates are not fixed fallbacks.

---

## Quick start (run the dashboard)

1. **Clone or open this repository** and create a virtual environment if you like:

   ```bash
   cd /path/to/homeless
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment** — Create a `.env` file with the variables in [Configuration](#configuration) if you use geocoding or Ask Agent. Ensure JSON data files listed below exist in the project directory (they are usually committed or regenerated; see [Updating dashboard data](#updating-dashboard-data)).

4. **Start the app server:**

   ```bash
   python3 agent_server.py
   ```

5. **Open in a browser:** [http://127.0.0.1:8000](http://127.0.0.1:8000)

The server binds to **127.0.0.1** only. Change the port with the `PORT` environment variable (default `8000`).

### Static files only (no Ask Agent)

If you only need the map and risk panels and do not need chat:

```bash
cd /path/to/homeless
python3 -m http.server 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The **Ask Agent** button will fail because there is no `/ask-agent` backend.

---

## Configuration

Create a `.env` file in the project root (`python-dotenv` loads it when you run `agent_server.py` and other scripts).

| Variable | Used by | Purpose |
|----------|---------|---------|
| `PORT` | `agent_server.py` | HTTP port (default `8000`). |
| `WATSONX_API_KEY` or `WATSONX_APIKEY` | `agent_server.py` | IBM Cloud API key for watsonx agent calls. |
| `WATSONX_URL` | `agent_server.py` | Regional ML endpoint base URL (default `https://us-south.ml.cloud.ibm.com`). |
| `WATSONX_AGENT_DEPLOYMENT_ID` or `WATSONX_DEPLOYMENT_ID` | `agent_server.py` | Deployed agent ID for `/ask-agent`. |
| `WATSONX_VERSION` | `agent_server.py` | API version date string (default `2024-10-01`). |
| `GOOGLE_GEOCODE_API_KEY` | Browser / optional meta tag | Geocode shelter addresses for map pins (optional). |
| `DATA_PATH` | `train.py` | Path to the City of Toronto CSV (see default in `train.py`). |
| `REGION_JSON_PATH`, `REGION_EXPLAINED_PATH` | `explain_regions.py` | Override input/output paths for NL explanations. |

For **generating natural-language region explanations** (not required just to view the map), `explain_regions.py` can use IBM watsonx or a Featherless OpenAI-compatible API; see comments at the top of `explain_regions.py` and your `.env` for model/project variables used there.

**Security:** Do not commit real API keys. Add `.env` to `.gitignore` if it is not already ignored.

---

## Updating dashboard data

The frontend reads JSON files from the project root:

| File | Role |
|------|------|
| `highest_risk_regions_explained.json` | Preferred source for **current** regional summaries with explanations. |
| `highest_risk_regions.json` | Fallback if the explained file is missing or fails to load. |
| `future_highest_risk_regions_explained.json` | Preferred **forecast** summaries with explanations. |
| `future_highest_risk_regions.json` | Fallback for forecast. |

Typical offline workflow:

1. Place the Toronto **Daily shelter overnight occupancy** CSV where `DATA_PATH` points (default filename is set in `train.py`).
2. Run **`train.py`** to refresh **`highest_risk_regions.json`** (and model artifacts as implemented in that script).
3. Run **`explain_regions.py`** to produce **`highest_risk_regions_explained.json`** (optional; uses LLM APIs per script docs).
4. For forecast regions, run **`generate_future_regions.py`** against your SageMaker batch outputs to refresh **`future_highest_risk_regions.json`**, then run `explain_regions.py` with `REGION_JSON_PATH` / `REGION_EXPLAINED_PATH` pointing at the future files to refresh **`future_highest_risk_regions_explained.json`**.

Optional forecasting extras (Prophet, etc.): `pip install -r requirements-forecast.txt`.

---

## Project layout (high level)

| Path | Description |
|------|-------------|
| `index.html`, `main.js`, `style.css` | Dashboard UI |
| `agent_server.py` | Local HTTP server + `/ask-agent` proxy to watsonx |
| `train.py` | Training / regional aggregation → `highest_risk_regions.json` |
| `explain_regions.py` | NL explanations for region JSON |
| `generate_future_regions.py` | Builds forecast region JSON from batch outputs |

---

## License / data attribution

Shelter occupancy metrics come from **City of Toronto** open data. Use of this repository does not replace official guidance from municipalities or shelter operators.
