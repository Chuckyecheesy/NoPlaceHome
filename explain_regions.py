"""
Natural-language risk explanations for regional shelter snapshots.

Preference order:
  1) IBM watsonx (foundation model) when WATSONX_* env vars are set and SDK installed
  2) Featherless OpenAI-compatible API (FEATHERLESS_API_KEY)

Reads highest_risk_regions.json, writes highest_risk_regions_explained.json.

Usage:
  set -a && source .env && set +a
  python3 watsonx_smoke_test.py   # optional credential check
  python3 explain_regions.py
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from openai import OpenAI

try:
    from ibm_watsonx_ai import Credentials as WxCredentials
    from ibm_watsonx_ai.foundation_models import ModelInference as WxModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as WxGenParams

    _WATSONX_SDK = True
except ImportError:
    WxCredentials = None  # type: ignore[misc, assignment]
    WxModelInference = None  # type: ignore[misc, assignment]
    WxGenParams = None  # type: ignore[misc, assignment]
    _WATSONX_SDK = False

INPUT_PATH = Path(os.getenv("REGION_JSON_PATH", "highest_risk_regions.json"))
OUTPUT_PATH = Path(os.getenv("REGION_EXPLAINED_PATH", "highest_risk_regions_explained.json"))
EXPLAIN_RISK_MIN = float(os.getenv("EXPLAIN_RISK_MIN", "0.0"))


def _normalize_watsonx_api_key(raw: str) -> str:
    raw = raw.strip()
    if raw.lower().startswith("apikey-"):
        return raw.split("-", 1)[1]
    return raw


W_PRESSURE = 0.40
W_OFFLINE = 0.35
W_FUNDING = 0.25

DATA_DICTIONARY_CONTEXT = """
Source data dictionary context:
- OCCUPANCY_DATE is the evening of the overnight period being reported. The source retrieves occupancy at 4:00am the following morning, so a Jan 1 occupancy date refers to data collected at 4:00am on Jan 2.
- LOCATION_NAME is the program location name; LOCATION_ADDRESS, LOCATION_POSTAL_CODE, and LOCATION_CITY identify where the program operates.
- Family programs and hotel programs are often room-based because rooms are not shared by people from different households.
- CAPACITY_ACTUAL_ROOM is the number of rooms showing as available for occupancy in the Shelter Management Information System for that program and date.
- CAPACITY_FUNDING_ROOM is the number of rooms the program has been approved to provide.
- OCCUPIED_ROOMS is the number of rooms showing as occupied by shelter users for that program and date.
- UNOCCUPIED_ROOMS is actual available room capacity that is not occupied as of the occupancy date; rooms may be held for service users or vacant. It is calculated as CAPACITY_ACTUAL_ROOM minus OCCUPIED_ROOMS.
- UNAVAILABLE_ROOMS is the number of rooms not currently available in a program, such as rooms out of service due to maintenance, repairs, renovations, outbreaks, or pest control. It is calculated as CAPACITY_FUNDING_ROOM minus CAPACITY_ACTUAL_ROOM.
- OCCUPANCY_RATE_ROOMS is OCCUPIED_ROOMS divided by CAPACITY_ACTUAL_ROOM for the reporting date.
"""


def _escape_control(s: str) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)


def build_prompt_payload(region: dict) -> dict:
    keys = [
        "region",
        "status",
        "forecast",
        "forecast_date",
        "risk_score",
        "risk_score_snapshot",
        "risk_trend",
        "risk_prior_6d_mean",
        "risk_trend_delta",
        "risk_level",
        "location_name",
        "address",
        "city",
        "postal_code",
        "occupancy_date",
        "occupancy_rate_rooms",
        "occupied_rooms",
        "predicted_occupancy",
        "pressure",
        "offline_pct",
        "funding_mismatch",
        "capacity_actual_room",
        "capacity_funded_room",
        "unoccupied_rooms",
        "unavailable_rooms",
        "availability_ratio",
        "funding_gap_rooms",
    ]
    return {k: region.get(k) for k in keys if k in region}


def parse_first_json_object(text: str) -> dict | None:
    """
    Models sometimes emit multiple concatenated objects `{...}{...}` or echo text before JSON.
    Parse only the first complete JSON object (or first dict inside a one-element pattern).
    """
    decoder = json.JSONDecoder()
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c in " \t\n\r":
            i += 1
            continue
        if c == "{":
            try:
                val, end = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            if isinstance(val, dict):
                return val
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val[0]
            i = max(i + 1, end)
            continue
        if c == "[":
            try:
                val, end = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val[0]
            i = max(i + 1, end)
            continue
        i += 1
    return None


def parse_structured_response(text: str) -> dict:
    """Parse model output into summary / drivers / caveats."""
    t = _escape_control(text.strip())
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)

    obj = parse_first_json_object(t)
    if obj is None:
        try:
            loaded = json.loads(t)
            obj = loaded if isinstance(loaded, dict) else None
        except (json.JSONDecodeError, TypeError):
            obj = None
    if obj is None:
        return {"summary": t, "drivers": [], "caveats": ""}

    drivers = obj.get("drivers") or []
    if not isinstance(drivers, list):
        drivers = [str(drivers)]
    drivers = [str(d) for d in drivers[:3]]
    return {
        "summary": str(obj.get("summary", "")).strip(),
        "drivers": drivers,
        "caveats": str(obj.get("caveats", "")).strip(),
    }


def _build_user_prompt(payload: dict) -> str:
    level = payload.get("risk_level") or ""
    pressure = payload.get("pressure")
    offline = payload.get("offline_pct")
    try:
        p_val = float(pressure) if pressure is not None else None
    except (TypeError, ValueError):
        p_val = None
    try:
        o_val = float(offline) if offline is not None else None
    except (TypeError, ValueError):
        o_val = None

    severity_allow = (
        level in ("High", "Critical")
        or (p_val is not None and p_val >= 0.85)
        or (o_val is not None and o_val >= 0.5)
    )

    tone_rules = []
    if level in ("High", "Critical"):
        tone_rules.append("Overall stress is elevated; you may use direct language about strain.")
    else:
        tone_rules.append(
            "risk_level is Moderate or Low: use measured, factual language. "
            "Do NOT use these words unless severity_allow is true in the JSON block below: "
            "severe, severely, catastrophe, catastrophic, crisis, emergency, disaster, meltdown."
        )
    tone_rules.append(
        f"severity_allow (strong language only if true): {json.dumps(bool(severity_allow))}"
    )
    tone_rules.append(
        "For current rows, risk_score is a 7-day smoothed composite and risk_score_snapshot is the value on occupancy_date. "
        "For forecast rows, risk_score is the forecast scenario composite generated from SageMaker Batch Transform features."
    )

    schema = (
        "Return ONLY valid JSON (no markdown fences) with exactly these keys:\n"
        '  "summary": string, 1–2 sentences;\n'
        '  "drivers": array of at most 3 strings; each bullet MUST name a field from the facts '
        "and include its numeric value (e.g. pressure=0.72);\n"
        '  "caveats": one string (e.g. single-day snapshot, not a forecast).\n'
        "Emit exactly ONE JSON object. Do not repeat the same object, do not output multiple "
        "{...} blocks, and do not stream duplicates.\n"
    )

    return (
        "You explain shelter capacity stress for decision-makers.\n"
        + "\n".join(tone_rules)
        + "\n\n"
        + DATA_DICTIONARY_CONTEXT.strip()
        + "\nRules:\n"
        "- Use ONLY the JSON facts below. Do not invent numbers.\n"
        "- If a field is null, do not guess.\n"
        "- Use the source data dictionary context to explain what room capacity, unavailable rooms, and occupancy timing mean.\n"
        "- pressure: effect of low unoccupied rooms; offline_pct: unavailable rooms divided by actual room capacity; "
        "funding_mismatch: normalized actual vs funded room-capacity mismatch.\n"
        "- funding_gap_rooms = unoccupied_rooms - capacity_funded_room.\n"
        "- Prefer concrete operational language: spare room slack, rooms offline/out of service, approved funded rooms versus actual available rooms.\n"
        + schema
        + "\nFacts JSON:\n"
        + json.dumps(payload, indent=2)
    )


def watsonx_configured() -> bool:
    if not _WATSONX_SDK:
        return False
    if os.getenv("EXPLAIN_FORCE_FEATHERLESS", "").lower() in ("1", "true", "yes"):
        return False
    return bool(
        os.environ.get("WATSONX_API_KEY")
        and os.environ.get("WATSONX_URL")
        and os.environ.get("WATSONX_PROJECT_ID")
        and os.environ.get("WATSONX_MODEL_ID")
    )


def create_watsonx_inference() -> object:
    """Returns ibm_watsonx_ai ModelInference instance."""
    assert WxCredentials is not None and WxModelInference is not None and WxGenParams is not None
    url = os.environ["WATSONX_URL"].rstrip("/")
    api_key = _normalize_watsonx_api_key(os.environ["WATSONX_API_KEY"])
    credentials = WxCredentials(url=url, api_key=api_key)
    params = {
        WxGenParams.MAX_NEW_TOKENS: 512,
        WxGenParams.TEMPERATURE: 0.15,
    }
    return WxModelInference(
        model_id=os.environ["WATSONX_MODEL_ID"],
        credentials=credentials,
        project_id=os.environ["WATSONX_PROJECT_ID"],
        params=params,
    )


def _explain_with_watsonx(model_inference: object, region: dict) -> dict:
    payload = build_prompt_payload(region)
    user_content = _build_user_prompt(payload)
    system = (
        "You output exactly one valid JSON object with keys summary, drivers, caveats. "
        "No markdown code fences. No text before or after. Never repeat the JSON object."
    )
    prompt = f"{system}\n\n{user_content}"
    resp = model_inference.generate(prompt=prompt)  # type: ignore[union-attr]
    if not isinstance(resp, dict):
        raise RuntimeError(f"watsonx unexpected response type: {type(resp)}")
    results = resp.get("results") or []
    if not results:
        raise RuntimeError(f"watsonx empty results: {resp!r}")
    text = results[0].get("generated_text") or ""
    return parse_structured_response(text)


def _explain_with_openai(client: OpenAI, model: str, region: dict) -> dict:
    payload = build_prompt_payload(region)
    user_content = _build_user_prompt(payload)

    response = client.chat.completions.create(
        model=model,
        max_tokens=500,
        temperature=0.15,
        messages=[
            {
                "role": "system",
                "content": (
                    "You output exactly one JSON object (keys summary, drivers, caveats). "
                    "No markdown, no preamble, no duplicate blocks."
                ),
            },
            {"role": "user", "content": user_content},
        ],
    )
    text = response.choices[0].message.content or ""
    return parse_structured_response(text)


def explain_region_featherless(client: OpenAI, primary_model: str, region: dict) -> tuple[dict, str]:
    fallbacks = [
        m.strip()
        for m in os.getenv(
            "FEATHERLESS_MODEL_FALLBACKS",
            "Qwen/Qwen2.5-7B-Instruct,mistralai/Mistral-7B-Instruct-v0.3",
        ).split(",")
        if m.strip()
    ]
    models_to_try = [primary_model] + [m for m in fallbacks if m != primary_model]

    last_err: Exception | None = None
    for model in models_to_try:
        try:
            return _explain_with_openai(client, model, region), model
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "403" in msg or "gated" in msg or "model" in msg:
                continue
            raise
    if last_err:
        raise last_err
    raise RuntimeError("No model candidates")


def explain_region_best_effort(
    region: dict,
    wx_inference: object | None,
    feather_client: OpenAI | None,
    feather_model: str,
) -> tuple[dict, str | None, str]:
    """
    Returns (parsed_structured_dict, model_id_string_or_none, source)
    where source is watsonx | featherless | error path handled by caller.
    """
    if wx_inference is not None:
        try:
            return _explain_with_watsonx(wx_inference, region), os.environ.get("WATSONX_MODEL_ID"), "watsonx"
        except Exception:
            pass

    if feather_client is not None:
        parsed, mid = explain_region_featherless(feather_client, feather_model, region)
        return parsed, mid, "featherless"

    raise RuntimeError("No LLM backend available (watsonx failed and no Featherless client)")


def top_driver_line(region: dict) -> str | None:
    """Largest weighted contributor to risk_score (same weights as train.py)."""
    try:
        p = float(region.get("pressure"))
        o = float(region.get("offline_pct"))
        f = float(region.get("funding_mismatch"))
    except (TypeError, ValueError):
        return None
    parts = [
        ("pressure", W_PRESSURE * p),
        ("offline_pct", W_OFFLINE * o),
        ("funding_mismatch", W_FUNDING * f),
    ]
    name, _ = max(parts, key=lambda x: x[1])
    labels = {
        "pressure": "low unoccupied-room slack (pressure)",
        "offline_pct": "rooms marked unavailable (offline_pct)",
        "funding_mismatch": "actual vs funded capacity mismatch (funding_mismatch)",
    }
    return f"Top contributor to the score: {name} — {labels[name]}"


def main() -> None:
    if not INPUT_PATH.exists():
        raise SystemExit(f"Missing {INPUT_PATH}. Run python3 train.py first.")

    feather_key = os.environ.get("FEATHERLESS_API_KEY")
    wx_inference = None
    if watsonx_configured():
        try:
            wx_inference = create_watsonx_inference()
            print("Using IBM watsonx for explanations (Featherless as fallback).")
        except Exception as exc:
            print(f"watsonx init failed ({exc}); will try Featherless if configured.")

    feather_client = None
    feather_model = os.environ.get("FEATHERLESS_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    if feather_key:
        feather_client = OpenAI(
            base_url=os.environ.get("FEATHERLESS_BASE_URL", "https://api.featherless.ai/v1"),
            api_key=feather_key,
        )
    elif wx_inference is None:
        raise SystemExit(
            "Configure IBM watsonx (WATSONX_API_KEY, URL, PROJECT_ID, MODEL_ID) "
            "and pip install ibm-watsonx-ai, or set FEATHERLESS_API_KEY."
        )

    data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    regions = data.get("regions") or []
    data_snapshot_through = data.get("data_snapshot_through")
    if not data_snapshot_through:
        dates = [r.get("occupancy_date") for r in regions if r.get("occupancy_date")]
        data_snapshot_through = max(dates) if dates else None

    out_regions = []

    for r in regions:
        row = dict(r)
        score = row.get("risk_score")
        status = row.get("status") or ""

        td = top_driver_line(row)
        if td:
            row["top_driver"] = td

        needs_llm = (
            status in ("From data", "Forecast")
            and score is not None
            and float(score) >= EXPLAIN_RISK_MIN
        )

        if needs_llm:
            try:
                parsed, used_model, src = explain_region_best_effort(
                    row, wx_inference, feather_client, feather_model
                )
                row["explanation_structured"] = parsed
                row["explanation"] = parsed.get("summary") or None
                row["explanation_source"] = src
                row["explanation_model"] = used_model
            except Exception as exc:
                row["explanation_structured"] = None
                row["explanation"] = f"(Explanation unavailable: {exc})"
                row["explanation_source"] = "error"
                row["explanation_model"] = None
        else:
            row["explanation_structured"] = None
            row["explanation"] = None
            row["explanation_source"] = None
            row["explanation_model"] = None

        out_regions.append(row)

    methodology = {
        "risk_score": (
            "0.40 × pressure + 0.35 × offline_pct + 0.25 × funding_mismatch, "
            "each in [0,1]. pressure = 1 − unoccupied_rooms / capacity_actual_room; "
            "offline_pct = unavailable_rooms / capacity_actual_room; "
            "funding_mismatch = normalized |actual − funded| / funded."
        ),
        "regional_pick": (
            "Per city, one row per shelter at its latest occupancy_date; "
            "the shelter with the highest 7-day trailing mean of risk_score is selected. "
            "risk_score in the JSON is that smoothed value; risk_score_snapshot is the raw score on that date."
        ),
        "data_attribution": (
            "Extracted from City of Toronto open data: Daily shelter overnight occupancy (2026 snapshot used in training)."
        ),
        "llm_backend": (
            "Structured explanations use IBM watsonx when WATSONX_* variables are set (see explain_regions.py); "
            "otherwise Featherless OpenAI-compatible API."
        ),
    }

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_snapshot_through": data_snapshot_through,
        "explain_risk_min": EXPLAIN_RISK_MIN,
        "methodology": methodology,
        "regions": out_regions,
    }
    OUTPUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
