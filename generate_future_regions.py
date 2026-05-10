from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


TARGET_REGIONS = ["Toronto", "Mississauga", "Etobicoke", "Scarborough", "North York", "Vaughan"]


def risk_level(score: float) -> str:
    if score >= 0.8:
        return "Critical"
    if score >= 0.6:
        return "High"
    if score >= 0.4:
        return "Moderate"
    return "Low"


def parse_json_objects(text: str) -> list[dict]:
    """Parse either JSONL or concatenated JSON objects from SageMaker Batch Transform output."""
    decoder = json.JSONDecoder()
    outputs: list[dict] = []
    idx = 0
    text = text.strip()

    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break

        obj, end = decoder.raw_decode(text, idx)
        if not isinstance(obj, dict):
            raise ValueError("Expected each prediction output to be a JSON object")
        outputs.append(obj)
        idx = end

    return outputs


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_location_names(path: Path) -> dict[tuple[str, str, str], str]:
    if not path.exists():
        return {}

    lookup: dict[tuple[str, str, str], str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("LOCATION_NAME") or "").strip()
            address = (row.get("LOCATION_ADDRESS") or "").strip()
            postal = (row.get("LOCATION_POSTAL_CODE") or "").strip()
            city = (row.get("LOCATION_CITY") or "").strip()
            if name and address and postal and city:
                lookup.setdefault((address, postal, city), name)
    return lookup


def forecast_date(row: dict) -> str | None:
    try:
        return datetime(
            int(row["year"]),
            int(row["month"]),
            int(row["day"]),
            tzinfo=timezone.utc,
        ).strftime("%Y-%m-%d")
    except (KeyError, TypeError, ValueError):
        return None


def build_region_record(
    region: str,
    row: dict | None,
    location_names: dict[tuple[str, str, str], str],
) -> dict:
    if row is None:
        return {
            "region": region,
            "status": "No forecast",
            "forecast": True,
            "risk_score": None,
            "risk_level": "Unknown",
            "location_name": None,
            "address": None,
            "city": region,
            "postal_code": None,
        }

    score = float(row["risk_score"])
    address = str(row.get("LOCATION_ADDRESS", ""))
    postal = str(row.get("LOCATION_POSTAL_CODE", ""))
    city = str(row.get("LOCATION_CITY", region))
    location_name = (
        str(row.get("LOCATION_NAME", "")).strip()
        or location_names.get((address, postal, city))
        or "N/A"
    )
    return {
        "region": region,
        "status": "Forecast",
        "forecast": True,
        "forecast_date": forecast_date(row),
        "risk_score": round(score, 4),
        "risk_level": risk_level(score),
        "location_name": location_name,
        "address": address,
        "city": city,
        "postal_code": postal,
        "predicted_occupancy": float(row["predicted_occupancy"]),
        "occupied_rooms": float(row["predicted_occupancy"]),
        "pressure": float(row.get("pressure", 0.0)),
        "offline_pct": float(row.get("offline_pct", 0.0)),
        "funding_mismatch": float(row.get("funding_mismatch", 0.0)),
        "capacity_actual_room": float(row.get("CAPACITY_ACTUAL_ROOM", 0.0)),
        "capacity_funded_room": float(row.get("CAPACITY_FUNDED_ROOM", 0.0)),
        "unoccupied_rooms": float(row.get("UNOCCUPIED_ROOMS", 0.0)),
        "unavailable_rooms": float(row.get("UNAVAILABLE_ROOMS", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create future_highest_risk_regions.json from SageMaker batch transform files."
    )
    parser.add_argument("--input-jsonl", default="batch_input.jsonl")
    parser.add_argument("--predictions", default="batch_input.jsonl.out")
    parser.add_argument("--source-csv", default="Daily shelter overnight occupancy (2).csv")
    parser.add_argument("--output", default="future_highest_risk_regions.json")
    args = parser.parse_args()

    inputs = load_jsonl(Path(args.input_jsonl))
    predictions = parse_json_objects(Path(args.predictions).read_text(encoding="utf-8"))
    location_names = load_location_names(Path(args.source_csv))

    if len(inputs) != len(predictions):
        raise ValueError(
            f"Input row count ({len(inputs)}) does not match prediction count ({len(predictions)})"
        )

    rows = []
    for input_row, prediction in zip(inputs, predictions):
        rows.append({**input_row, **prediction})

    regions = []
    for region in TARGET_REGIONS:
        region_rows = [r for r in rows if r.get("LOCATION_CITY") == region]
        top = max(region_rows, key=lambda r: float(r["risk_score"])) if region_rows else None
        regions.append(build_region_record(region, top, location_names))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "forecast_generated_from": "AWS SageMaker Batch Transform",
        "regions": regions,
    }

    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} with {len(regions)} regions")


if __name__ == "__main__":
    main()
