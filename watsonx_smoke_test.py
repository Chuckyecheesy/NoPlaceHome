#!/usr/bin/env python3
"""
Smoke test IBM watsonx foundation model (credentials + model_id + project).

Usage:
  cd /Applications/homeless
  set -a && source .env && set +a
  python3 watsonx_smoke_test.py

Requires in environment:
  WATSONX_API_KEY, WATSONX_URL, WATSONX_PROJECT_ID, WATSONX_MODEL_ID
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

_REQUIRED = ("WATSONX_API_KEY", "WATSONX_URL", "WATSONX_PROJECT_ID", "WATSONX_MODEL_ID")


def _normalize_api_key(raw: str) -> str:
    raw = raw.strip()
    if raw.lower().startswith("apikey-"):
        return raw.split("-", 1)[1]
    return raw


def main() -> int:
    missing = [k for k in _REQUIRED if not os.environ.get(k)]
    if missing:
        print("Missing env:", ", ".join(missing), file=sys.stderr)
        return 2

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
        from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    except ImportError:
        print("Install: python3 -m pip install ibm-watsonx-ai python-dotenv", file=sys.stderr)
        return 3

    url = os.environ["WATSONX_URL"].rstrip("/")
    api_key = _normalize_api_key(os.environ["WATSONX_API_KEY"])
    credentials = Credentials(url=url, api_key=api_key)
    params = {
        GenParams.MAX_NEW_TOKENS: 128,
        GenParams.TEMPERATURE: 0.2,
    }

    model = ModelInference(
        model_id=os.environ["WATSONX_MODEL_ID"],
        credentials=credentials,
        project_id=os.environ["WATSONX_PROJECT_ID"],
        params=params,
    )

    prompt = (
        'Reply with ONLY valid JSON, no markdown, exactly: '
        '{"ok":true,"message":"watsonx smoke test"}'
    )
    resp = model.generate(prompt=prompt)
    if not isinstance(resp, dict):
        print("Unexpected response type:", type(resp), file=sys.stderr)
        return 4

    results = resp.get("results") or []
    if not results:
        print("Empty results:", resp, file=sys.stderr)
        return 5

    text = results[0].get("generated_text", "").strip()
    print("OK — watsonx responded:")
    print(text[:800] + ("…" if len(text) > 800 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
