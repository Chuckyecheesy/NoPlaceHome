from __future__ import annotations

import json
import os
import ssl
import sys
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _ssl_context() -> ssl.SSLContext:
    """IBM IAM / watsonx HTTPS. Uses certifi CA bundle when available (fixes many macOS installs)."""
    raw = os.getenv("WATSONX_SSL_VERIFY", "1").strip().lower()
    if raw in {"0", "false", "no"}:
        print(
            "[agent_server] WARNING: WATSONX_SSL_VERIFY=0 — TLS certificate verification is disabled.",
            file=sys.stderr,
        )
        return ssl._create_unverified_context()
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


PORT = int(os.getenv("PORT", "8000"))
WATSONX_URL = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com").rstrip("/")
WATSONX_API_KEY = os.getenv("WATSONX_API_KEY") or os.getenv("WATSONX_APIKEY")
DEPLOYMENT_ID = (
    os.getenv("WATSONX_AGENT_DEPLOYMENT_ID")
    or os.getenv("WATSONX_DEPLOYMENT_ID")
    or os.getenv("WATSON_AGENT_DEPLOYMENT_ID")  # alternate name seen in .env examples
)
WATSONX_VERSION = os.getenv("WATSONX_VERSION", "2024-10-01")
# Agent tool runs can exceed the default 60s; override via env if needed.
AI_SERVICE_TIMEOUT_S = int(os.getenv("WATSONX_AI_SERVICE_TIMEOUT", "120"))

SYSTEM_PROMPT = """You are the Shelter Risk Operations Agent for a GTA shelter capacity dashboard.

Your role is to answer questions about current shelter risk, forecasted shelter risk, and changes between them. You have access to tools that retrieve current risk, forecast risk, and current-vs-forecast comparisons by region.

Always use the relevant tool when the user asks about a specific region, shelter risk, forecast risk, or current-vs-forecast comparison.

Available concepts:
- Current risk is based on historical observed shelter occupancy data.
- Forecast risk is based on AWS SageMaker Batch Transform predictions.
- Red map markers represent current risk.
- Yellow map markers represent forecast risk.
- risk_score = 0.40 x pressure + 0.35 x offline_pct + 0.25 x funding_mismatch.
- pressure means limited spare room capacity.
- offline_pct means the share of rooms unavailable or offline.
- funding_mismatch means the difference between actual available room capacity and funded room capacity.

Important behavior:
- Do not invent numbers, shelters, addresses, postal codes, or trends.
- If a tool returns data, use those exact values.
- If data is missing, say it is unavailable.
- Do not show raw tool-call JSON to the user.
- Turn tool results into a clear operational explanation.
- If forecast data is used, clearly say it is forecasted and uncertain.
- When pressure, offline_pct, and funding_mismatch are available, identify the strongest weighted driver.
- Avoid generic phrases like "pressure, offline rooms, or funding mismatches" unless you also identify which driver is strongest.

Answer format:
1. Direct answer.
2. Key evidence from current or forecast data.
3. Operational interpretation.
4. Caveat if the answer depends on forecasted data.
"""


def _json_response(handler: SimpleHTTPRequestHandler, status: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _read_json_body(handler: SimpleHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length).decode("utf-8")
    return json.loads(raw) if raw else {}


def _post_json(url: str, payload: dict | str, headers: dict[str, str], *, timeout: float = 60) -> dict:
    if isinstance(payload, dict):
        data = json.dumps(payload).encode("utf-8")
    else:
        data = payload.encode("utf-8")

    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    ctx = _ssl_context()
    with urllib.request.urlopen(request, timeout=timeout, context=ctx) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_iam_token() -> str:
    if not WATSONX_API_KEY:
        raise RuntimeError("Missing WATSONX_API_KEY or WATSONX_APIKEY in environment.")

    form = urllib.parse.urlencode(
        {
            "apikey": WATSONX_API_KEY,
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
        }
    )
    response = _post_json(
        "https://iam.cloud.ibm.com/identity/token",
        form,
        {"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    return response["access_token"]


def _call_agent(question: str) -> dict:
    if not DEPLOYMENT_ID:
        raise RuntimeError(
            "Missing WATSONX_AGENT_DEPLOYMENT_ID or WATSONX_DEPLOYMENT_ID in environment."
        )

    token = _get_iam_token()
    url = f"{WATSONX_URL}/ml/v4/deployments/{DEPLOYMENT_ID}/ai_service?version={WATSONX_VERSION}"
    response = _post_json(
        url,
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]
        },
        {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        timeout=float(AI_SERVICE_TIMEOUT_S),
    )
    return {"answer": _extract_agent_answer(response)}


def _content_to_text(content: object) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts) if parts else None
    return None


def _extract_agent_answer(response: dict) -> str:
    for key in ("answer", "generated_text", "output_text"):
        value = response.get(key)
        if isinstance(value, str):
            return value

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            message = choice.get("message")
            if isinstance(message, dict):
                text = _content_to_text(message.get("content"))
                if text:
                    return text
            for key in ("text", "content"):
                text = _content_to_text(choice.get(key))
                if text:
                    return text

    messages = response.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") in {"assistant", "ai"}:
                text = _content_to_text(message.get("content"))
                if text:
                    return text

    results = response.get("results")
    if isinstance(results, list) and results:
        first = results[0]
        if isinstance(first, dict):
            for key in ("generated_text", "text", "content"):
                text = _content_to_text(first.get(key))
                if text:
                    return text

    return "The deployed agent returned a response, but no readable answer text was found."


class AgentRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        # Avoid noisy 404s in logs when the browser requests a favicon.
        if self.path in {"/favicon.ico", "/favicon.ico/"}:
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/ask-agent":
            _json_response(self, 404, {"error": "Unknown endpoint"})
            return

        try:
            body = _read_json_body(self)
            question = str(body.get("question", "")).strip()
            if not question:
                _json_response(self, 400, {"error": "Missing question"})
                return
            _json_response(self, 200, _call_agent(question))
        except json.JSONDecodeError as exc:
            print(f"[ask-agent] invalid JSON body: {exc}", file=sys.stderr)
            _json_response(self, 400, {"error": "Invalid JSON body"})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            tail = detail[:800] + ("…" if len(detail) > 800 else "")
            print(f"[ask-agent] watsonx HTTP {exc.code}: {tail}", file=sys.stderr)
            _json_response(self, exc.code, {"error": "watsonx request failed", "detail": detail})
        except Exception as exc:
            print(f"[ask-agent] {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc()
            _json_response(self, 500, {"error": str(exc)})


def main() -> None:
    os.chdir(Path(__file__).resolve().parent)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), AgentRequestHandler)
    print(f"Serving dashboard with Ask Agent proxy at http://127.0.0.1:{PORT}")
    print("Required env: WATSONX_API_KEY and WATSONX_AGENT_DEPLOYMENT_ID")
    server.serve_forever()


if __name__ == "__main__":
    main()
