"""
Smoke test for Featherless via OpenAI-compatible API.

Do not name this file openai.py — it shadows the `openai` package and breaks imports.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from openai import OpenAI


def main() -> None:
    base_url = os.environ.get("FEATHERLESS_BASE_URL", "https://api.featherless.ai/v1")
    api_key = os.environ.get("FEATHERLESS_API_KEY")
    if not api_key:
        raise SystemExit("Set FEATHERLESS_API_KEY in .env or the environment.")

    model = os.environ.get("FEATHERLESS_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    client = OpenAI(base_url=base_url, api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        max_tokens=512,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "In one sentence, what is shelter capacity pressure?"},
        ],
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
