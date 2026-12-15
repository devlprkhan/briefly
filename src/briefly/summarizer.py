import os
import sys
import time

import httpx
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

BASE_URL = os.getenv("BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "nvidia/nemotron-3.5-lightning:free")

SYSTEM_PROMPT = (
    "Return ONLY a JSON object with keys: "
    "headline, summary (max 3 sentences), topics (list of strings). No markdown."
)


class Summary(BaseModel):
    headline: str
    summary: str
    topics: list[str]


def clean_json(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return raw.strip()
    return raw[start : end + 1]


def call_llm(text: str, max_retries: int = 3) -> str:
    if not API_KEY:
        raise RuntimeError("API_KEY is not set")

    for attempt in range(max_retries):
        try:
            response = httpx.post(
                url=f"{BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": text},
                    ],
                },
                timeout=60,
            )

            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]

            if not content or not content.strip():
                raise RuntimeError(
                    "LLM returned empty content (token budget may be exhausted)"
                )

            return content

        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if (status == 429 or status >= 500) and attempt < max_retries - 1:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"API error: {status} - {e.response.text}") from e

        except httpx.RequestError as e:
            if attempt < max_retries - 1:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"Request error: {e}") from e

    raise RuntimeError("Max retries exceeded")


def summarize(text: str) -> Summary:
    if not text.strip():
        raise ValueError("Input text is empty")

    summary = Summary.model_validate_json(clean_json(call_llm(text)))
    return summary


def run(path: str = "articles.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    summaries = []

    for t in df["text"].fillna(""):
        try:
            summary = summarize(t)
            summaries.append({**summary.model_dump(), "error": None})
        except (ValueError, RuntimeError, ValidationError) as e:
            print(f"Error summarizing text: {e}")
            summaries.append(
                {"headline": "", "summary": "", "topics": [], "error": str(e)}
            )

    return pd.concat([df, pd.DataFrame(summaries, index=df.index)], axis=1)


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "articles.csv"
    df = run(path)
    df.to_csv("summaries.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
