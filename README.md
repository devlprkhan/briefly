# briefly

CLI tool that summarizes news articles from a CSV file into structured JSON fields (`headline`, `summary`, `topics`) using OpenRouter and Pydantic validation.

## Setup

1. Install dependencies with [`uv`](https://astral.sh):
   ```bash
   uv sync
   ```
2. Copy `.env.example` to `.env` and add your OpenRouter API key:

   ```bash
   cp .env.example .env
   ```

   - `BASE_URL`: OpenAI-compatible API base URL (defaults to `https://openrouter.ai`).
   - `API_KEY`: Your OpenRouter API key (required).
   - `MODEL`: Model slug to use (defaults to `nvidia/nemotron-3.5-lightning:free`).

## Usage

Run against `articles.csv` (or pass a custom CSV path):

```bash
uv run briefly articles.csv
```

Results are saved to `summaries.csv` with any per-row failures captured in an `error` column.

## Running Tests

Run fast offline unit tests:

```bash
uv run pytest -m "not integration"
```

Run live API integration tests (requires a valid `API_KEY` in `.env`):

```bash
uv run pytest -m "integration"
```
