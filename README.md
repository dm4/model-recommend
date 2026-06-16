# model-suggest

Rank candidate LLMs against a given prompt by expected quality and cost, returning them most-recommended first.

The default path is fully offline: a heuristic classifier inspects the prompt to infer task type (code, reasoning, chat, translation, summarization, creative), difficulty, and token estimates. Each candidate from the built-in model registry is then scored with a tunable quality/cost trade-off. When the heuristic is low-confidence — or when the top candidates are too close to call — an optional `LlmClassifier` (e.g. the bundled `OpenAiClassifier`) can be consulted as a fallback.

## Flow

```mermaid
flowchart TD
    A[prompt + models + options] --> B[validate options]
    B --> C[resolve candidates from registry]
    C --> D[heuristic classifier]
    D --> E[rank by quality / cost]
    E --> F{low confidence<br/>or close call?}
    F -- no --> G[return ranked list]
    F -- yes --> H{LLM fallback<br/>configured?}
    H -- no --> I[return heuristic ranking<br/>with note]
    H -- yes --> J[LlmClassifier.classify<br/>5s timeout]
    J -- ok --> K[re-rank with LLM analysis] --> G
    J -- err/timeout --> I
```

## Run tests

```sh
cargo test
```

This runs the unit tests inside `src/` plus the integration suites in `tests/integration.rs` and `tests/golden_prompts.rs`. No network or API keys are required — the LLM classifier is mocked in tests.

## Build

```sh
cargo build --release
```

## Run the example

The repo ships with an `axum` HTTP server example that exposes `/health`, `/models`, and `/recommend`.

```sh
cargo run --example http_server
```

Optional environment variables enable the LLM fallback classifier:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | API key for the OpenAI-compatible endpoint |
| `OPENAI_BASE_URL` | Base URL, defaults to `https://api.openai.com/v1` |
| `MODEL_SUGGEST_FALLBACK_MODEL` | Model name used for fallback classification |

Once running on `0.0.0.0:8080`, try it:

```sh
curl -s http://localhost:8080/recommend \
  -H 'content-type: application/json' \
  -d '{
    "prompt": "Translate this paragraph to French",
    "models": [
      {"kind": "name", "data": "gpt-5"},
      {"kind": "name", "data": "claude-haiku-4-5"},
      {"kind": "name", "data": "qwen3-coder-30b"}
    ]
  }'
```
