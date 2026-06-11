# model-suggest — Design Spec

A Rust library crate that, given a prompt and a list of candidate models, returns the models in recommended order — favoring models that can give a "good enough" answer at the lowest cost.

## Goals & Non-Goals

**Goals**
- Simple library API (`recommend(prompt, models, options) -> Vec<Recommendation>`).
- Default path is fast and offline: heuristic prompt classification + per-model benchmark/cost lookup.
- Optional LLM fallback re-classifies the prompt when the heuristic is low-confidence or the top candidates are close.
- A working HTTP server example demonstrating end-to-end use, runnable via `cargo run --example http_server`.

**Non-Goals**
- Not a model gateway / proxy. We rank; the caller routes.
- No online learning, no historical performance store, no embedding similarity in v0.1.
- No long-running daemon; the crate is a pure function library (+ optional async LLM fallback).
- No automatic registry refresh from the network. The built-in registry ships as compile-time data.

## High-Level Architecture

```
                ┌─────────────────────────────────────────────┐
                │ recommend(prompt, models, opts)             │
                └────────────────────┬────────────────────────┘
                                     │
              ┌──────────────────────▼──────────────────────┐
              │ 1. Resolve models                            │
              │    name-only → registry lookup               │
              │    name + overrides → registry + overrides   │
              └──────────────────────┬──────────────────────┘
                                     │
              ┌──────────────────────▼──────────────────────┐
              │ 2. Classify prompt (heuristic)               │
              │    feature extract → task_type + difficulty  │
              │    + token estimate + confidence             │
              └──────────────────────┬──────────────────────┘
                                     │
              ┌──────────────────────▼──────────────────────┐
              │ 3. Preliminary score & rank                  │
              │    quality (per task_scores + difficulty floor)│
              │    cost   (in/out token est × model pricing)  │
              │    final  = w·quality − (1−w)·cost_norm       │
              └──────────────────────┬──────────────────────┘
                                     │
                       fallback needed?
                  (low confidence OR top-1/top-2 too close)
                    ┌──────no─────────┴────────yes─────┐
                    │                                  │
                    │                          ┌───────▼────────────────┐
                    │                          │ 4. LLM fallback         │
                    │                          │    re-classify prompt   │
                    │                          │    (best-effort)        │
                    │                          │    → re-score & re-rank │
                    │                          └───────┬────────────────┘
                    │                                  │
                    └─────────────────┬────────────────┘
                                      │
                          Vec<Recommendation> (sorted desc)
```

**Invariants**
- Resolve failure (unknown name + no overrides) is a hard error; never silently dropped.
- LLM fallback is opt-in by passing a classifier into `RecommendOptions`.
- The scoring step is a pure function of `(PromptAnalysis, candidates, options)`.

## Data Model

```rust
// 6-class taxonomy as a starting point; extensible.
pub enum TaskType { Code, Reasoning, Chat, Translation, Summarization, Creative }

pub enum Difficulty { Easy, Medium, Hard }

pub enum AnalysisSource { Heuristic, LlmFallback }

// Per-model record in the registry (or constructed from caller overrides).
pub struct ModelInfo {
    pub name: String,
    pub input_cost_per_mtok: f64,   // USD per 1M input tokens
    pub output_cost_per_mtok: f64,  // USD per 1M output tokens
    pub context_window: u32,
    pub task_scores: BTreeMap<TaskType, f32>, // 0.0–1.0, ability per task
}

pub struct PromptAnalysis {
    pub task_type: TaskType,
    pub difficulty: Difficulty,
    pub estimated_input_tokens: u32,
    pub estimated_output_tokens: u32,
    pub confidence: f32,            // 0.0–1.0
    pub source: AnalysisSource,
}

// Input form: name-only OR name + caller overrides.
pub enum ModelSpec {
    Name(String),
    WithOverrides { name: String, overrides: ModelOverrides },
}

pub struct ModelOverrides {
    pub input_cost_per_mtok: Option<f64>,
    pub output_cost_per_mtok: Option<f64>,
    pub context_window: Option<u32>,
    pub task_scores: Option<BTreeMap<TaskType, f32>>,
}

pub struct RecommendOptions {
    pub quality_weight: f32,            // 0.0–1.0; default 0.5
    pub confidence_threshold: f32,      // 0.0–1.0; default 0.6
    pub close_call_gap: f32,            // default 0.05 (5%)
    pub llm_fallback: Option<Box<dyn LlmClassifier>>,
}

pub struct Recommendation {
    pub name: String,
    pub score: f32,             // ranking score (higher first)
    pub quality_score: f32,     // raw quality (post floor adjustment)
    pub estimated_cost_usd: f64,
    pub reasoning: String,      // human-readable why
}
```

`BTreeMap` is used for `task_scores` to keep deterministic iteration order in tests.

## Public API

```rust
pub async fn recommend(
    prompt: &str,
    models: &[ModelSpec],
    options: &RecommendOptions,
) -> Result<Vec<Recommendation>, RecommendError>;

#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}

pub fn builtin_registry() -> &'static BTreeMap<String, ModelInfo>;
```

`recommend` is the only entry point. It is `async` even though the heuristic path performs no I/O — keeping a single async signature lets users opt in to LLM fallback without changing call sites.

**Minimal usage**
```rust
let models = vec![
    ModelSpec::Name("gpt-5".into()),
    ModelSpec::Name("claude-sonnet-4-6".into()),
    ModelSpec::Name("qwen3-coder-30b".into()),
];
let opts = RecommendOptions::default();
let ranked = model_suggest::recommend("Write a Rust function that ...", &models, &opts).await?;
// ranked[0].name is the top recommendation.
```

## Scoring Formula

For each resolved candidate model `m`, given `analysis = (task_type, difficulty, est_in, est_out)`:

```
base_quality(m) = m.task_scores[task_type]
floor(difficulty) = Easy → 0.40 | Medium → 0.60 | Hard → 0.75

quality(m) = base_quality(m)           if base_quality(m) >= floor(difficulty)
           = base_quality(m) * 0.5     otherwise   // soft penalty, still ranked

est_cost(m) = est_in  * m.input_cost_per_mtok  / 1_000_000
            + est_out * m.output_cost_per_mtok / 1_000_000

min_c, max_c = min/max(est_cost over candidates)
cost_norm(m) = 0.0                                    if max_c == min_c
             = (est_cost(m) - min_c) / (max_c - min_c) otherwise

score(m) = w * quality(m) - (1.0 - w) * cost_norm(m)     where w = quality_weight
```

**Design choices**
- Models below the difficulty floor are soft-penalised (×0.5) rather than excluded, so the function still returns a useful ordering when no candidate clears the floor.
- Cost is normalised across the current candidate set. Consequently scores are comparable within a single call but not across calls with different candidate sets.
- `quality_weight = 0` degrades to "cheapest first"; `= 1` to "best quality first". Default `0.5`.

## LLM Fallback

The pipeline always runs heuristic classification and a preliminary scoring pass first. Fallback is then considered using both pieces of information.

Trigger conditions (either one is sufficient):
1. `heuristic.confidence < options.confidence_threshold` (default 0.6).
2. Preliminary `top_1.score - top_2.score < options.close_call_gap` (default 0.05).

Behaviour when triggered:
- If `options.llm_fallback` is `Some`: call it. On success, the returned `PromptAnalysis` replaces the heuristic's and scoring runs again with the same candidate set; the final ranking comes from the re-scored pass.
- If `options.llm_fallback` is `None`: keep the preliminary ranking; each `Recommendation.reasoning` includes a "low confidence" note.
- If the fallback errors or times out: keep the preliminary ranking; each `Recommendation.reasoning` includes "LLM fallback failed, used heuristic". The `recommend()` call itself does not return an error.

Fallback calls are wrapped in `tokio::time::timeout` with a default of 5 seconds (not configurable in v0.1).

## Module Layout

```
model-suggest/
├── Cargo.toml
├── src/
│   ├── lib.rs              # public re-exports
│   ├── api.rs              # `pub async fn recommend(...)`
│   ├── types.rs            # ModelInfo / ModelSpec / PromptAnalysis / Recommendation / Options
│   ├── error.rs            # RecommendError / ClassifierError
│   ├── registry.rs         # `builtin_registry()` + static model data
│   ├── classifier/
│   │   ├── mod.rs
│   │   ├── heuristic.rs    # rule-based classification + token estimate + confidence
│   │   └── llm.rs          # `LlmClassifier` trait + default OpenAI-compatible impl
│   └── scorer.rs           # quality, cost, normalisation, ranking
├── examples/
│   └── http_server.rs      # axum example; `cargo run --example http_server`
└── tests/
    ├── integration.rs      # end-to-end recommend() coverage
    └── data/
        └── golden_prompts.json   # locked heuristic expectations
```

The `classifier::heuristic` module:
- **Task type**: keyword/regex voting (code fences and language identifiers → `Code`; "translate"/"翻譯" + multi-script presence → `Translation`; "summarize"/"tl;dr" + long input → `Summarization`; "story"/"poem"/"creative" → `Creative`; explicit step-by-step or math symbols → `Reasoning`; otherwise → `Chat`).
- **Difficulty**: prompt length, count of multi-step connectives (`"and then"`, `"first ... finally"`), embedded code length, presence of math.
- **Token estimation**: `words × 1.3` for input; output by task type (Translation ≈ input; Summarization ≈ input / 4; Code ≈ 200–800; Chat / Reasoning / Creative ≈ heuristic constants).
- **Confidence**: combination of signal strength and signal count mapped to `0.0–1.0`.

## Error Handling

```rust
#[derive(thiserror::Error, Debug)]
pub enum RecommendError {
    #[error("model '{name}' not in registry and no overrides provided")]
    UnknownModel { name: String },
    #[error("candidate model list is empty")]
    EmptyCandidates,
    #[error("quality_weight must be in [0.0, 1.0], got {0}")]
    InvalidQualityWeight(f32),
    #[error("confidence_threshold must be in [0.0, 1.0], got {0}")]
    InvalidConfidenceThreshold(f32),
}

#[derive(thiserror::Error, Debug)]
pub enum ClassifierError {
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("invalid LLM response: {0}")]
    InvalidResponse(String),
    #[error("LLM call timed out")]
    Timeout,
}
```

**Principles**
- Validation runs once at the entry of `recommend()`; inner functions assume validated input.
- `RecommendError` is only raised for caller-fixable input problems. Anything else (LLM failure, registry edge case once validated) is converted to a degraded result and surfaced via `Recommendation.reasoning`.

## Testing Strategy

| Layer | Scope | Mechanism |
|---|---|---|
| Unit (`#[cfg(test)]` in each module) | scorer formula, heuristic classification, registry lookup, overrides merge | pure-function tests, no I/O |
| Integration (`tests/integration.rs`) | `recommend()` end to end, fallback triggers, fallback degradation | mock `LlmClassifier` |
| Golden prompts (`tests/data/golden_prompts.json`) | locks heuristic task/difficulty classification per prompt | data-driven test loop |

**Required cases**
- Empty candidate list returns `EmptyCandidates`.
- `quality_weight = 0.0` ranks strictly by cheapest cost.
- `quality_weight = 1.0` ranks strictly by quality.
- Hard difficulty, all candidates below 0.75 floor → ordering still returned, `reasoning` indicates "quality may be insufficient".
- Fallback triggered + classifier succeeds → ranking reflects updated analysis.
- Fallback triggered + classifier errors/times out → ranking degrades to heuristic + `reasoning` marker.
- Unknown name without overrides → `UnknownModel`.
- Unknown name with full overrides → success (registry is optional when overrides are complete).

## HTTP Example (`examples/http_server.rs`)

Single-file axum server (~150 lines) showing how to wire `model-suggest` into a service.

```
POST /recommend
  body: { "prompt": "...", "models": [...], "options": {...} }
  resp: { "recommendations": [...] }

GET /models
  resp: { "models": [{ "name": "...", ... }, ...] }   // builtin_registry()

GET /health
  resp: { "status": "ok" }
```

LLM fallback in the example reads `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `MODEL_SUGGEST_FALLBACK_MODEL` from env. If `OPENAI_API_KEY` is unset the example skips fallback. The server listens on `0.0.0.0:8080`.

## Cargo.toml

```toml
[package]
name = "model-suggest"
version = "0.1.0"
edition = "2021"

[dependencies]
serde       = { version = "1", features = ["derive"] }
serde_json  = "1"
regex       = "1"
thiserror   = "1"
async-trait = "0.1"
reqwest     = { version = "0.12", features = ["json", "rustls-tls"], default-features = false }
tokio       = { version = "1", features = ["time"] }

[dev-dependencies]
tokio              = { version = "1", features = ["full"] }
axum               = "0.7"
tower              = "0.5"
tracing            = "0.1"
tracing-subscriber = "0.3"

[[example]]
name = "http_server"
path = "examples/http_server.rs"
```

The crate itself does not require a specific async runtime. `tokio::time::timeout` is used only to bound LLM fallback latency. The example pulls in the full tokio runtime and axum.

## Open Questions for v0.2+

These are intentionally out of scope for v0.1 but recorded so we can revisit:
- Online learning loop (log accepted vs realised model performance).
- Embedding-based historical similarity (when we have signal data to seed it).
- Pluggable token-counters per model family (instead of word-count heuristic).
- Streaming / partial recommendation for very large candidate sets.
