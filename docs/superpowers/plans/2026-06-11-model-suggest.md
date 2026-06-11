# model-suggest v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `model-suggest` Rust library — given a prompt and a list of candidate models, returns the recommended order favoring "good enough" quality at the lowest cost. Includes an axum HTTP example.

**Architecture:** A single crate. Pipeline is `resolve → heuristic classify → preliminary score → (optional LLM fallback re-classify + re-score) → rank`. The LLM fallback is opt-in through `RecommendOptions.llm_fallback`. Scoring is a pure function of `(PromptAnalysis, candidates, options)`.

**Tech Stack:** Rust 2021 / serde / regex / thiserror / async-trait / reqwest (rustls) / tokio time. Example uses axum + full tokio.

**Spec:** `docs/superpowers/specs/2026-06-11-model-suggest-design.md`

---

## File Map

| Path | Responsibility |
|---|---|
| `Cargo.toml` | Package, deps, example wiring |
| `.gitignore` | Standard Rust ignores |
| `src/lib.rs` | Module declarations + public re-exports |
| `src/types.rs` | All public data types (`TaskType`, `Difficulty`, `ModelInfo`, …) |
| `src/error.rs` | `RecommendError`, `ClassifierError` |
| `src/registry.rs` | `builtin_registry()` returning `&'static BTreeMap<String, ModelInfo>` |
| `src/classifier/mod.rs` | Module declaration + re-exports |
| `src/classifier/heuristic.rs` | Rule-based prompt classification (task, difficulty, tokens, confidence) |
| `src/classifier/llm.rs` | `LlmClassifier` trait + `OpenAiClassifier` default impl |
| `src/scorer.rs` | `resolve_models`, `quality`, cost, normalisation, `rank` |
| `src/api.rs` | `pub async fn recommend(...)` — validation + orchestration |
| `tests/integration.rs` | End-to-end coverage with mock classifier |
| `tests/golden_prompts.rs` | Data-driven heuristic golden test |
| `tests/data/golden_prompts.json` | Locked heuristic expectations |
| `examples/http_server.rs` | axum demo binary |

---

## Task 1: Project Scaffolding

**Files:**
- Create: `/Users/dm4/work/secondstate/model-suggest/Cargo.toml`
- Create: `/Users/dm4/work/secondstate/model-suggest/.gitignore`
- Create: `/Users/dm4/work/secondstate/model-suggest/src/lib.rs`

- [ ] **Step 1: Write `.gitignore`**

```gitignore
/target
**/*.rs.bk
Cargo.lock
```

- [ ] **Step 2: Write `Cargo.toml`**

```toml
[package]
name = "model-suggest"
version = "0.1.0"
edition = "2021"
description = "Rank candidate LLMs against a prompt by quality vs cost."
license = "MIT OR Apache-2.0"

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

- [ ] **Step 3: Write `src/lib.rs`** (placeholder so build succeeds)

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.
```

- [ ] **Step 4: Verify it builds**

Run: `cargo build`
Expected: compiles cleanly, no warnings.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml .gitignore src/lib.rs
git commit -m "chore: project scaffolding for model-suggest crate"
```

---

## Task 2: Core Enums

**Files:**
- Create: `src/types.rs`
- Modify: `src/lib.rs` — add `pub mod types;`

- [ ] **Step 1: Write the failing test in `src/types.rs`**

```rust
//! Public data types.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskType {
    Code,
    Reasoning,
    Chat,
    Translation,
    Summarization,
    Creative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisSource {
    Heuristic,
    LlmFallback,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_type_serializes_snake_case() {
        let json = serde_json::to_string(&TaskType::Code).unwrap();
        assert_eq!(json, "\"code\"");
    }

    #[test]
    fn difficulty_round_trip() {
        let d = Difficulty::Hard;
        let json = serde_json::to_string(&d).unwrap();
        let parsed: Difficulty = serde_json::from_str(&json).unwrap();
        assert_eq!(d, parsed);
    }

    #[test]
    fn analysis_source_serializes_snake_case() {
        let json = serde_json::to_string(&AnalysisSource::LlmFallback).unwrap();
        assert_eq!(json, "\"llm_fallback\"");
    }
}
```

- [ ] **Step 2: Wire the module into `src/lib.rs`**

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.

pub mod types;
```

- [ ] **Step 3: Run tests, expect pass**

Run: `cargo test --lib types::tests`
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
git add src/types.rs src/lib.rs
git commit -m "feat: add TaskType, Difficulty, AnalysisSource enums"
```

---

## Task 3: Model Info & Specs

**Files:**
- Modify: `src/types.rs` — append

- [ ] **Step 1: Add the failing tests at the bottom of `src/types.rs` (inside the `mod tests` block)**

```rust
    #[test]
    fn model_info_serializes_with_task_scores() {
        let mut scores = std::collections::BTreeMap::new();
        scores.insert(TaskType::Code, 0.85);
        let m = ModelInfo {
            name: "demo".into(),
            input_cost_per_mtok: 1.0,
            output_cost_per_mtok: 2.0,
            context_window: 8192,
            task_scores: scores,
        };
        let json = serde_json::to_value(&m).unwrap();
        assert_eq!(json["name"], "demo");
        assert_eq!(json["task_scores"]["code"], 0.85);
    }

    #[test]
    fn model_spec_name_variant_round_trips() {
        let spec = ModelSpec::Name("gpt-x".into());
        let json = serde_json::to_string(&spec).unwrap();
        let back: ModelSpec = serde_json::from_str(&json).unwrap();
        assert!(matches!(back, ModelSpec::Name(ref n) if n == "gpt-x"));
    }

    #[test]
    fn model_spec_with_overrides_round_trips() {
        let spec = ModelSpec::WithOverrides {
            name: "gpt-x".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.5),
                output_cost_per_mtok: None,
                context_window: None,
                task_scores: None,
            },
        };
        let json = serde_json::to_string(&spec).unwrap();
        let back: ModelSpec = serde_json::from_str(&json).unwrap();
        match back {
            ModelSpec::WithOverrides { name, overrides } => {
                assert_eq!(name, "gpt-x");
                assert_eq!(overrides.input_cost_per_mtok, Some(0.5));
            }
            _ => panic!("expected WithOverrides"),
        }
    }
```

- [ ] **Step 2: Run tests — expect compile failure (types not defined)**

Run: `cargo test --lib types::tests`
Expected: build error mentioning `ModelInfo`, `ModelSpec`, `ModelOverrides` not found.

- [ ] **Step 3: Add the type definitions above the `#[cfg(test)]` line in `src/types.rs`**

```rust
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub input_cost_per_mtok: f64,
    pub output_cost_per_mtok: f64,
    pub context_window: u32,
    pub task_scores: BTreeMap<TaskType, f32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelOverrides {
    #[serde(default)]
    pub input_cost_per_mtok: Option<f64>,
    #[serde(default)]
    pub output_cost_per_mtok: Option<f64>,
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub task_scores: Option<BTreeMap<TaskType, f32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSpec {
    Name(String),
    WithOverrides { name: String, overrides: ModelOverrides },
}
```

(Note: the existing `use serde::{Deserialize, Serialize};` at the top stays; this task only adds `use std::collections::BTreeMap;` plus the three types.)

- [ ] **Step 4: Run tests**

Run: `cargo test --lib types::tests`
Expected: all 6 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/types.rs
git commit -m "feat: add ModelInfo, ModelOverrides, ModelSpec"
```

---

## Task 4: PromptAnalysis & Recommendation

**Files:**
- Modify: `src/types.rs`

- [ ] **Step 1: Add the failing tests inside the existing `mod tests` block**

```rust
    #[test]
    fn prompt_analysis_serializes_snake_case_source() {
        let a = PromptAnalysis {
            task_type: TaskType::Reasoning,
            difficulty: Difficulty::Medium,
            estimated_input_tokens: 100,
            estimated_output_tokens: 200,
            confidence: 0.8,
            source: AnalysisSource::Heuristic,
        };
        let json = serde_json::to_value(&a).unwrap();
        assert_eq!(json["task_type"], "reasoning");
        assert_eq!(json["source"], "heuristic");
    }

    #[test]
    fn recommendation_round_trip() {
        let r = Recommendation {
            name: "gpt-x".into(),
            score: 0.7,
            quality_score: 0.8,
            estimated_cost_usd: 0.01,
            reasoning: "demo".into(),
        };
        let json = serde_json::to_string(&r).unwrap();
        let back: Recommendation = serde_json::from_str(&json).unwrap();
        assert_eq!(back.name, "gpt-x");
        assert!((back.score - 0.7).abs() < 1e-6);
    }
```

- [ ] **Step 2: Run — expect failure**

Run: `cargo test --lib types::tests`
Expected: build error for `PromptAnalysis`, `Recommendation`.

- [ ] **Step 3: Add the type definitions to `src/types.rs`**

```rust
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptAnalysis {
    pub task_type: TaskType,
    pub difficulty: Difficulty,
    pub estimated_input_tokens: u32,
    pub estimated_output_tokens: u32,
    pub confidence: f32,
    pub source: AnalysisSource,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recommendation {
    pub name: String,
    pub score: f32,
    pub quality_score: f32,
    pub estimated_cost_usd: f64,
    pub reasoning: String,
}
```

- [ ] **Step 4: Run tests**

Run: `cargo test --lib types::tests`
Expected: all 8 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/types.rs
git commit -m "feat: add PromptAnalysis and Recommendation types"
```

---

## Task 5: RecommendOptions + Default

**Files:**
- Modify: `src/types.rs`

- [ ] **Step 1: Add the failing tests inside `mod tests`**

```rust
    #[test]
    fn recommend_options_default_values() {
        let opts = RecommendOptions::default();
        assert!((opts.quality_weight - 0.5).abs() < 1e-6);
        assert!((opts.confidence_threshold - 0.6).abs() < 1e-6);
        assert!((opts.close_call_gap - 0.05).abs() < 1e-6);
        assert!(opts.llm_fallback.is_none());
    }
```

- [ ] **Step 2: Run — expect failure**

Run: `cargo test --lib types::tests::recommend_options_default_values`
Expected: build error.

- [ ] **Step 3: Add the type to `src/types.rs`**

Place after the other types:

```rust
use crate::classifier::llm::LlmClassifier;

pub struct RecommendOptions {
    pub quality_weight: f32,
    pub confidence_threshold: f32,
    pub close_call_gap: f32,
    pub llm_fallback: Option<Box<dyn LlmClassifier>>,
}

impl Default for RecommendOptions {
    fn default() -> Self {
        Self {
            quality_weight: 0.5,
            confidence_threshold: 0.6,
            close_call_gap: 0.05,
            llm_fallback: None,
        }
    }
}

impl std::fmt::Debug for RecommendOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecommendOptions")
            .field("quality_weight", &self.quality_weight)
            .field("confidence_threshold", &self.confidence_threshold)
            .field("close_call_gap", &self.close_call_gap)
            .field("llm_fallback", &self.llm_fallback.is_some())
            .finish()
    }
}
```

- [ ] **Step 4: Add a stub `classifier` module so the import compiles**

Modify `src/lib.rs` to declare the new module:

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.

pub mod classifier;
pub mod types;
```

Create `src/classifier/mod.rs`:

```rust
pub mod llm;
```

Create `src/classifier/llm.rs` with just the trait stub:

```rust
use crate::types::PromptAnalysis;
use async_trait::async_trait;

#[derive(Debug, thiserror::Error)]
pub enum ClassifierError {
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("invalid LLM response: {0}")]
    InvalidResponse(String),
    #[error("LLM call timed out")]
    Timeout,
}

#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}
```

(Note: `ClassifierError` lives here for now; we'll move it to `error.rs` in Task 6 along with `RecommendError`. Trait stub first because `RecommendOptions` references it.)

- [ ] **Step 5: Run tests**

Run: `cargo test --lib types::tests::recommend_options_default_values`
Expected: pass.

Run: `cargo test --lib`
Expected: all 9 tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/types.rs src/lib.rs src/classifier
git commit -m "feat: add RecommendOptions and LlmClassifier trait stub"
```

---

## Task 6: RecommendError

**Files:**
- Create: `src/error.rs`
- Modify: `src/lib.rs` — add `pub mod error;`
- Modify: `src/classifier/llm.rs` — move `ClassifierError` to `error.rs`

- [ ] **Step 1: Write the failing test in `src/error.rs`**

```rust
//! Error types.

use thiserror::Error;

#[derive(Debug, Error)]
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

#[derive(Debug, Error)]
pub enum ClassifierError {
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("invalid LLM response: {0}")]
    InvalidResponse(String),
    #[error("LLM call timed out")]
    Timeout,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommend_error_display_unknown_model() {
        let e = RecommendError::UnknownModel { name: "x".into() };
        assert_eq!(format!("{e}"), "model 'x' not in registry and no overrides provided");
    }

    #[test]
    fn recommend_error_display_invalid_weight() {
        let e = RecommendError::InvalidQualityWeight(1.5);
        assert!(format!("{e}").contains("1.5"));
    }

    #[test]
    fn classifier_error_display_timeout() {
        let e = ClassifierError::Timeout;
        assert_eq!(format!("{e}"), "LLM call timed out");
    }
}
```

- [ ] **Step 2: Wire the module in `src/lib.rs`**

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.

pub mod classifier;
pub mod error;
pub mod types;
```

- [ ] **Step 3: Remove duplicate `ClassifierError` from `src/classifier/llm.rs` and re-export from `error.rs`**

Replace `src/classifier/llm.rs` with:

```rust
use crate::error::ClassifierError;
use crate::types::PromptAnalysis;
use async_trait::async_trait;

#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}
```

- [ ] **Step 4: Run tests**

Run: `cargo test --lib`
Expected: all tests pass (9 types tests + 3 error tests = 12).

- [ ] **Step 5: Commit**

```bash
git add src/error.rs src/lib.rs src/classifier/llm.rs
git commit -m "feat: add RecommendError and consolidate errors in error.rs"
```

---

## Task 7: Built-in Registry

**Files:**
- Create: `src/registry.rs`
- Modify: `src/lib.rs` — add `pub mod registry;`

- [ ] **Step 1: Write the failing test in `src/registry.rs`**

```rust
//! Built-in model registry.
//!
//! Data is shipped at compile time. Scores are best-effort approximations
//! based on publicly available benchmarks at the time of writing and should
//! be overridden via `ModelSpec::WithOverrides` for precision use cases.

use crate::types::{ModelInfo, TaskType};
use std::collections::BTreeMap;
use std::sync::LazyLock;

static REGISTRY: LazyLock<BTreeMap<String, ModelInfo>> = LazyLock::new(build);

pub fn builtin_registry() -> &'static BTreeMap<String, ModelInfo> {
    &REGISTRY
}

fn build() -> BTreeMap<String, ModelInfo> {
    let mut r = BTreeMap::new();

    insert(&mut r, ModelInfo {
        name: "gpt-5".into(),
        input_cost_per_mtok: 1.25,
        output_cost_per_mtok: 10.0,
        context_window: 400_000,
        task_scores: scores(&[
            (TaskType::Code, 0.90),
            (TaskType::Reasoning, 0.92),
            (TaskType::Chat, 0.90),
            (TaskType::Translation, 0.88),
            (TaskType::Summarization, 0.90),
            (TaskType::Creative, 0.88),
        ]),
    });

    insert(&mut r, ModelInfo {
        name: "claude-sonnet-4-6".into(),
        input_cost_per_mtok: 3.0,
        output_cost_per_mtok: 15.0,
        context_window: 200_000,
        task_scores: scores(&[
            (TaskType::Code, 0.92),
            (TaskType::Reasoning, 0.90),
            (TaskType::Chat, 0.90),
            (TaskType::Translation, 0.85),
            (TaskType::Summarization, 0.88),
            (TaskType::Creative, 0.86),
        ]),
    });

    insert(&mut r, ModelInfo {
        name: "claude-haiku-4-5".into(),
        input_cost_per_mtok: 1.0,
        output_cost_per_mtok: 5.0,
        context_window: 200_000,
        task_scores: scores(&[
            (TaskType::Code, 0.72),
            (TaskType::Reasoning, 0.70),
            (TaskType::Chat, 0.80),
            (TaskType::Translation, 0.75),
            (TaskType::Summarization, 0.78),
            (TaskType::Creative, 0.74),
        ]),
    });

    insert(&mut r, ModelInfo {
        name: "gemini-2.5-pro".into(),
        input_cost_per_mtok: 1.25,
        output_cost_per_mtok: 10.0,
        context_window: 1_000_000,
        task_scores: scores(&[
            (TaskType::Code, 0.85),
            (TaskType::Reasoning, 0.88),
            (TaskType::Chat, 0.86),
            (TaskType::Translation, 0.88),
            (TaskType::Summarization, 0.90),
            (TaskType::Creative, 0.82),
        ]),
    });

    insert(&mut r, ModelInfo {
        name: "qwen3-coder-30b".into(),
        input_cost_per_mtok: 0.20,
        output_cost_per_mtok: 0.60,
        context_window: 131_072,
        task_scores: scores(&[
            (TaskType::Code, 0.82),
            (TaskType::Reasoning, 0.72),
            (TaskType::Chat, 0.70),
            (TaskType::Translation, 0.62),
            (TaskType::Summarization, 0.68),
            (TaskType::Creative, 0.60),
        ]),
    });

    r
}

fn insert(map: &mut BTreeMap<String, ModelInfo>, info: ModelInfo) {
    map.insert(info.name.clone(), info);
}

fn scores(pairs: &[(TaskType, f32)]) -> BTreeMap<TaskType, f32> {
    pairs.iter().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_known_models() {
        let r = builtin_registry();
        assert!(r.contains_key("gpt-5"));
        assert!(r.contains_key("claude-haiku-4-5"));
        assert!(r.contains_key("qwen3-coder-30b"));
    }

    #[test]
    fn registry_scores_in_range() {
        for m in builtin_registry().values() {
            for s in m.task_scores.values() {
                assert!((0.0..=1.0).contains(s), "score out of range for {}: {s}", m.name);
            }
        }
    }

    #[test]
    fn registry_has_all_task_types() {
        for m in builtin_registry().values() {
            assert_eq!(m.task_scores.len(), 6, "{} missing task scores", m.name);
        }
    }

    #[test]
    fn registry_returns_same_static_reference() {
        let a = builtin_registry() as *const _;
        let b = builtin_registry() as *const _;
        assert_eq!(a, b);
    }
}
```

- [ ] **Step 2: Wire module**

Modify `src/lib.rs`:

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.

pub mod classifier;
pub mod error;
pub mod registry;
pub mod types;
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib registry::tests`
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
git add src/registry.rs src/lib.rs
git commit -m "feat: add builtin model registry"
```

---

## Task 8: Model Resolution Helper

**Files:**
- Create: `src/scorer.rs`
- Modify: `src/lib.rs` — add `pub mod scorer;`

This task adds only `resolve_models`. The scoring functions follow in later tasks.

- [ ] **Step 1: Write the failing test in `src/scorer.rs`**

```rust
//! Resolution + scoring + ranking.

use crate::error::RecommendError;
use crate::registry::builtin_registry;
use crate::types::{ModelInfo, ModelOverrides, ModelSpec};
use std::collections::BTreeMap;

pub fn resolve_models(specs: &[ModelSpec]) -> Result<Vec<ModelInfo>, RecommendError> {
    if specs.is_empty() {
        return Err(RecommendError::EmptyCandidates);
    }
    let registry = builtin_registry();
    specs.iter().map(|s| resolve_one(s, registry)).collect()
}

fn resolve_one(
    spec: &ModelSpec,
    registry: &BTreeMap<String, ModelInfo>,
) -> Result<ModelInfo, RecommendError> {
    match spec {
        ModelSpec::Name(name) => registry
            .get(name)
            .cloned()
            .ok_or_else(|| RecommendError::UnknownModel { name: name.clone() }),
        ModelSpec::WithOverrides { name, overrides } => {
            let base = registry.get(name).cloned();
            apply_overrides(name, base, overrides)
        }
    }
}

fn apply_overrides(
    name: &str,
    base: Option<ModelInfo>,
    o: &ModelOverrides,
) -> Result<ModelInfo, RecommendError> {
    let mut info = match base {
        Some(b) => b,
        None => {
            let required_complete = o.input_cost_per_mtok.is_some()
                && o.output_cost_per_mtok.is_some()
                && o.task_scores.is_some();
            if !required_complete {
                return Err(RecommendError::UnknownModel { name: name.to_string() });
            }
            ModelInfo {
                name: name.to_string(),
                input_cost_per_mtok: 0.0,
                output_cost_per_mtok: 0.0,
                context_window: o.context_window.unwrap_or(0),
                task_scores: BTreeMap::new(),
            }
        }
    };
    if let Some(v) = o.input_cost_per_mtok { info.input_cost_per_mtok = v; }
    if let Some(v) = o.output_cost_per_mtok { info.output_cost_per_mtok = v; }
    if let Some(v) = o.context_window { info.context_window = v; }
    if let Some(ref v) = o.task_scores { info.task_scores = v.clone(); }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TaskType;

    #[test]
    fn empty_list_returns_error() {
        let err = resolve_models(&[]).unwrap_err();
        assert!(matches!(err, RecommendError::EmptyCandidates));
    }

    #[test]
    fn unknown_name_without_overrides_returns_error() {
        let err = resolve_models(&[ModelSpec::Name("does-not-exist".into())]).unwrap_err();
        assert!(matches!(err, RecommendError::UnknownModel { ref name } if name == "does-not-exist"));
    }

    #[test]
    fn known_name_resolves_from_registry() {
        let r = resolve_models(&[ModelSpec::Name("gpt-5".into())]).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].name, "gpt-5");
        assert!(r[0].task_scores.contains_key(&TaskType::Code));
    }

    #[test]
    fn overrides_apply_to_registry_entry() {
        let spec = ModelSpec::WithOverrides {
            name: "gpt-5".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.01),
                output_cost_per_mtok: None,
                context_window: None,
                task_scores: None,
            },
        };
        let r = resolve_models(&[spec]).unwrap();
        assert!((r[0].input_cost_per_mtok - 0.01).abs() < 1e-9);
        assert!(r[0].output_cost_per_mtok > 0.0); // untouched
    }

    #[test]
    fn full_overrides_resolve_unknown_name() {
        let mut ts = BTreeMap::new();
        ts.insert(TaskType::Chat, 0.5);
        let spec = ModelSpec::WithOverrides {
            name: "custom-x".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.1),
                output_cost_per_mtok: Some(0.2),
                context_window: Some(8192),
                task_scores: Some(ts),
            },
        };
        let r = resolve_models(&[spec]).unwrap();
        assert_eq!(r[0].name, "custom-x");
        assert!((r[0].input_cost_per_mtok - 0.1).abs() < 1e-9);
    }

    #[test]
    fn partial_overrides_on_unknown_name_errors() {
        let spec = ModelSpec::WithOverrides {
            name: "custom-x".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.1),
                output_cost_per_mtok: None,
                context_window: None,
                task_scores: None,
            },
        };
        let err = resolve_models(&[spec]).unwrap_err();
        assert!(matches!(err, RecommendError::UnknownModel { ref name } if name == "custom-x"));
    }
}
```

- [ ] **Step 2: Wire module**

Modify `src/lib.rs`:

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.

pub mod classifier;
pub mod error;
pub mod registry;
pub mod scorer;
pub mod types;
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib scorer::tests`
Expected: 6 passed.

- [ ] **Step 4: Commit**

```bash
git add src/scorer.rs src/lib.rs
git commit -m "feat: add resolve_models with override merging"
```

---

## Task 9: Heuristic — Task Type Classification

**Files:**
- Create: `src/classifier/heuristic.rs`
- Modify: `src/classifier/mod.rs` — add `pub mod heuristic;`

- [ ] **Step 1: Write the failing test in `src/classifier/heuristic.rs`**

```rust
//! Rule-based prompt classifier.

use crate::types::TaskType;
use regex::Regex;
use std::sync::LazyLock;

static RE_CODE_FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"```").unwrap());
static RE_CODE_KEYWORDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(function|class|impl|struct|def|fn|implement|refactor|debug|stack trace|compile|cargo|npm|pip)\b").unwrap()
});
static RE_TRANSLATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(translate|translation)\b|翻譯|翻译").unwrap()
});
static RE_SUMMARIZATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(summarize|summary|tl;dr|tldr|key points|recap)\b|摘要|總結").unwrap()
});
static RE_CREATIVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(story|poem|haiku|novel|creative|fiction|character|plot|lyrics)\b|故事|詩").unwrap()
});
static RE_REASONING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(prove|derive|step by step|reasoning|why|explain how|solve|calculate)\b|[=∑∫∂√≤≥≠±×÷]|\bx\^[0-9]").unwrap()
});

/// Returns the inferred task type and the total signal strength
/// (sum of weighted regex hits) for the winning task.
pub fn classify_task_type(prompt: &str) -> (TaskType, u32) {
    let mut votes = [0u32; 6];

    if RE_CODE_FENCE.is_match(prompt) { votes[TaskType::Code as usize] += 2; }
    if RE_CODE_KEYWORDS.is_match(prompt) { votes[TaskType::Code as usize] += 1; }

    if RE_TRANSLATION.is_match(prompt) { votes[TaskType::Translation as usize] += 2; }
    if RE_SUMMARIZATION.is_match(prompt) { votes[TaskType::Summarization as usize] += 2; }
    if RE_CREATIVE.is_match(prompt) { votes[TaskType::Creative as usize] += 2; }
    if RE_REASONING.is_match(prompt) { votes[TaskType::Reasoning as usize] += 1; }

    let (idx, &count) = votes.iter().enumerate().max_by_key(|(_, c)| *c).unwrap();
    if count == 0 {
        (TaskType::Chat, 0)
    } else {
        (index_to_task(idx), count)
    }
}

fn index_to_task(i: usize) -> TaskType {
    match i {
        0 => TaskType::Code,
        1 => TaskType::Reasoning,
        2 => TaskType::Chat,
        3 => TaskType::Translation,
        4 => TaskType::Summarization,
        5 => TaskType::Creative,
        _ => TaskType::Chat,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_code_from_fence() {
        let (t, s) = classify_task_type("Please optimize: ```rust fn x() {} ```");
        assert_eq!(t, TaskType::Code);
        assert!(s >= 2);
    }

    #[test]
    fn detects_code_from_keyword() {
        let (t, _) = classify_task_type("Implement a function in Python that sorts a list");
        assert_eq!(t, TaskType::Code);
    }

    #[test]
    fn detects_translation_english() {
        let (t, _) = classify_task_type("Translate this paragraph to French");
        assert_eq!(t, TaskType::Translation);
    }

    #[test]
    fn detects_translation_chinese() {
        let (t, _) = classify_task_type("把這段翻譯成日文");
        assert_eq!(t, TaskType::Translation);
    }

    #[test]
    fn detects_summarization() {
        let (t, _) = classify_task_type("Give me a tl;dr of this article");
        assert_eq!(t, TaskType::Summarization);
    }

    #[test]
    fn detects_creative() {
        let (t, _) = classify_task_type("Write a short story about a robot");
        assert_eq!(t, TaskType::Creative);
    }

    #[test]
    fn detects_reasoning() {
        let (t, _) = classify_task_type("Solve x^2 = 16 step by step");
        assert_eq!(t, TaskType::Reasoning);
    }

    #[test]
    fn defaults_to_chat() {
        let (t, signals) = classify_task_type("Hi there, how are you today?");
        assert_eq!(t, TaskType::Chat);
        assert_eq!(signals, 0);
    }
}
```

- [ ] **Step 2: Wire module**

Modify `src/classifier/mod.rs`:

```rust
pub mod heuristic;
pub mod llm;
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib classifier::heuristic`
Expected: 8 passed.

- [ ] **Step 4: Commit**

```bash
git add src/classifier/heuristic.rs src/classifier/mod.rs
git commit -m "feat: heuristic task-type classification"
```

---

## Task 10: Heuristic — Difficulty Classification

**Files:**
- Modify: `src/classifier/heuristic.rs`

- [ ] **Step 1: Add the failing tests inside the existing `mod tests` block**

```rust
    #[test]
    fn short_simple_prompt_is_easy() {
        let d = classify_difficulty("What is 2+2?");
        assert_eq!(d, Difficulty::Easy);
    }

    #[test]
    fn long_prompt_is_at_least_medium() {
        let p = "Please ".repeat(200);
        let d = classify_difficulty(&p);
        assert!(matches!(d, Difficulty::Medium | Difficulty::Hard));
    }

    #[test]
    fn multistep_prompt_is_hard() {
        let p = "First, parse the file. Then, group records. \
                 And then, summarize the differences. Finally, write a report.";
        let d = classify_difficulty(p);
        assert_eq!(d, Difficulty::Hard);
    }

    #[test]
    fn math_prompt_is_hard() {
        let d = classify_difficulty("Prove that ∑(1/n^2) converges to π^2/6");
        assert_eq!(d, Difficulty::Hard);
    }
```

Add at the top:

```rust
use crate::types::Difficulty;
```

(Or import inside the test module via `use super::*;` — already in place.)

- [ ] **Step 2: Add the `classify_difficulty` implementation**

```rust
static RE_MULTISTEP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(first|then|next|finally|step \d|and then)\b").unwrap()
});
static RE_MATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[=∑∫∂√≤≥≠±×÷π]|\bx\^[0-9]").unwrap()
});

pub fn classify_difficulty(prompt: &str) -> crate::types::Difficulty {
    use crate::types::Difficulty::*;

    let len = prompt.chars().count();
    let multistep_hits = RE_MULTISTEP.find_iter(prompt).count();
    let has_math = RE_MATH.is_match(prompt);
    let has_code = RE_CODE_FENCE.is_match(prompt);

    let mut score: i32 = 0;
    if len > 800 { score += 2; }
    else if len > 200 { score += 1; }
    if multistep_hits >= 3 { score += 2; }
    else if multistep_hits >= 1 { score += 1; }
    if has_math { score += 2; }
    if has_code && len > 300 { score += 1; }

    if score >= 3 { Hard }
    else if score >= 1 { Medium }
    else { Easy }
}
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib classifier::heuristic`
Expected: 12 passed.

- [ ] **Step 4: Commit**

```bash
git add src/classifier/heuristic.rs
git commit -m "feat: heuristic difficulty classification"
```

---

## Task 11: Heuristic — Token Estimation

**Files:**
- Modify: `src/classifier/heuristic.rs`

- [ ] **Step 1: Add the failing tests inside `mod tests`**

```rust
    #[test]
    fn token_estimate_input_grows_with_words() {
        let short = estimate_tokens("hello world", TaskType::Chat);
        let long = estimate_tokens(&"hello world ".repeat(100), TaskType::Chat);
        assert!(long.0 > short.0);
    }

    #[test]
    fn token_estimate_translation_output_roughly_equals_input() {
        let p = "translate: ".to_string() + &"word ".repeat(50);
        let (inp, out) = estimate_tokens(&p, TaskType::Translation);
        let ratio = out as f32 / inp as f32;
        assert!((0.7..1.4).contains(&ratio), "ratio={ratio}");
    }

    #[test]
    fn token_estimate_summarization_output_smaller_than_input() {
        let (inp, out) = estimate_tokens(&"word ".repeat(400), TaskType::Summarization);
        assert!(out < inp / 2);
    }

    #[test]
    fn token_estimate_code_output_within_default_band() {
        let (_, out) = estimate_tokens("write a function", TaskType::Code);
        assert!((200..=800).contains(&out), "out={out}");
    }
```

- [ ] **Step 2: Add the implementation**

```rust
/// Returns `(estimated_input_tokens, estimated_output_tokens)`.
pub fn estimate_tokens(prompt: &str, task: TaskType) -> (u32, u32) {
    let words = prompt.split_whitespace().count();
    let input_tokens = ((words as f32) * 1.3).ceil() as u32;
    let input_tokens = input_tokens.max(1);
    let output_tokens = match task {
        TaskType::Translation => input_tokens,
        TaskType::Summarization => (input_tokens / 4).max(50),
        TaskType::Code => match input_tokens {
            0..=50 => 300,
            51..=200 => 500,
            _ => 800,
        },
        TaskType::Chat => 256,
        TaskType::Reasoning => 512,
        TaskType::Creative => 600,
    };
    (input_tokens, output_tokens)
}
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib classifier::heuristic`
Expected: 16 passed.

- [ ] **Step 4: Commit**

```bash
git add src/classifier/heuristic.rs
git commit -m "feat: heuristic token estimation"
```

---

## Task 12: Heuristic — Combined Classify

**Files:**
- Modify: `src/classifier/heuristic.rs`

- [ ] **Step 1: Add the failing test inside `mod tests`**

```rust
    #[test]
    fn classify_combines_into_analysis() {
        let analysis = classify("Translate this paragraph to French");
        assert_eq!(analysis.task_type, TaskType::Translation);
        assert!(analysis.confidence > 0.5);
        assert!(analysis.estimated_input_tokens > 0);
        assert!(matches!(analysis.source, crate::types::AnalysisSource::Heuristic));
    }

    #[test]
    fn classify_no_signals_has_low_confidence() {
        let analysis = classify("hi");
        assert_eq!(analysis.task_type, TaskType::Chat);
        assert!(analysis.confidence < 0.5);
    }

    #[test]
    fn classify_multiple_signals_has_high_confidence() {
        let p = "```python\ndef sort_list(items): pass\n```\n\
                 Implement this function and refactor the existing class.";
        let analysis = classify(p);
        assert_eq!(analysis.task_type, TaskType::Code);
        assert!(analysis.confidence >= 0.7, "got {}", analysis.confidence);
    }
```

- [ ] **Step 2: Add `classify()` implementation**

```rust
use crate::types::{AnalysisSource, PromptAnalysis};

pub fn classify(prompt: &str) -> PromptAnalysis {
    let (task_type, signal_strength) = classify_task_type(prompt);
    let difficulty = classify_difficulty(prompt);
    let (in_tokens, out_tokens) = estimate_tokens(prompt, task_type);
    let confidence = signals_to_confidence(signal_strength);
    PromptAnalysis {
        task_type,
        difficulty,
        estimated_input_tokens: in_tokens,
        estimated_output_tokens: out_tokens,
        confidence,
        source: AnalysisSource::Heuristic,
    }
}

fn signals_to_confidence(signal_strength: u32) -> f32 {
    // 0 signals → 0.3 (only the default Chat); each additional signal asymptotically increases confidence.
    if signal_strength == 0 { return 0.3; }
    let base = 0.55;
    let bump = 1.0 - (-(signal_strength as f32) * 0.6).exp();
    (base + 0.4 * bump).min(0.95)
}
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib classifier::heuristic`
Expected: 19 passed.

- [ ] **Step 4: Commit**

```bash
git add src/classifier/heuristic.rs
git commit -m "feat: combined heuristic classify() returning PromptAnalysis"
```

---

## Task 13: Scorer — Quality Function

**Files:**
- Modify: `src/scorer.rs`

- [ ] **Step 1: Add the failing tests inside `mod tests`**

```rust
    use crate::types::Difficulty;

    fn model_with_code_score(s: f32) -> ModelInfo {
        let mut ts = BTreeMap::new();
        ts.insert(TaskType::Code, s);
        ModelInfo {
            name: "m".into(),
            input_cost_per_mtok: 1.0,
            output_cost_per_mtok: 1.0,
            context_window: 1000,
            task_scores: ts,
        }
    }

    #[test]
    fn quality_above_floor_passes_through() {
        let m = model_with_code_score(0.9);
        let q = quality(&m, TaskType::Code, Difficulty::Hard);
        assert!((q - 0.9).abs() < 1e-6);
    }

    #[test]
    fn quality_below_floor_is_halved() {
        let m = model_with_code_score(0.7);
        let q = quality(&m, TaskType::Code, Difficulty::Hard); // floor 0.75
        assert!((q - 0.35).abs() < 1e-6);
    }

    #[test]
    fn quality_missing_task_score_is_zero() {
        let m = ModelInfo {
            name: "x".into(),
            input_cost_per_mtok: 0.0,
            output_cost_per_mtok: 0.0,
            context_window: 0,
            task_scores: BTreeMap::new(),
        };
        let q = quality(&m, TaskType::Code, Difficulty::Easy);
        assert_eq!(q, 0.0);
    }
```

- [ ] **Step 2: Add the implementation**

```rust
use crate::types::{Difficulty, TaskType};

pub fn quality(model: &ModelInfo, task: TaskType, difficulty: Difficulty) -> f32 {
    let base = model.task_scores.get(&task).copied().unwrap_or(0.0);
    let floor = match difficulty {
        Difficulty::Easy => 0.40,
        Difficulty::Medium => 0.60,
        Difficulty::Hard => 0.75,
    };
    if base >= floor { base } else { base * 0.5 }
}
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib scorer`
Expected: 9 passed (6 previous + 3 new).

- [ ] **Step 4: Commit**

```bash
git add src/scorer.rs
git commit -m "feat: quality function with difficulty-floor soft penalty"
```

---

## Task 14: Scorer — Cost Estimation & Normalisation

**Files:**
- Modify: `src/scorer.rs`

- [ ] **Step 1: Add the failing tests inside `mod tests`**

```rust
    #[test]
    fn est_cost_uses_per_mtok_pricing() {
        let m = ModelInfo {
            name: "m".into(),
            input_cost_per_mtok: 2.0,
            output_cost_per_mtok: 4.0,
            context_window: 0,
            task_scores: BTreeMap::new(),
        };
        let c = estimate_cost(&m, 1_000_000, 1_000_000);
        assert!((c - 6.0).abs() < 1e-9);
    }

    #[test]
    fn cost_norm_zero_for_uniform_costs() {
        let costs = [1.0, 1.0, 1.0];
        let n = cost_norm(&costs);
        for v in n {
            assert!((v - 0.0).abs() < 1e-9);
        }
    }

    #[test]
    fn cost_norm_maps_min_to_zero_max_to_one() {
        let costs = [0.5, 1.0, 2.0];
        let n = cost_norm(&costs);
        assert!((n[0] - 0.0).abs() < 1e-9);
        assert!((n[2] - 1.0).abs() < 1e-9);
        assert!(n[1] > 0.0 && n[1] < 1.0);
    }
```

- [ ] **Step 2: Add the implementations**

```rust
pub fn estimate_cost(model: &ModelInfo, in_tokens: u32, out_tokens: u32) -> f64 {
    let in_cost = in_tokens as f64 * model.input_cost_per_mtok / 1_000_000.0;
    let out_cost = out_tokens as f64 * model.output_cost_per_mtok / 1_000_000.0;
    in_cost + out_cost
}

pub fn cost_norm(costs: &[f64]) -> Vec<f64> {
    if costs.is_empty() { return Vec::new(); }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &c in costs {
        if c < min { min = c; }
        if c > max { max = c; }
    }
    if (max - min).abs() < 1e-12 {
        return vec![0.0; costs.len()];
    }
    costs.iter().map(|c| (c - min) / (max - min)).collect()
}
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib scorer`
Expected: 12 passed.

- [ ] **Step 4: Commit**

```bash
git add src/scorer.rs
git commit -m "feat: cost estimation and within-set normalization"
```

---

## Task 15: Scorer — rank() Combining Everything

**Files:**
- Modify: `src/scorer.rs`

- [ ] **Step 1: Add the failing tests inside `mod tests`**

```rust
    use crate::types::{AnalysisSource, PromptAnalysis, Recommendation};

    fn cheap_strong() -> ModelInfo {
        ModelInfo {
            name: "cheap_strong".into(),
            input_cost_per_mtok: 0.1,
            output_cost_per_mtok: 0.2,
            context_window: 1000,
            task_scores: [(TaskType::Code, 0.9)].into_iter().collect(),
        }
    }

    fn expensive_strong() -> ModelInfo {
        ModelInfo {
            name: "expensive_strong".into(),
            input_cost_per_mtok: 10.0,
            output_cost_per_mtok: 20.0,
            context_window: 1000,
            task_scores: [(TaskType::Code, 0.95)].into_iter().collect(),
        }
    }

    fn cheap_weak() -> ModelInfo {
        ModelInfo {
            name: "cheap_weak".into(),
            input_cost_per_mtok: 0.1,
            output_cost_per_mtok: 0.2,
            context_window: 1000,
            task_scores: [(TaskType::Code, 0.5)].into_iter().collect(),
        }
    }

    fn analysis(task: TaskType, diff: Difficulty) -> PromptAnalysis {
        PromptAnalysis {
            task_type: task,
            difficulty: diff,
            estimated_input_tokens: 1000,
            estimated_output_tokens: 1000,
            confidence: 0.9,
            source: AnalysisSource::Heuristic,
        }
    }

    #[test]
    fn rank_quality_only_picks_strongest() {
        let models = vec![cheap_weak(), cheap_strong(), expensive_strong()];
        let r = rank(&models, &analysis(TaskType::Code, Difficulty::Medium), 1.0);
        assert_eq!(r[0].name, "expensive_strong");
    }

    #[test]
    fn rank_cost_only_picks_cheapest() {
        let models = vec![cheap_weak(), cheap_strong(), expensive_strong()];
        let r = rank(&models, &analysis(TaskType::Code, Difficulty::Medium), 0.0);
        // cheap_strong and cheap_weak have identical normalized cost (both 0.0); both > expensive
        assert!(r[0].name == "cheap_strong" || r[0].name == "cheap_weak");
        assert_eq!(r.last().unwrap().name, "expensive_strong");
    }

    #[test]
    fn rank_balanced_favours_cheap_strong() {
        let models = vec![cheap_weak(), cheap_strong(), expensive_strong()];
        let r = rank(&models, &analysis(TaskType::Code, Difficulty::Medium), 0.5);
        assert_eq!(r[0].name, "cheap_strong");
    }

    #[test]
    fn rank_below_floor_still_returns_ordered_list() {
        let models = vec![cheap_weak()]; // 0.5 vs floor 0.75 (Hard)
        let r = rank(&models, &analysis(TaskType::Code, Difficulty::Hard), 0.5);
        assert_eq!(r.len(), 1);
        assert!(r[0].reasoning.contains("quality may be insufficient"));
    }

    #[test]
    fn rank_single_candidate_has_zero_cost_norm() {
        let models = vec![cheap_strong()];
        let r = rank(&models, &analysis(TaskType::Code, Difficulty::Easy), 0.5);
        assert_eq!(r.len(), 1);
        // score = 0.5 * 0.9 - 0.5 * 0 = 0.45
        assert!((r[0].score - 0.45).abs() < 1e-6);
    }
```

- [ ] **Step 2: Add the implementation**

```rust
pub fn rank(models: &[ModelInfo], analysis: &PromptAnalysis, quality_weight: f32) -> Vec<Recommendation> {
    let qualities: Vec<f32> = models
        .iter()
        .map(|m| quality(m, analysis.task_type, analysis.difficulty))
        .collect();
    let base_qualities: Vec<f32> = models
        .iter()
        .map(|m| m.task_scores.get(&analysis.task_type).copied().unwrap_or(0.0))
        .collect();
    let costs: Vec<f64> = models
        .iter()
        .map(|m| estimate_cost(m, analysis.estimated_input_tokens, analysis.estimated_output_tokens))
        .collect();
    let costs_norm = cost_norm(&costs);

    let floor = match analysis.difficulty {
        Difficulty::Easy => 0.40,
        Difficulty::Medium => 0.60,
        Difficulty::Hard => 0.75,
    };

    let mut out: Vec<Recommendation> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let q = qualities[i];
            let cn = costs_norm[i];
            let score = quality_weight * q - (1.0 - quality_weight) * cn as f32;
            let reasoning = compose_reasoning(
                base_qualities[i],
                floor,
                analysis.task_type,
                analysis.difficulty,
                costs[i],
                analysis.source,
            );
            Recommendation {
                name: m.name.clone(),
                score,
                quality_score: q,
                estimated_cost_usd: costs[i],
                reasoning,
            }
        })
        .collect();

    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    out
}

fn compose_reasoning(
    base_quality: f32,
    floor: f32,
    task: TaskType,
    difficulty: Difficulty,
    cost: f64,
    source: AnalysisSource,
) -> String {
    let mut parts = vec![format!(
        "task={task:?}, difficulty={difficulty:?}, quality={base_quality:.2}, est_cost=${cost:.4}"
    )];
    if base_quality < floor {
        parts.push("quality may be insufficient for this difficulty".to_string());
    }
    if matches!(source, AnalysisSource::LlmFallback) {
        parts.push("classification via LLM fallback".to_string());
    }
    parts.join("; ")
}
```

Add this import near the top of `scorer.rs`:

```rust
use crate::types::{AnalysisSource, PromptAnalysis, Recommendation};
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib scorer`
Expected: 17 passed.

- [ ] **Step 4: Commit**

```bash
git add src/scorer.rs
git commit -m "feat: rank() combining quality, cost and reasoning"
```

---

## Task 16: OpenAI-Compatible LLM Classifier (Pure Pieces)

**Files:**
- Modify: `src/classifier/llm.rs`

This task adds the pure functions for building the chat-completion request body and parsing its JSON response. The networked struct comes in the next step.

- [ ] **Step 1: Write the failing tests in `src/classifier/llm.rs`**

```rust
use crate::error::ClassifierError;
use crate::types::{AnalysisSource, Difficulty, PromptAnalysis, TaskType};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}

const SYSTEM_PROMPT: &str = r#"You are a prompt classifier. Reply with ONLY a JSON object:
{
  "task_type": one of ["code","reasoning","chat","translation","summarization","creative"],
  "difficulty": one of ["easy","medium","hard"],
  "estimated_input_tokens": integer,
  "estimated_output_tokens": integer,
  "confidence": number between 0 and 1
}
No prose, no markdown — just the JSON."#;

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f32,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct ChoiceMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct ParsedAnalysis {
    task_type: TaskType,
    difficulty: Difficulty,
    estimated_input_tokens: u32,
    estimated_output_tokens: u32,
    confidence: f32,
}

pub(crate) fn build_request_body(model: &str, prompt: &str) -> serde_json::Value {
    let req = ChatRequest {
        model,
        messages: vec![
            ChatMessage { role: "system", content: SYSTEM_PROMPT.into() },
            ChatMessage { role: "user", content: prompt.to_string() },
        ],
        temperature: 0.0,
    };
    serde_json::to_value(&req).unwrap()
}

pub(crate) fn parse_response(body: &str) -> Result<PromptAnalysis, ClassifierError> {
    let parsed: ChatResponse = serde_json::from_str(body)
        .map_err(|e| ClassifierError::InvalidResponse(format!("chat response: {e}")))?;
    let content = parsed
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| ClassifierError::InvalidResponse("no choices".into()))?
        .message
        .content;
    let analysis: ParsedAnalysis = serde_json::from_str(content.trim())
        .map_err(|e| ClassifierError::InvalidResponse(format!("inner json: {e}")))?;
    Ok(PromptAnalysis {
        task_type: analysis.task_type,
        difficulty: analysis.difficulty,
        estimated_input_tokens: analysis.estimated_input_tokens,
        estimated_output_tokens: analysis.estimated_output_tokens,
        confidence: analysis.confidence.clamp(0.0, 1.0),
        source: AnalysisSource::LlmFallback,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_body_contains_model_and_messages() {
        let body = build_request_body("gpt-x", "hello");
        assert_eq!(body["model"], "gpt-x");
        assert_eq!(body["messages"][1]["content"], "hello");
        assert_eq!(body["temperature"], 0.0);
    }

    #[test]
    fn parse_response_extracts_inner_json() {
        let raw = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "{\"task_type\":\"code\",\"difficulty\":\"medium\",\"estimated_input_tokens\":50,\"estimated_output_tokens\":300,\"confidence\":0.82}"
                }
            }]
        }"#;
        let a = parse_response(raw).unwrap();
        assert_eq!(a.task_type, TaskType::Code);
        assert_eq!(a.difficulty, Difficulty::Medium);
        assert_eq!(a.estimated_input_tokens, 50);
        assert!((a.confidence - 0.82).abs() < 1e-6);
        assert!(matches!(a.source, AnalysisSource::LlmFallback));
    }

    #[test]
    fn parse_response_rejects_garbage() {
        let raw = "not json at all";
        let err = parse_response(raw).unwrap_err();
        assert!(matches!(err, ClassifierError::InvalidResponse(_)));
    }

    #[test]
    fn parse_response_handles_no_choices() {
        let raw = r#"{"choices": []}"#;
        let err = parse_response(raw).unwrap_err();
        assert!(matches!(err, ClassifierError::InvalidResponse(_)));
    }

    #[test]
    fn parse_response_clamps_confidence() {
        let raw = r#"{
            "choices": [{"message": {"role":"assistant","content":"{\"task_type\":\"chat\",\"difficulty\":\"easy\",\"estimated_input_tokens\":10,\"estimated_output_tokens\":20,\"confidence\":1.7}"}}]
        }"#;
        let a = parse_response(raw).unwrap();
        assert!((a.confidence - 1.0).abs() < 1e-6);
    }
}
```

- [ ] **Step 2: Run tests**

Run: `cargo test --lib classifier::llm`
Expected: 5 passed.

- [ ] **Step 3: Commit**

```bash
git add src/classifier/llm.rs
git commit -m "feat: OpenAI-compatible request/response codec for LLM classifier"
```

---

## Task 17: OpenAI-Compatible LLM Classifier (Networked Impl)

**Files:**
- Modify: `src/classifier/llm.rs`

- [ ] **Step 1: Add `OpenAiClassifier` after the codec functions**

```rust
use std::time::Duration;

pub struct OpenAiClassifier {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    timeout: Duration,
}

impl OpenAiClassifier {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            timeout: Duration::from_secs(5),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

#[async_trait]
impl LlmClassifier for OpenAiClassifier {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError> {
        let body = build_request_body(&self.model, prompt);
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));

        let fut = async {
            let resp = self
                .client
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| ClassifierError::Http(e.to_string()))?;
            let status = resp.status();
            let text = resp.text().await.map_err(|e| ClassifierError::Http(e.to_string()))?;
            if !status.is_success() {
                return Err(ClassifierError::Http(format!("status {status}: {text}")));
            }
            parse_response(&text)
        };

        match tokio::time::timeout(self.timeout, fut).await {
            Ok(result) => result,
            Err(_) => Err(ClassifierError::Timeout),
        }
    }
}
```

(This task has no new unit test — the transport layer is exercised by the example smoke test. The codec is already covered.)

- [ ] **Step 2: Verify build**

Run: `cargo build --all-targets`
Expected: success, no warnings.

- [ ] **Step 3: Verify existing tests still pass**

Run: `cargo test --lib`
Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/classifier/llm.rs
git commit -m "feat: OpenAiClassifier networked LlmClassifier implementation"
```

---

## Task 18: Public API — recommend()

**Files:**
- Create: `src/api.rs`
- Modify: `src/lib.rs` — add `pub mod api;` plus re-exports

- [ ] **Step 1: Write the failing test in `src/api.rs`**

```rust
//! Top-level recommend() entry point.

use crate::classifier::heuristic;
use crate::error::RecommendError;
use crate::scorer::{rank, resolve_models};
use crate::types::{ModelSpec, Recommendation, RecommendOptions};

pub async fn recommend(
    prompt: &str,
    models: &[ModelSpec],
    options: &RecommendOptions,
) -> Result<Vec<Recommendation>, RecommendError> {
    validate(options)?;
    let candidates = resolve_models(models)?;

    let heuristic_analysis = heuristic::classify(prompt);
    let preliminary = rank(&candidates, &heuristic_analysis, options.quality_weight);

    let need_fallback = heuristic_analysis.confidence < options.confidence_threshold
        || is_close_call(&preliminary, options.close_call_gap);

    if !need_fallback {
        return Ok(preliminary);
    }

    match &options.llm_fallback {
        None => Ok(annotate(preliminary, "low confidence; no LLM fallback configured")),
        Some(classifier) => match classifier.classify(prompt).await {
            Ok(new_analysis) => Ok(rank(&candidates, &new_analysis, options.quality_weight)),
            Err(e) => Ok(annotate(
                preliminary,
                &format!("LLM fallback failed ({e}), used heuristic"),
            )),
        },
    }
}

fn validate(options: &RecommendOptions) -> Result<(), RecommendError> {
    if !(0.0..=1.0).contains(&options.quality_weight) {
        return Err(RecommendError::InvalidQualityWeight(options.quality_weight));
    }
    if !(0.0..=1.0).contains(&options.confidence_threshold) {
        return Err(RecommendError::InvalidConfidenceThreshold(options.confidence_threshold));
    }
    Ok(())
}

fn is_close_call(ranked: &[Recommendation], gap: f32) -> bool {
    if ranked.len() < 2 { return false; }
    (ranked[0].score - ranked[1].score) < gap
}

fn annotate(mut ranked: Vec<Recommendation>, note: &str) -> Vec<Recommendation> {
    for r in &mut ranked {
        r.reasoning.push_str("; ");
        r.reasoning.push_str(note);
    }
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn invalid_quality_weight_errors() {
        let opts = RecommendOptions { quality_weight: 1.5, ..Default::default() };
        let err = recommend("hi", &[ModelSpec::Name("gpt-5".into())], &opts).await.unwrap_err();
        assert!(matches!(err, RecommendError::InvalidQualityWeight(_)));
    }

    #[tokio::test]
    async fn invalid_confidence_threshold_errors() {
        let opts = RecommendOptions { confidence_threshold: -0.1, ..Default::default() };
        let err = recommend("hi", &[ModelSpec::Name("gpt-5".into())], &opts).await.unwrap_err();
        assert!(matches!(err, RecommendError::InvalidConfidenceThreshold(_)));
    }

    #[tokio::test]
    async fn empty_models_errors() {
        let opts = RecommendOptions::default();
        let err = recommend("hi", &[], &opts).await.unwrap_err();
        assert!(matches!(err, RecommendError::EmptyCandidates));
    }

    #[tokio::test]
    async fn unknown_model_errors() {
        let opts = RecommendOptions::default();
        let err = recommend("hi", &[ModelSpec::Name("ghost".into())], &opts).await.unwrap_err();
        assert!(matches!(err, RecommendError::UnknownModel { ref name } if name == "ghost"));
    }

    #[tokio::test]
    async fn happy_path_returns_ranked_list() {
        let opts = RecommendOptions::default();
        let models = vec![
            ModelSpec::Name("gpt-5".into()),
            ModelSpec::Name("claude-haiku-4-5".into()),
            ModelSpec::Name("qwen3-coder-30b".into()),
        ];
        let r = recommend("Translate this paragraph to French", &models, &opts).await.unwrap();
        assert_eq!(r.len(), 3);
        // First recommendation has the highest score
        assert!(r[0].score >= r[1].score);
        assert!(r[1].score >= r[2].score);
    }
}
```

- [ ] **Step 2: Wire module + re-export the public API in `src/lib.rs`**

```rust
//! model-suggest: rank candidate LLMs against a prompt by quality vs cost.

pub mod api;
pub mod classifier;
pub mod error;
pub mod registry;
pub mod scorer;
pub mod types;

pub use api::recommend;
pub use classifier::llm::{LlmClassifier, OpenAiClassifier};
pub use error::{ClassifierError, RecommendError};
pub use registry::builtin_registry;
pub use types::{
    AnalysisSource, Difficulty, ModelInfo, ModelOverrides, ModelSpec, PromptAnalysis,
    Recommendation, RecommendOptions, TaskType,
};
```

- [ ] **Step 3: Run tests**

Run: `cargo test --lib api`
Expected: 5 passed.

Run: `cargo test --lib`
Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/api.rs src/lib.rs
git commit -m "feat: public recommend() with validation, fallback and re-exports"
```

---

## Task 19: Integration Tests — Fallback Paths

**Files:**
- Create: `tests/integration.rs`

- [ ] **Step 1: Write the integration test file**

```rust
//! End-to-end coverage with a mock LlmClassifier.

use async_trait::async_trait;
use model_suggest::{
    recommend, AnalysisSource, ClassifierError, Difficulty, LlmClassifier, ModelSpec,
    PromptAnalysis, RecommendOptions, TaskType,
};

struct MockSucceedsAsCode {
    confidence: f32,
}

#[async_trait]
impl LlmClassifier for MockSucceedsAsCode {
    async fn classify(&self, _prompt: &str) -> Result<PromptAnalysis, ClassifierError> {
        Ok(PromptAnalysis {
            task_type: TaskType::Code,
            difficulty: Difficulty::Hard,
            estimated_input_tokens: 100,
            estimated_output_tokens: 500,
            confidence: self.confidence,
            source: AnalysisSource::LlmFallback,
        })
    }
}

struct MockAlwaysErrors;

#[async_trait]
impl LlmClassifier for MockAlwaysErrors {
    async fn classify(&self, _prompt: &str) -> Result<PromptAnalysis, ClassifierError> {
        Err(ClassifierError::Http("simulated".into()))
    }
}

#[tokio::test]
async fn fallback_triggers_on_low_confidence_and_reranks() {
    let opts = RecommendOptions {
        // Force a fallback trigger: heuristic for "hi" yields ~0.3 confidence, threshold 0.9
        confidence_threshold: 0.9,
        llm_fallback: Some(Box::new(MockSucceedsAsCode { confidence: 0.95 })),
        ..Default::default()
    };
    let models = vec![
        ModelSpec::Name("gpt-5".into()),
        ModelSpec::Name("qwen3-coder-30b".into()),
    ];
    let r = recommend("hi", &models, &opts).await.unwrap();
    assert_eq!(r.len(), 2);
    // The LLM fallback claimed Code/Hard; reasoning should mention the source label
    assert!(
        r.iter().any(|x| x.reasoning.contains("LLM fallback")),
        "expected at least one reasoning to mention LLM fallback: {:?}",
        r.iter().map(|x| &x.reasoning).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn fallback_failure_degrades_to_heuristic_with_note() {
    let opts = RecommendOptions {
        confidence_threshold: 0.9,
        llm_fallback: Some(Box::new(MockAlwaysErrors)),
        ..Default::default()
    };
    let models = vec![ModelSpec::Name("gpt-5".into())];
    let r = recommend("hi", &models, &opts).await.unwrap();
    assert_eq!(r.len(), 1);
    assert!(r[0].reasoning.contains("LLM fallback failed"));
}

#[tokio::test]
async fn no_fallback_configured_annotates_low_confidence() {
    let opts = RecommendOptions {
        confidence_threshold: 0.9,
        llm_fallback: None,
        ..Default::default()
    };
    let models = vec![ModelSpec::Name("gpt-5".into())];
    let r = recommend("hi", &models, &opts).await.unwrap();
    assert!(r[0].reasoning.contains("low confidence"));
}

#[tokio::test]
async fn quality_weight_zero_orders_by_cost() {
    let opts = RecommendOptions { quality_weight: 0.0, ..Default::default() };
    let models = vec![
        ModelSpec::Name("gpt-5".into()),
        ModelSpec::Name("qwen3-coder-30b".into()), // cheaper
    ];
    let r = recommend("Write a Python function to sort numbers", &models, &opts).await.unwrap();
    assert_eq!(r[0].name, "qwen3-coder-30b");
}

#[tokio::test]
async fn quality_weight_one_orders_by_quality() {
    let opts = RecommendOptions { quality_weight: 1.0, ..Default::default() };
    let models = vec![
        ModelSpec::Name("claude-haiku-4-5".into()),
        ModelSpec::Name("claude-sonnet-4-6".into()),
    ];
    let r = recommend("Implement a Rust function that ...", &models, &opts).await.unwrap();
    assert_eq!(r[0].name, "claude-sonnet-4-6");
}
```

- [ ] **Step 2: Run integration tests**

Run: `cargo test --test integration`
Expected: 5 passed.

- [ ] **Step 3: Commit**

```bash
git add tests/integration.rs
git commit -m "test: integration coverage with mock LlmClassifier"
```

---

## Task 20: Golden Prompts Test

**Files:**
- Create: `tests/data/golden_prompts.json`
- Create: `tests/golden_prompts.rs`

- [ ] **Step 1: Write the data file**

```json
[
  {
    "name": "rust_function",
    "prompt": "Implement a Rust function that returns the nth Fibonacci number.",
    "expected_task": "code",
    "expected_difficulty_min": "easy",
    "expected_difficulty_max": "medium"
  },
  {
    "name": "translate_paragraph",
    "prompt": "Translate the following paragraph into French: Hello world.",
    "expected_task": "translation",
    "expected_difficulty_min": "easy",
    "expected_difficulty_max": "medium"
  },
  {
    "name": "summarize_article",
    "prompt": "Give me a tl;dr of this article: <very long body that goes on and on with many sentences and details and explanation that really should be condensed substantially>",
    "expected_task": "summarization",
    "expected_difficulty_min": "easy",
    "expected_difficulty_max": "medium"
  },
  {
    "name": "creative_story",
    "prompt": "Write a short story about a curious robot exploring an abandoned space station.",
    "expected_task": "creative",
    "expected_difficulty_min": "easy",
    "expected_difficulty_max": "medium"
  },
  {
    "name": "math_reasoning",
    "prompt": "Prove that ∑(1/n^2) converges to π^2/6 step by step.",
    "expected_task": "reasoning",
    "expected_difficulty_min": "hard",
    "expected_difficulty_max": "hard"
  },
  {
    "name": "simple_chat",
    "prompt": "Hi there, how are you today?",
    "expected_task": "chat",
    "expected_difficulty_min": "easy",
    "expected_difficulty_max": "easy"
  },
  {
    "name": "multistep_pipeline",
    "prompt": "First, parse the file. Then, group records by customer. And then, summarize the differences. Finally, write a report.",
    "expected_task": "chat",
    "expected_difficulty_min": "hard",
    "expected_difficulty_max": "hard"
  }
]
```

- [ ] **Step 2: Write the test file**

```rust
//! Data-driven golden test for the heuristic classifier.

use model_suggest::{Difficulty, TaskType};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    prompt: String,
    expected_task: TaskType,
    expected_difficulty_min: Difficulty,
    expected_difficulty_max: Difficulty,
}

fn difficulty_to_int(d: Difficulty) -> i32 {
    match d {
        Difficulty::Easy => 0,
        Difficulty::Medium => 1,
        Difficulty::Hard => 2,
    }
}

#[test]
fn golden_prompts_classify_as_expected() {
    let raw = include_str!("data/golden_prompts.json");
    let cases: Vec<Case> = serde_json::from_str(raw).expect("valid JSON");

    let mut failures = Vec::new();
    for case in cases {
        let analysis = model_suggest::classifier::heuristic::classify(&case.prompt);
        if analysis.task_type != case.expected_task {
            failures.push(format!(
                "[{}] task mismatch: expected {:?}, got {:?}",
                case.name, case.expected_task, analysis.task_type
            ));
        }
        let actual = difficulty_to_int(analysis.difficulty);
        let lo = difficulty_to_int(case.expected_difficulty_min);
        let hi = difficulty_to_int(case.expected_difficulty_max);
        if actual < lo || actual > hi {
            failures.push(format!(
                "[{}] difficulty out of range: expected {:?}..={:?}, got {:?}",
                case.name, case.expected_difficulty_min, case.expected_difficulty_max, analysis.difficulty
            ));
        }
    }

    assert!(failures.is_empty(), "golden mismatches:\n{}", failures.join("\n"));
}
```

- [ ] **Step 3: Make the heuristic module public re-exports accessible**

Verify the test compiles. The test accesses `model_suggest::classifier::heuristic::classify` which requires the path to be public. The chain is `pub mod classifier;` in `lib.rs`, `pub mod heuristic;` in `classifier/mod.rs`, and `pub fn classify(...)` in `heuristic.rs` — already public. No code change needed.

- [ ] **Step 4: Run the golden test**

Run: `cargo test --test golden_prompts`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add tests/data/golden_prompts.json tests/golden_prompts.rs
git commit -m "test: golden prompts locking heuristic classification"
```

---

## Task 21: HTTP Example (axum)

**Files:**
- Create: `examples/http_server.rs`

- [ ] **Step 1: Write the example**

```rust
//! Minimal axum HTTP server exposing model-suggest.
//!
//! Run: `cargo run --example http_server`
//! Optional env: OPENAI_API_KEY, OPENAI_BASE_URL, MODEL_SUGGEST_FALLBACK_MODEL.

use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use model_suggest::{
    builtin_registry, recommend, LlmClassifier, ModelInfo, ModelSpec, OpenAiClassifier,
    Recommendation, RecommendOptions,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone)]
struct AppState {
    fallback_model: Option<String>,
    api_key: Option<String>,
    base_url: String,
}

#[derive(Debug, Deserialize)]
struct RecommendRequest {
    prompt: String,
    models: Vec<ModelSpec>,
    #[serde(default)]
    options: OptionsBody,
}

#[derive(Debug, Default, Deserialize)]
struct OptionsBody {
    quality_weight: Option<f32>,
    confidence_threshold: Option<f32>,
    close_call_gap: Option<f32>,
}

#[derive(Debug, Serialize)]
struct RecommendResponse {
    recommendations: Vec<Recommendation>,
}

#[derive(Debug, Serialize)]
struct ModelsResponse<'a> {
    models: Vec<&'a ModelInfo>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let state = AppState {
        fallback_model: std::env::var("MODEL_SUGGEST_FALLBACK_MODEL").ok(),
        api_key: std::env::var("OPENAI_API_KEY").ok(),
        base_url: std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".into()),
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/models", get(models))
        .route("/recommend", post(recommend_handler))
        .with_state(Arc::new(state));

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await.unwrap();
    tracing::info!("listening on 0.0.0.0:8080");
    axum::serve(listener, app).await.unwrap();
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn models() -> Json<ModelsResponse<'static>> {
    let r = builtin_registry();
    Json(ModelsResponse { models: r.values().collect() })
}

async fn recommend_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RecommendRequest>,
) -> Result<Json<RecommendResponse>, (StatusCode, Json<ErrorBody>)> {
    let mut options = RecommendOptions::default();
    if let Some(v) = req.options.quality_weight { options.quality_weight = v; }
    if let Some(v) = req.options.confidence_threshold { options.confidence_threshold = v; }
    if let Some(v) = req.options.close_call_gap { options.close_call_gap = v; }

    if let (Some(api_key), Some(model)) = (state.api_key.clone(), state.fallback_model.clone()) {
        let classifier: Box<dyn LlmClassifier> =
            Box::new(OpenAiClassifier::new(state.base_url.clone(), api_key, model));
        options.llm_fallback = Some(classifier);
    }

    let result = recommend(&req.prompt, &req.models, &options).await.map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody { error: e.to_string() }),
        )
    })?;
    Ok(Json(RecommendResponse { recommendations: result }))
}

impl IntoResponse for ErrorBody {
    fn into_response(self) -> axum::response::Response {
        (StatusCode::BAD_REQUEST, Json(self)).into_response()
    }
}
```

- [ ] **Step 2: Verify the example compiles**

Run: `cargo build --example http_server`
Expected: compiles successfully.

- [ ] **Step 3: Smoke-test by hand (optional but recommended)**

Run in one terminal: `cargo run --example http_server`
In another terminal:
```bash
curl -s http://127.0.0.1:8080/health
# expect: {"status":"ok"}

curl -s -X POST http://127.0.0.1:8080/recommend \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Translate this to French","models":[{"kind":"name","data":"gpt-5"},{"kind":"name","data":"claude-haiku-4-5"}],"options":{}}'
```

The exact serialization shape for `ModelSpec::Name(String)` is `{"kind":"name","data":"gpt-5"}` because `serde(tag = "kind")` was set. Document this in the example response if it surprises you; for v0.1 we keep the default tagging.

- [ ] **Step 4: Run all tests one final time as a sanity check**

Run: `cargo test --all-targets`
Expected: every test passes; no warnings.

- [ ] **Step 5: Commit**

```bash
git add examples/http_server.rs
git commit -m "feat: axum HTTP server example for model-suggest"
```

---

## Final Verification

- [ ] **Step 1: Run `cargo test --all-targets` from project root**

Expected: every test passes. Should be ~40+ assertions across unit, integration, and golden tests.

- [ ] **Step 2: Run `cargo build --release --all-targets`**

Expected: release build succeeds.

- [ ] **Step 3: Optional: run `cargo clippy --all-targets -- -D warnings`** if clippy is available.

If lint warnings appear, address them with appropriate small commits.
