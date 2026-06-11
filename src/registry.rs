//! Built-in model registry.
//!
//! Data is shipped at compile time. Scores are best-effort approximations
//! based on publicly available benchmarks at the time of writing and should
//! be overridden via `ModelSpec::WithOverrides` for precision use cases.

use crate::types::{ModelInfo, TaskType};
use std::collections::BTreeMap;
use std::sync::LazyLock;

static REGISTRY: LazyLock<BTreeMap<String, ModelInfo>> = LazyLock::new(build);

/// Return the compile-time registry of known models, keyed by model name.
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
