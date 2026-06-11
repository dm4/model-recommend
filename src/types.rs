//! Public data types.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::error::ClassifierError;

/// The broad category of work the prompt is asking a model to perform.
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

/// Estimated difficulty of the prompt, used to weight quality vs cost in scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
}

/// Indicates whether a [`PromptAnalysis`] was produced by the fast heuristic or an LLM fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisSource {
    Heuristic,
    LlmFallback,
}

/// Static capabilities and cost data for a single LLM, stored in the built-in registry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub input_cost_per_mtok: f64,
    pub output_cost_per_mtok: f64,
    pub context_window: u32,
    pub task_scores: BTreeMap<TaskType, f32>,
}

/// Optional per-candidate overrides that replace registry values when scoring a specific call.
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

/// Identifies a candidate model, either by name alone or with per-call cost/score overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum ModelSpec {
    Name(String),
    WithOverrides { name: String, overrides: ModelOverrides },
}

/// Structured interpretation of a prompt produced by the heuristic or LLM classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptAnalysis {
    pub task_type: TaskType,
    pub difficulty: Difficulty,
    pub estimated_input_tokens: u32,
    pub estimated_output_tokens: u32,
    pub confidence: f32,
    pub source: AnalysisSource,
}

/// A single ranked model returned by [`crate::recommend`], with its composite score and reasoning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recommendation {
    pub name: String,
    pub score: f32,
    pub quality_score: f32,
    pub estimated_cost_usd: f64,
    pub reasoning: String,
}

/// Classify a prompt into a [`PromptAnalysis`] using an external LLM.
///
/// Implement this trait to plug in any OpenAI-compatible or proprietary model as the
/// high-confidence fallback classifier. The built-in implementation is [`crate::OpenAiClassifier`].
/// `classify` is called only when the fast heuristic is low-confidence or top candidates are very
/// close in score, so latency is usually acceptable.
#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}

/// Tuning knobs for [`crate::recommend`]: quality/cost trade-off, fallback thresholds, and an
/// optional LLM classifier to consult when the heuristic is uncertain.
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
        assert!(json["task_scores"]["code"].is_number());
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
    fn recommend_options_default_values() {
        let opts = RecommendOptions::default();
        assert!((opts.quality_weight - 0.5).abs() < 1e-6);
        assert!((opts.confidence_threshold - 0.6).abs() < 1e-6);
        assert!((opts.close_call_gap - 0.05).abs() < 1e-6);
        assert!(opts.llm_fallback.is_none());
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
}
