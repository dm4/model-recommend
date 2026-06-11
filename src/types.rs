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
