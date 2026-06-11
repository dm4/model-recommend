//! Error types.

use thiserror::Error;

/// Errors returned by [`crate::recommend`].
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

/// Errors produced by an [`crate::LlmClassifier`] implementation when classifying a prompt.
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
