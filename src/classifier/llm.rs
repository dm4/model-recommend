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
