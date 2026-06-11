use crate::error::ClassifierError;
use crate::types::PromptAnalysis;
use async_trait::async_trait;

#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}
