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
