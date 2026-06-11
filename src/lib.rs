//! Rank candidate LLMs against a prompt by expected quality and cost.
//!
//! The primary entry point is [`recommend`]. Pass a slice of [`ModelSpec`] values and
//! an optional [`RecommendOptions`] to tune quality/cost weighting or enable an
//! LLM-based fallback classifier.
//!
//! # Quick start
//!
//! ```no_run
//! # use model_suggest::{recommend, ModelSpec, RecommendOptions};
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let models = vec![
//!     ModelSpec::Name("gpt-5".into()),
//!     ModelSpec::Name("claude-haiku-4-5".into()),
//! ];
//! let ranked = recommend("Translate this to French", &models, &RecommendOptions::default()).await?;
//! println!("Best pick: {}", ranked[0].name);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod classifier;
pub mod error;
pub mod registry;
pub mod scorer;
pub mod types;

pub use api::recommend;
pub use classifier::llm::OpenAiClassifier;
pub use error::{ClassifierError, RecommendError};
pub use registry::builtin_registry;
pub use types::{
    AnalysisSource, Difficulty, LlmClassifier, ModelInfo, ModelOverrides, ModelSpec, PromptAnalysis,
    Recommendation, RecommendOptions, TaskType,
};
