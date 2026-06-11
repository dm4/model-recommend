//! End-to-end coverage with a mock LlmClassifier.

use async_trait::async_trait;
use model_suggest::{
    recommend, AnalysisSource, ClassifierError, Difficulty, LlmClassifier, ModelSpec,
    PromptAnalysis, RecommendOptions, TaskType,
};
use std::time::Duration;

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
        ModelSpec::Name("qwen3-coder-30b".into()),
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

#[tokio::test(start_paused = true)]
async fn fallback_times_out_and_degrades() {
    struct SlowMock;
    #[async_trait]
    impl LlmClassifier for SlowMock {
        async fn classify(&self, _prompt: &str) -> Result<PromptAnalysis, ClassifierError> {
            tokio::time::sleep(Duration::from_secs(60)).await;
            unreachable!("should be cancelled by timeout before sleep finishes")
        }
    }
    let opts = RecommendOptions {
        confidence_threshold: 0.9,
        llm_fallback: Some(Box::new(SlowMock)),
        ..Default::default()
    };
    let r = recommend("hi", &[ModelSpec::Name("gpt-5".into())], &opts).await.unwrap();
    assert!(
        r[0].reasoning.contains("timed out"),
        "expected timed-out marker in reasoning, got: {}",
        r[0].reasoning
    );
}
