//! Top-level recommend() entry point.

use crate::classifier::heuristic;
use crate::error::RecommendError;
use crate::scorer::{rank, resolve_models};
use crate::types::{ModelSpec, Recommendation, RecommendOptions};
use std::time::Duration;

/// Rank a list of candidate models for the given prompt by expected quality and cost,
/// returning them most-recommended first.
///
/// The default path is fully offline: a heuristic classifier extracts task type, difficulty,
/// and token estimates from the prompt, and each candidate is scored by its task-specific
/// ability and estimated cost. If `options.llm_fallback` is set, the classifier is consulted
/// when the heuristic is low-confidence or the top candidates are very close in score.
///
/// # Errors
///
/// Returns [`RecommendError`] if `models` is empty, any name is not in the registry, or
/// `options` contains out-of-range values.
///
/// # Example
///
/// ```no_run
/// # use model_suggest::{recommend, ModelSpec, RecommendOptions};
/// # async fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let models = vec![
///     ModelSpec::Name("gpt-5".into()),
///     ModelSpec::Name("claude-haiku-4-5".into()),
/// ];
/// let ranked = recommend("Write a Rust function ...", &models, &RecommendOptions::default()).await?;
/// println!("Best pick: {}", ranked[0].name);
/// # Ok(())
/// # }
/// ```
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
        Some(classifier) => {
            match tokio::time::timeout(Duration::from_secs(5), classifier.classify(prompt)).await {
                Ok(Ok(new_analysis)) => Ok(rank(&candidates, &new_analysis, options.quality_weight)),
                Ok(Err(e)) => Ok(annotate(
                    preliminary,
                    &format!("LLM fallback failed ({e}), used heuristic"),
                )),
                Err(_) => Ok(annotate(preliminary, "LLM fallback timed out, used heuristic")),
            }
        }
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
        assert!(r[0].score >= r[1].score);
        assert!(r[1].score >= r[2].score);
    }
}
