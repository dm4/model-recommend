//! Minimal axum HTTP server exposing model-suggest.
//!
//! Run: `cargo run --example http_server`
//! Optional env: OPENAI_API_KEY, OPENAI_BASE_URL, MODEL_SUGGEST_FALLBACK_MODEL.

use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use model_suggest::{
    builtin_registry, recommend, LlmClassifier, ModelInfo, ModelSpec, OpenAiClassifier,
    Recommendation, RecommendOptions,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone)]
struct AppState {
    fallback_model: Option<String>,
    api_key: Option<String>,
    base_url: String,
}

#[derive(Debug, Deserialize)]
struct RecommendRequest {
    prompt: String,
    models: Vec<ModelSpec>,
    #[serde(default)]
    options: OptionsBody,
}

#[derive(Debug, Default, Deserialize)]
struct OptionsBody {
    quality_weight: Option<f32>,
    confidence_threshold: Option<f32>,
    close_call_gap: Option<f32>,
}

#[derive(Debug, Serialize)]
struct RecommendResponse {
    recommendations: Vec<Recommendation>,
}

#[derive(Debug, Serialize)]
struct ModelsResponse<'a> {
    models: Vec<&'a ModelInfo>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let state = AppState {
        fallback_model: std::env::var("MODEL_SUGGEST_FALLBACK_MODEL").ok(),
        api_key: std::env::var("OPENAI_API_KEY").ok(),
        base_url: std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".into()),
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/models", get(models))
        .route("/recommend", post(recommend_handler))
        .with_state(Arc::new(state));

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await.unwrap();
    tracing::info!("listening on 0.0.0.0:8080");
    axum::serve(listener, app).await.unwrap();
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn models() -> Json<ModelsResponse<'static>> {
    let r = builtin_registry();
    Json(ModelsResponse { models: r.values().collect() })
}

async fn recommend_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RecommendRequest>,
) -> Result<Json<RecommendResponse>, (StatusCode, Json<ErrorBody>)> {
    let mut options = RecommendOptions::default();
    if let Some(v) = req.options.quality_weight { options.quality_weight = v; }
    if let Some(v) = req.options.confidence_threshold { options.confidence_threshold = v; }
    if let Some(v) = req.options.close_call_gap { options.close_call_gap = v; }

    if let (Some(api_key), Some(model)) = (state.api_key.clone(), state.fallback_model.clone()) {
        let classifier: Box<dyn LlmClassifier> =
            Box::new(OpenAiClassifier::new(state.base_url.clone(), api_key, model));
        options.llm_fallback = Some(classifier);
    }

    let result = recommend(&req.prompt, &req.models, &options).await.map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody { error: e.to_string() }),
        )
    })?;
    Ok(Json(RecommendResponse { recommendations: result }))
}

impl IntoResponse for ErrorBody {
    fn into_response(self) -> axum::response::Response {
        (StatusCode::BAD_REQUEST, Json(self)).into_response()
    }
}
