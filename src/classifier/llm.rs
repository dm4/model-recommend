use crate::error::ClassifierError;
use crate::types::{AnalysisSource, Difficulty, PromptAnalysis, TaskType};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[async_trait]
pub trait LlmClassifier: Send + Sync {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError>;
}

const SYSTEM_PROMPT: &str = r#"You are a prompt classifier. Reply with ONLY a JSON object:
{
  "task_type": one of ["code","reasoning","chat","translation","summarization","creative"],
  "difficulty": one of ["easy","medium","hard"],
  "estimated_input_tokens": integer,
  "estimated_output_tokens": integer,
  "confidence": number between 0 and 1
}
No prose, no markdown — just the JSON."#;

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f32,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct ChoiceMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct ParsedAnalysis {
    task_type: TaskType,
    difficulty: Difficulty,
    estimated_input_tokens: u32,
    estimated_output_tokens: u32,
    confidence: f32,
}

pub(crate) fn build_request_body(model: &str, prompt: &str) -> serde_json::Value {
    let req = ChatRequest {
        model,
        messages: vec![
            ChatMessage { role: "system", content: SYSTEM_PROMPT.into() },
            ChatMessage { role: "user", content: prompt.to_string() },
        ],
        temperature: 0.0,
    };
    serde_json::to_value(&req).unwrap()
}

pub(crate) fn parse_response(body: &str) -> Result<PromptAnalysis, ClassifierError> {
    let parsed: ChatResponse = serde_json::from_str(body)
        .map_err(|e| ClassifierError::InvalidResponse(format!("chat response: {e}")))?;
    let content = parsed
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| ClassifierError::InvalidResponse("no choices".into()))?
        .message
        .content;
    let analysis: ParsedAnalysis = serde_json::from_str(content.trim())
        .map_err(|e| ClassifierError::InvalidResponse(format!("inner json: {e}")))?;
    Ok(PromptAnalysis {
        task_type: analysis.task_type,
        difficulty: analysis.difficulty,
        estimated_input_tokens: analysis.estimated_input_tokens,
        estimated_output_tokens: analysis.estimated_output_tokens,
        confidence: analysis.confidence.clamp(0.0, 1.0),
        source: AnalysisSource::LlmFallback,
    })
}

pub struct OpenAiClassifier {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    timeout: Duration,
}

impl OpenAiClassifier {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            timeout: Duration::from_secs(5),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

#[async_trait]
impl LlmClassifier for OpenAiClassifier {
    async fn classify(&self, prompt: &str) -> Result<PromptAnalysis, ClassifierError> {
        let body = build_request_body(&self.model, prompt);
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));

        let fut = async {
            let resp = self
                .client
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| ClassifierError::Http(e.to_string()))?;
            let status = resp.status();
            let text = resp.text().await.map_err(|e| ClassifierError::Http(e.to_string()))?;
            if !status.is_success() {
                return Err(ClassifierError::Http(format!("status {status}: {text}")));
            }
            parse_response(&text)
        };

        match tokio::time::timeout(self.timeout, fut).await {
            Ok(result) => result,
            Err(_) => Err(ClassifierError::Timeout),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_body_contains_model_and_messages() {
        let body = build_request_body("gpt-x", "hello");
        assert_eq!(body["model"], "gpt-x");
        assert_eq!(body["messages"][1]["content"], "hello");
        assert_eq!(body["temperature"], 0.0);
    }

    #[test]
    fn parse_response_extracts_inner_json() {
        let raw = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "{\"task_type\":\"code\",\"difficulty\":\"medium\",\"estimated_input_tokens\":50,\"estimated_output_tokens\":300,\"confidence\":0.82}"
                }
            }]
        }"#;
        let a = parse_response(raw).unwrap();
        assert_eq!(a.task_type, TaskType::Code);
        assert_eq!(a.difficulty, Difficulty::Medium);
        assert_eq!(a.estimated_input_tokens, 50);
        assert!((a.confidence - 0.82).abs() < 1e-6);
        assert!(matches!(a.source, AnalysisSource::LlmFallback));
    }

    #[test]
    fn parse_response_rejects_garbage() {
        let raw = "not json at all";
        let err = parse_response(raw).unwrap_err();
        assert!(matches!(err, ClassifierError::InvalidResponse(_)));
    }

    #[test]
    fn parse_response_handles_no_choices() {
        let raw = r#"{"choices": []}"#;
        let err = parse_response(raw).unwrap_err();
        assert!(matches!(err, ClassifierError::InvalidResponse(_)));
    }

    #[test]
    fn parse_response_clamps_confidence() {
        let raw = r#"{
            "choices": [{"message": {"role":"assistant","content":"{\"task_type\":\"chat\",\"difficulty\":\"easy\",\"estimated_input_tokens\":10,\"estimated_output_tokens\":20,\"confidence\":1.7}"}}]
        }"#;
        let a = parse_response(raw).unwrap();
        assert!((a.confidence - 1.0).abs() < 1e-6);
    }
}
