//! Rule-based prompt classifier.

use crate::types::Difficulty;
use crate::types::TaskType;
use crate::types::{AnalysisSource, PromptAnalysis};
use regex::Regex;
use std::sync::LazyLock;

static RE_CODE_FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"```").unwrap());
static RE_CODE_KEYWORDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(function|class|impl|struct|def|fn|implement|refactor|debug|stack trace|compile|cargo|npm|pip)\b").unwrap()
});
static RE_TRANSLATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(translate|translation)\b|翻譯|翻译").unwrap()
});
static RE_SUMMARIZATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(summarize|summary|tl;dr|tldr|key points|recap)\b|摘要|總結").unwrap()
});
static RE_CREATIVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(story|poem|haiku|novel|creative|fiction|character|plot|lyrics)\b|故事|詩").unwrap()
});
static RE_REASONING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(prove|derive|step by step|reasoning|why|explain how|solve|calculate)\b|[=∑∫∂√≤≥≠±×÷]|\bx\^[0-9]").unwrap()
});

static RE_MULTISTEP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(first|then|next|finally|step \d|and then)\b").unwrap()
});
static RE_MATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[=∑∫∂√≤≥≠±×÷π]|\bx\^[0-9]").unwrap()
});

pub fn classify_difficulty(prompt: &str) -> Difficulty {
    use Difficulty::*;

    let len = prompt.chars().count();
    let multistep_hits = RE_MULTISTEP.find_iter(prompt).count();
    let has_math = RE_MATH.is_match(prompt);
    let has_code = RE_CODE_FENCE.is_match(prompt);

    let mut score: i32 = 0;
    if len > 800 { score += 2; }
    else if len > 200 { score += 1; }
    if multistep_hits >= 3 { score += 2; }
    else if multistep_hits >= 1 { score += 1; }
    if has_math { score += 2; }
    if has_code && len > 300 { score += 1; }

    if score >= 2 { Hard }
    else if score >= 1 { Medium }
    else { Easy }
}

/// Returns `(estimated_input_tokens, estimated_output_tokens)`.
pub fn estimate_tokens(prompt: &str, task: TaskType) -> (u32, u32) {
    let words = prompt.split_whitespace().count();
    let input_tokens = ((words as f32) * 1.3).ceil() as u32;
    let input_tokens = input_tokens.max(1);
    let output_tokens = match task {
        TaskType::Translation => input_tokens,
        TaskType::Summarization => (input_tokens / 4).max(50),
        TaskType::Code => match input_tokens {
            0..=50 => 300,
            51..=200 => 500,
            _ => 800,
        },
        TaskType::Chat => 256,
        TaskType::Reasoning => 512,
        TaskType::Creative => 600,
    };
    (input_tokens, output_tokens)
}

pub fn classify(prompt: &str) -> PromptAnalysis {
    let (task_type, signal_strength) = classify_task_type(prompt);
    let difficulty = classify_difficulty(prompt);
    let (in_tokens, out_tokens) = estimate_tokens(prompt, task_type);
    let confidence = signals_to_confidence(signal_strength);
    PromptAnalysis {
        task_type,
        difficulty,
        estimated_input_tokens: in_tokens,
        estimated_output_tokens: out_tokens,
        confidence,
        source: AnalysisSource::Heuristic,
    }
}

fn signals_to_confidence(signal_strength: u32) -> f32 {
    // 0 signals → 0.3 (only the default Chat); each additional signal asymptotically increases confidence.
    if signal_strength == 0 { return 0.3; }
    let base = 0.55;
    let bump = 1.0 - (-(signal_strength as f32) * 0.6).exp();
    (base + 0.4 * bump).min(0.95)
}

/// Returns the inferred task type and the total signal strength
/// (sum of weighted regex hits) for the winning task.
pub fn classify_task_type(prompt: &str) -> (TaskType, u32) {
    let mut votes = [0u32; 6];

    if RE_CODE_FENCE.is_match(prompt) { votes[TaskType::Code as usize] += 2; }
    if RE_CODE_KEYWORDS.is_match(prompt) { votes[TaskType::Code as usize] += 1; }

    if RE_TRANSLATION.is_match(prompt) { votes[TaskType::Translation as usize] += 2; }
    if RE_SUMMARIZATION.is_match(prompt) { votes[TaskType::Summarization as usize] += 2; }
    if RE_CREATIVE.is_match(prompt) { votes[TaskType::Creative as usize] += 2; }
    if RE_REASONING.is_match(prompt) { votes[TaskType::Reasoning as usize] += 1; }

    let (idx, &count) = votes.iter().enumerate().max_by_key(|(_, c)| *c).unwrap();
    if count == 0 {
        (TaskType::Chat, 0)
    } else {
        (index_to_task(idx), count)
    }
}

fn index_to_task(i: usize) -> TaskType {
    match i {
        0 => TaskType::Code,
        1 => TaskType::Reasoning,
        2 => TaskType::Chat,
        3 => TaskType::Translation,
        4 => TaskType::Summarization,
        5 => TaskType::Creative,
        _ => TaskType::Chat,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_code_from_fence() {
        let (t, s) = classify_task_type("Please optimize: ```rust fn x() {} ```");
        assert_eq!(t, TaskType::Code);
        assert!(s >= 2);
    }

    #[test]
    fn detects_code_from_keyword() {
        let (t, _) = classify_task_type("Implement a function in Python that sorts a list");
        assert_eq!(t, TaskType::Code);
    }

    #[test]
    fn detects_translation_english() {
        let (t, _) = classify_task_type("Translate this paragraph to French");
        assert_eq!(t, TaskType::Translation);
    }

    #[test]
    fn detects_translation_chinese() {
        let (t, _) = classify_task_type("把這段翻譯成日文");
        assert_eq!(t, TaskType::Translation);
    }

    #[test]
    fn detects_summarization() {
        let (t, _) = classify_task_type("Give me a tl;dr of this article");
        assert_eq!(t, TaskType::Summarization);
    }

    #[test]
    fn detects_creative() {
        let (t, _) = classify_task_type("Write a short story about a robot");
        assert_eq!(t, TaskType::Creative);
    }

    #[test]
    fn detects_reasoning() {
        let (t, _) = classify_task_type("Solve x^2 = 16 step by step");
        assert_eq!(t, TaskType::Reasoning);
    }

    #[test]
    fn defaults_to_chat() {
        let (t, signals) = classify_task_type("Hi there, how are you today?");
        assert_eq!(t, TaskType::Chat);
        assert_eq!(signals, 0);
    }

    #[test]
    fn short_simple_prompt_is_easy() {
        let d = classify_difficulty("What is 2+2?");
        assert_eq!(d, Difficulty::Easy);
    }

    #[test]
    fn long_prompt_is_at_least_medium() {
        let p = "Please ".repeat(200);
        let d = classify_difficulty(&p);
        assert!(matches!(d, Difficulty::Medium | Difficulty::Hard));
    }

    #[test]
    fn multistep_prompt_is_hard() {
        let p = "First, parse the file. Then, group records. \
                 And then, summarize the differences. Finally, write a report.";
        let d = classify_difficulty(p);
        assert_eq!(d, Difficulty::Hard);
    }

    #[test]
    fn math_prompt_is_hard() {
        let d = classify_difficulty("Prove that ∑(1/n^2) converges to π^2/6");
        assert_eq!(d, Difficulty::Hard);
    }

    #[test]
    fn token_estimate_input_grows_with_words() {
        let short = estimate_tokens("hello world", TaskType::Chat);
        let long = estimate_tokens(&"hello world ".repeat(100), TaskType::Chat);
        assert!(long.0 > short.0);
    }

    #[test]
    fn token_estimate_translation_output_roughly_equals_input() {
        let p = "translate: ".to_string() + &"word ".repeat(50);
        let (inp, out) = estimate_tokens(&p, TaskType::Translation);
        let ratio = out as f32 / inp as f32;
        assert!((0.7..1.4).contains(&ratio), "ratio={ratio}");
    }

    #[test]
    fn token_estimate_summarization_output_smaller_than_input() {
        let (inp, out) = estimate_tokens(&"word ".repeat(400), TaskType::Summarization);
        assert!(out < inp / 2);
    }

    #[test]
    fn token_estimate_code_output_within_default_band() {
        let (_, out) = estimate_tokens("write a function", TaskType::Code);
        assert!((200..=800).contains(&out), "out={out}");
    }

    #[test]
    fn classify_combines_into_analysis() {
        let analysis = classify("Translate this paragraph to French");
        assert_eq!(analysis.task_type, TaskType::Translation);
        assert!(analysis.confidence > 0.5);
        assert!(analysis.estimated_input_tokens > 0);
        assert!(matches!(analysis.source, crate::types::AnalysisSource::Heuristic));
    }

    #[test]
    fn classify_no_signals_has_low_confidence() {
        let analysis = classify("hi");
        assert_eq!(analysis.task_type, TaskType::Chat);
        assert!(analysis.confidence < 0.5);
    }

    #[test]
    fn classify_multiple_signals_has_high_confidence() {
        let p = "```python\ndef sort_list(items): pass\n```\n\
                 Implement this function and refactor the existing class.";
        let analysis = classify(p);
        assert_eq!(analysis.task_type, TaskType::Code);
        assert!(analysis.confidence >= 0.7, "got {}", analysis.confidence);
    }
}
