//! Data-driven golden test for the heuristic classifier.

use model_suggest::{Difficulty, TaskType};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    prompt: String,
    expected_task: TaskType,
    expected_difficulty_min: Difficulty,
    expected_difficulty_max: Difficulty,
}

fn difficulty_to_int(d: Difficulty) -> i32 {
    match d {
        Difficulty::Easy => 0,
        Difficulty::Medium => 1,
        Difficulty::Hard => 2,
    }
}

#[test]
fn golden_prompts_classify_as_expected() {
    let raw = include_str!("data/golden_prompts.json");
    let cases: Vec<Case> = serde_json::from_str(raw).expect("valid JSON");

    let mut failures = Vec::new();
    for case in cases {
        let analysis = model_suggest::classifier::heuristic::classify(&case.prompt);
        if analysis.task_type != case.expected_task {
            failures.push(format!(
                "[{}] task mismatch: expected {:?}, got {:?}",
                case.name, case.expected_task, analysis.task_type
            ));
        }
        let actual = difficulty_to_int(analysis.difficulty);
        let lo = difficulty_to_int(case.expected_difficulty_min);
        let hi = difficulty_to_int(case.expected_difficulty_max);
        if actual < lo || actual > hi {
            failures.push(format!(
                "[{}] difficulty out of range: expected {:?}..={:?}, got {:?}",
                case.name, case.expected_difficulty_min, case.expected_difficulty_max, analysis.difficulty
            ));
        }
    }

    assert!(failures.is_empty(), "golden mismatches:\n{}", failures.join("\n"));
}
