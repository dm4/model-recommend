//! Resolution + scoring + ranking.

use crate::error::RecommendError;
use crate::registry::builtin_registry;
use crate::types::{Difficulty, ModelInfo, ModelOverrides, ModelSpec, TaskType};
use std::collections::BTreeMap;

pub fn resolve_models(specs: &[ModelSpec]) -> Result<Vec<ModelInfo>, RecommendError> {
    if specs.is_empty() {
        return Err(RecommendError::EmptyCandidates);
    }
    let registry = builtin_registry();
    specs.iter().map(|s| resolve_one(s, registry)).collect()
}

fn resolve_one(
    spec: &ModelSpec,
    registry: &BTreeMap<String, ModelInfo>,
) -> Result<ModelInfo, RecommendError> {
    match spec {
        ModelSpec::Name(name) => registry
            .get(name)
            .cloned()
            .ok_or_else(|| RecommendError::UnknownModel { name: name.clone() }),
        ModelSpec::WithOverrides { name, overrides } => {
            let base = registry.get(name).cloned();
            apply_overrides(name, base, overrides)
        }
    }
}

fn apply_overrides(
    name: &str,
    base: Option<ModelInfo>,
    o: &ModelOverrides,
) -> Result<ModelInfo, RecommendError> {
    let mut info = match base {
        Some(b) => b,
        None => {
            let required_complete = o.input_cost_per_mtok.is_some()
                && o.output_cost_per_mtok.is_some()
                && o.task_scores.is_some();
            if !required_complete {
                return Err(RecommendError::UnknownModel { name: name.to_string() });
            }
            ModelInfo {
                name: name.to_string(),
                input_cost_per_mtok: 0.0,
                output_cost_per_mtok: 0.0,
                context_window: o.context_window.unwrap_or(0),
                task_scores: BTreeMap::new(),
            }
        }
    };
    if let Some(v) = o.input_cost_per_mtok { info.input_cost_per_mtok = v; }
    if let Some(v) = o.output_cost_per_mtok { info.output_cost_per_mtok = v; }
    if let Some(v) = o.context_window { info.context_window = v; }
    if let Some(ref v) = o.task_scores { info.task_scores = v.clone(); }
    Ok(info)
}

pub fn quality(model: &ModelInfo, task: TaskType, difficulty: Difficulty) -> f32 {
    let base = model.task_scores.get(&task).copied().unwrap_or(0.0);
    let floor = match difficulty {
        Difficulty::Easy => 0.40,
        Difficulty::Medium => 0.60,
        Difficulty::Hard => 0.75,
    };
    if base >= floor { base } else { base * 0.5 }
}

pub fn estimate_cost(model: &ModelInfo, in_tokens: u32, out_tokens: u32) -> f64 {
    let in_cost = in_tokens as f64 * model.input_cost_per_mtok / 1_000_000.0;
    let out_cost = out_tokens as f64 * model.output_cost_per_mtok / 1_000_000.0;
    in_cost + out_cost
}

pub fn cost_norm(costs: &[f64]) -> Vec<f64> {
    if costs.is_empty() { return Vec::new(); }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &c in costs {
        if c < min { min = c; }
        if c > max { max = c; }
    }
    if (max - min).abs() < 1e-12 {
        return vec![0.0; costs.len()];
    }
    costs.iter().map(|c| (c - min) / (max - min)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TaskType;

    #[test]
    fn empty_list_returns_error() {
        let err = resolve_models(&[]).unwrap_err();
        assert!(matches!(err, RecommendError::EmptyCandidates));
    }

    #[test]
    fn unknown_name_without_overrides_returns_error() {
        let err = resolve_models(&[ModelSpec::Name("does-not-exist".into())]).unwrap_err();
        assert!(matches!(err, RecommendError::UnknownModel { ref name } if name == "does-not-exist"));
    }

    #[test]
    fn known_name_resolves_from_registry() {
        let r = resolve_models(&[ModelSpec::Name("gpt-5".into())]).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].name, "gpt-5");
        assert!(r[0].task_scores.contains_key(&TaskType::Code));
    }

    #[test]
    fn overrides_apply_to_registry_entry() {
        let spec = ModelSpec::WithOverrides {
            name: "gpt-5".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.01),
                output_cost_per_mtok: None,
                context_window: None,
                task_scores: None,
            },
        };
        let r = resolve_models(&[spec]).unwrap();
        assert!((r[0].input_cost_per_mtok - 0.01).abs() < 1e-9);
        assert!(r[0].output_cost_per_mtok > 0.0); // untouched
    }

    #[test]
    fn full_overrides_resolve_unknown_name() {
        let mut ts = BTreeMap::new();
        ts.insert(TaskType::Chat, 0.5);
        let spec = ModelSpec::WithOverrides {
            name: "custom-x".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.1),
                output_cost_per_mtok: Some(0.2),
                context_window: Some(8192),
                task_scores: Some(ts),
            },
        };
        let r = resolve_models(&[spec]).unwrap();
        assert_eq!(r[0].name, "custom-x");
        assert!((r[0].input_cost_per_mtok - 0.1).abs() < 1e-9);
    }

    #[test]
    fn partial_overrides_on_unknown_name_errors() {
        let spec = ModelSpec::WithOverrides {
            name: "custom-x".into(),
            overrides: ModelOverrides {
                input_cost_per_mtok: Some(0.1),
                output_cost_per_mtok: None,
                context_window: None,
                task_scores: None,
            },
        };
        let err = resolve_models(&[spec]).unwrap_err();
        assert!(matches!(err, RecommendError::UnknownModel { ref name } if name == "custom-x"));
    }

    use crate::types::Difficulty;

    fn model_with_code_score(s: f32) -> ModelInfo {
        let mut ts = BTreeMap::new();
        ts.insert(TaskType::Code, s);
        ModelInfo {
            name: "m".into(),
            input_cost_per_mtok: 1.0,
            output_cost_per_mtok: 1.0,
            context_window: 1000,
            task_scores: ts,
        }
    }

    #[test]
    fn quality_above_floor_passes_through() {
        let m = model_with_code_score(0.9);
        let q = quality(&m, TaskType::Code, Difficulty::Hard);
        assert!((q - 0.9).abs() < 1e-6);
    }

    #[test]
    fn quality_below_floor_is_halved() {
        let m = model_with_code_score(0.7);
        let q = quality(&m, TaskType::Code, Difficulty::Hard); // floor 0.75
        assert!((q - 0.35).abs() < 1e-6);
    }

    #[test]
    fn quality_missing_task_score_is_zero() {
        let m = ModelInfo {
            name: "x".into(),
            input_cost_per_mtok: 0.0,
            output_cost_per_mtok: 0.0,
            context_window: 0,
            task_scores: BTreeMap::new(),
        };
        let q = quality(&m, TaskType::Code, Difficulty::Easy);
        assert_eq!(q, 0.0);
    }

    #[test]
    fn est_cost_uses_per_mtok_pricing() {
        let m = ModelInfo {
            name: "m".into(),
            input_cost_per_mtok: 2.0,
            output_cost_per_mtok: 4.0,
            context_window: 0,
            task_scores: BTreeMap::new(),
        };
        let c = estimate_cost(&m, 1_000_000, 1_000_000);
        assert!((c - 6.0).abs() < 1e-9);
    }

    #[test]
    fn cost_norm_zero_for_uniform_costs() {
        let costs = [1.0, 1.0, 1.0];
        let n = cost_norm(&costs);
        for v in n {
            assert!((v - 0.0).abs() < 1e-9);
        }
    }

    #[test]
    fn cost_norm_maps_min_to_zero_max_to_one() {
        let costs = [0.5, 1.0, 2.0];
        let n = cost_norm(&costs);
        assert!((n[0] - 0.0).abs() < 1e-9);
        assert!((n[2] - 1.0).abs() < 1e-9);
        assert!(n[1] > 0.0 && n[1] < 1.0);
    }
}
