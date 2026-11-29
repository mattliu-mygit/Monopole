//! The run view's JSON as Python's `RunResponse.model_validate(...).model_dump(mode="json")`
//! prints it: every model's fields in declaration order, a missing field filled with its default,
//! and an integer in a float field printed as a float. The models' shapes come from
//! `data/run-shapes.json`, which `scripts/generate_run_data.py` writes from the Python models.
//!
//! The stored columns were written by those models, so validation never rejects them; this only
//! reproduces the order and defaults pydantic adds. A union takes its first variant that fits
//! exactly, then its first that fits once coerced, as pydantic's smart unions do for these
//! shapes; a model fits an object whose keys it declares and that holds every required field.
//! No model allows extra fields (the generator refuses one that does), so any other key is
//! dropped, as validation ignores or refuses it.

use std::collections::HashMap;
use std::sync::LazyLock;

use serde_json::{Map, Value};

const DATA: &str = include_str!("../data/run-shapes.json");

struct Field {
    name: String,
    shape: Value,
    default: Option<Value>,
}

struct Shapes {
    root: Value,
    models: HashMap<String, Vec<Field>>,
}

static SHAPES: LazyLock<Shapes> = LazyLock::new(|| {
    let data: Value = serde_json::from_str(DATA).expect("run-shapes.json is JSON");
    let models = data["models"]
        .as_object()
        .expect("run-shapes.json has models")
        .iter()
        .map(|(name, fields)| {
            let fields = fields
                .as_array()
                .expect("a model is a list of fields")
                .iter()
                .map(|field| Field {
                    name: field[0].as_str().expect("a field has a name").to_string(),
                    shape: field[1].clone(),
                    default: (field[2] == Value::Bool(true)).then(|| field[3].clone()),
                })
                .collect();
            (name.clone(), fields)
        })
        .collect();
    Shapes {
        root: data["root"].clone(),
        models,
    }
});

/// `value`, a run as the Python run serializer builds it, as the run response prints it.
pub fn run_response(value: Value) -> Value {
    normalize(value, &SHAPES.root)
}

fn model(name: &str) -> &'static [Field] {
    SHAPES
        .models
        .get(name)
        .map(Vec::as_slice)
        .unwrap_or_else(|| panic!("run-shapes.json has no model {name}"))
}

fn fits(value: &Value, shape: &Value, exact: bool) -> bool {
    match shape {
        Value::String(kind) => match kind.as_str() {
            "str" => value.is_string(),
            "bool" => value.is_boolean(),
            "int" => value.is_i64() || value.is_u64(),
            "float" => value.is_f64() || (!exact && value.is_number()),
            _ => true,
        },
        Value::Object(spec) => {
            if let Some(name) = spec.get("model").and_then(Value::as_str) {
                let Some(object) = value.as_object() else {
                    return false;
                };
                let fields = model(name);
                object
                    .keys()
                    .all(|key| fields.iter().any(|field| &field.name == key))
                    && fields
                        .iter()
                        .all(|field| field.default.is_some() || object.contains_key(&field.name))
            } else if spec.contains_key("list") || spec.contains_key("tuple") {
                value.is_array()
            } else if spec.contains_key("dict") {
                value.is_object()
            } else if let Some(variants) = spec.get("union").and_then(Value::as_array) {
                (value.is_null() && spec["null"] == Value::Bool(true))
                    || variants.iter().any(|variant| fits(value, variant, exact))
            } else {
                true
            }
        }
        _ => true,
    }
}

fn normalize(value: Value, shape: &Value) -> Value {
    match shape {
        Value::String(kind) if kind == "float" => match value.as_i64() {
            Some(whole) if !value.is_f64() => crate::text::float(whole as f64),
            _ => value,
        },
        Value::Object(spec) => {
            if let Some(name) = spec.get("model").and_then(Value::as_str) {
                let Value::Object(mut object) = value else {
                    return value;
                };
                let mut out = Map::new();
                for field in model(name) {
                    if field.shape == "excluded" {
                        continue;
                    }
                    let item = match object.remove(&field.name) {
                        Some(item) => normalize(item, &field.shape),
                        None => match &field.default {
                            Some(default) => default.clone(),
                            None => continue,
                        },
                    };
                    out.insert(field.name.clone(), item);
                }
                // Pydantic drops a key no field declares, and never prints an excluded one.
                Value::Object(out)
            } else if let Some(item) = spec.get("list") {
                match value {
                    Value::Array(items) => {
                        Value::Array(items.into_iter().map(|x| normalize(x, item)).collect())
                    }
                    other => other,
                }
            } else if let Some(items) = spec.get("tuple").and_then(Value::as_array) {
                match value {
                    Value::Array(values) => Value::Array(
                        values
                            .into_iter()
                            .enumerate()
                            .map(|(index, x)| match items.get(index) {
                                Some(item) => normalize(x, item),
                                None => x,
                            })
                            .collect(),
                    ),
                    other => other,
                }
            } else if let Some(item) = spec.get("dict") {
                match value {
                    Value::Object(map) => Value::Object(
                        map.into_iter()
                            .map(|(key, x)| (key, normalize(x, item)))
                            .collect(),
                    ),
                    other => other,
                }
            } else if let Some(variants) = spec.get("union").and_then(Value::as_array) {
                if value.is_null() {
                    return value;
                }
                let chosen = variants
                    .iter()
                    .find(|variant| fits(&value, variant, true))
                    .or_else(|| variants.iter().find(|variant| fits(&value, variant, false)));
                match chosen {
                    Some(variant) => normalize(value, variant),
                    None => value,
                }
            } else {
                value
            }
        }
        _ => value,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_model_orders_its_fields_fills_defaults_and_prints_floats() {
        let rubric = json!({
            "pass_threshold": 1, "label": "L", "id": "judge.x", "evaluation_unit": "session",
            "version": "1", "content_digest": "d"
        });
        let out = normalize(rubric, &json!({"model": "RubricDescriptor"}));
        let keys: Vec<&String> = out.as_object().unwrap().keys().collect();
        assert_eq!(keys[0], "id");
        assert_eq!(keys[keys.len() - 1], "pass_threshold");
        assert_eq!(out["pass_threshold"].to_string(), "1.0");
    }

    #[test]
    fn a_union_prefers_the_exact_variant() {
        let shape = json!({"union": ["int", "float"], "null": false});
        assert_eq!(normalize(json!(3), &shape).to_string(), "3");
        let shape = json!({"union": ["float", "int"], "null": true});
        assert_eq!(normalize(json!(3), &shape).to_string(), "3");
        assert_eq!(normalize(json!(null), &shape), json!(null));
        let shape = json!({"union": ["float"], "null": true});
        assert_eq!(normalize(json!(3), &shape).to_string(), "3.0");
    }

    #[test]
    fn a_challenge_keeps_why_it_was_not_recorded_in_ces() {
        use crate::challenges::contracts::{Contract, Winner, tests::result};
        let mut challenge = result(Winner::Candidate);
        challenge.ces_error = Some("weave-agent-adapter not found on PATH (/usr/bin)".into());
        let out = normalize(challenge.to_value(), &json!({"model": "ChallengeResult"}));
        assert_eq!(out["ces_error"], json!(challenge.ces_error));
        let unrecorded = normalize(
            result(Winner::Candidate).to_value(),
            &json!({"model": "ChallengeResult"}),
        );
        assert_eq!(unrecorded["ces_error"], json!(null));
    }
}
