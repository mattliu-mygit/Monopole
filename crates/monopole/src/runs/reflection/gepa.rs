//! The proposal loop reflection runs: a native port of what `gepa.optimize_anything` 0.1.1
//! does with Monopole's configuration (a string seed, no dataset or valset, no merge, no
//! refiner, a candidate-proposal budget, and stop callbacks). With one instance and children
//! accepted only when strictly better than their parent, GEPA's Pareto parent selection always
//! picks the best accepted candidate so far, so the loop is:
//!
//! 1. evaluate the seed;
//! 2. until a stop callback fires or `budget` proposals ran: evaluate the parent (the best so
//!    far) again, render the reflection prompt from its text and side information, ask the
//!    writer (a writer failure ends only that iteration), extract the new text, evaluate it, and
//!    if it scores strictly higher, evaluate it once more (GEPA's full evaluation) and make it
//!    the best.
//!
//! The prompt templates are GEPA 0.1.1's (`_build_reflection_prompt_template`,
//! `InstructionProposalSignature`), vendored byte for byte.

use serde_json::Value;

/// What the loop drives: the evaluator, the writer, and the stop callbacks.
pub trait Program {
    type Error;

    /// GEPA's evaluator call: the score and the side information the reflection prompt shows.
    fn evaluate(&mut self, candidate: &str) -> Result<(f64, Value), Self::Error>;

    /// The reflection model's answer to `prompt`; `None` when the writer raised, which GEPA
    /// logs and treats as no proposal for this iteration.
    fn propose(&mut self, prompt: &str) -> Option<String>;

    /// The stop callbacks, checked before each iteration in their configured order.
    fn should_stop(&mut self) -> bool;
}

/// Runs the loop from `seed` for at most `budget` proposals.
pub fn optimize<P: Program>(
    program: &mut P,
    seed: &str,
    objective: &str,
    background: &str,
    budget: usize,
) -> Result<(), P::Error> {
    let template = reflection_prompt_template(objective, background);
    program.evaluate(seed)?;
    let mut best = seed.to_string();
    let mut iterations = 0;
    while !program.should_stop() && iterations < budget {
        iterations += 1;
        let (parent_score, side_info) = program.evaluate(&best)?;
        let prompt = template
            .replace("<curr_param>", &best)
            .replace("<side_info>", &format_samples(&[side_info]));
        let Some(answer) = program.propose(&prompt) else {
            continue;
        };
        let text = extract_instruction(crate::text::py_strip(&answer));
        let (score, _) = program.evaluate(&text)?;
        if score <= parent_score {
            continue;
        }
        program.evaluate(&text)?;
        best = text;
    }
    Ok(())
}

/// `_build_reflection_prompt_template(objective, background)`, both nonempty.
pub fn reflection_prompt_template(objective: &str, background: &str) -> String {
    let mut sections = vec![
        "You are an expert optimization assistant. Your task is to analyze evaluation feedback \
         and propose an improved version of a system component."
            .to_string(),
    ];
    if !objective.is_empty() {
        sections.push(format!("\n## Optimization Goal\n\n{objective}"));
    }
    if !background.is_empty() {
        sections.push(format!("\n## Domain Context & Constraints\n\n{background}"));
    }
    sections.push(
        "\n## Current Component\n\nThe component being optimized:\n\n```\n<curr_param>\n```\n\n\
         ## Evaluation Results\n\nPerformance data from evaluating the current component across \
         test cases:\n\n```\n<side_info>\n```"
            .to_string(),
    );
    let mut points = Vec::new();
    if !objective.is_empty() {
        points.push(
            "- **Goal alignment**: How well does the current component achieve the stated \
             optimization goal?",
        );
    }
    points.extend([
        "- **Failure patterns**: What specific errors, edge cases, or failure modes appear in \
         the evaluation data?",
        "- **Success patterns**: What behaviors or approaches worked well and should be \
         preserved?",
        "- **Root causes**: What underlying issues explain the observed failures?",
    ]);
    if !background.is_empty() {
        points.push(
            "- **Constraint compliance**: Does the component satisfy all requirements from the \
             domain context?",
        );
    }
    let constraint = if background.is_empty() {
        ""
    } else {
        "\n4. Adheres to all constraints and requirements from the domain context"
    };
    sections.push(format!(
        "\n## Your Task\n\nAnalyze the evaluation results systematically:\n\n{}\n\nBased on your \
         analysis, propose an improved version that:\n1. Addresses the identified failure \
         patterns and root causes\n2. Preserves successful behaviors from the current version\n\
         3. Makes meaningful improvements rather than superficial changes{constraint}",
        points.join("\n")
    ));
    sections.push(
        "\n## Output Format\n\nProvide ONLY the improved version within ``` blocks. The output \
         must be a complete, \ndrop-in replacement for the current component (whether it's a \
         prompt, configuration, \ncode, or any other parameter type).\nDo not include \
         explanations, commentary, or markdown outside the ``` blocks."
            .to_string(),
    );
    sections.join("\n")
}

/// `str(value).strip()` for a side-information leaf.
fn leaf(value: &Value) -> String {
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => monopole_ces::canonical_json::python_float_repr(f),
            _ => String::new(),
        },
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => other.to_string(),
    };
    crate::text::py_strip(&text).to_string()
}

fn render_value(value: &Value, level: usize) -> String {
    let hashes = "#".repeat(level);
    match value {
        Value::Object(map) => {
            let mut out = String::new();
            for (key, item) in map {
                out.push_str(&format!("{hashes} {key}\n"));
                out.push_str(&render_value(item, (level + 1).min(6)));
            }
            if map.is_empty() {
                out.push('\n');
            }
            out
        }
        Value::Array(items) => {
            let mut out = String::new();
            for (index, item) in items.iter().enumerate() {
                out.push_str(&format!("{hashes} Item {}\n", index + 1));
                out.push_str(&render_value(item, (level + 1).min(6)));
            }
            if items.is_empty() {
                out.push('\n');
            }
            out
        }
        leaf_value => format!("{}\n\n", leaf(leaf_value)),
    }
}

/// `InstructionProposalSignature`'s `format_samples`: each sample as Markdown, its keys as
/// `##` headings and nested keys deeper, with GEPA's `scores` renaming.
pub fn format_samples(samples: &[Value]) -> String {
    samples
        .iter()
        .enumerate()
        .map(|(index, sample)| {
            let mut out = format!("# Example {}\n", index + 1);
            if let Value::Object(map) = sample {
                for (key, value) in map {
                    let key = if key == "scores" {
                        "Scores (Higher is Better)"
                    } else {
                        key.as_str()
                    };
                    out.push_str(&format!("## {key}\n"));
                    out.push_str(&render_value(value, 3));
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// `InstructionProposalSignature.output_extractor` on the stripped answer: the text between
/// the first and last ``` (without a language tag), or the answer itself.
pub fn extract_instruction(answer: &str) -> String {
    let fence = "```";
    let start = answer.find(fence).map_or(2, |i| i + 3);
    let end = answer.rfind(fence);
    let is_space = crate::text::py_isspace;
    match end {
        Some(end) if start < end => {
            let mut content = &answer[start..end];
            if let Some(newline) = content.find('\n')
                && !content[..newline].chars().any(is_space)
            {
                content = &content[newline + 1..];
            }
            crate::text::py_strip(content).to_string()
        }
        _ => {
            let stripped = crate::text::py_strip(answer);
            if stripped.starts_with(fence) {
                // `^```\S*\n?` then strip: drop the fence and any language tag.
                let after = &answer[3..];
                let tag_end = after.find(is_space).unwrap_or(after.len());
                crate::text::py_strip(&after[tag_end..]).to_string()
            } else if let Some(body) = stripped.strip_suffix(fence) {
                crate::text::py_strip(body).to_string()
            } else {
                stripped.to_string()
            }
        }
    }
}
