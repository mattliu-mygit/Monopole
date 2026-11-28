//! Prompting Time's status format 2 (`plugin/commands.py` `status`): the agent row, blockers, and
//! the newest 50 runs that are not drafts. Drafts are runs create-run hasn't finished setting up.

use std::path::Path;

use jiff::Timestamp;
use jiff::tz::TimeZone;
use serde_json::{Map, Value, json};

use crate::cards::{self, DETAIL_LIMIT, waiting_reason};
use crate::failure::{Failure, Result};
use crate::providers::{blockers, parse_time};
use crate::text::{fixed2, one_line};

const STATUS_ITEM_LIMIT: usize = 50;

fn item_detail(card: &Map<String, Value>) -> Value {
    if let Some(failure) = card["failure"].as_object() {
        return json!(one_line(failure["cause"].as_str(), DETAIL_LIMIT));
    }
    let group = card["group"].as_str().unwrap_or_default();
    if group == "waiting" {
        return json!(waiting_reason(
            card["next_stage"].as_str().unwrap_or_default()
        ));
    }
    if group == "running" {
        return if card["progress"]
            .as_str()
            .is_some_and(|text| !text.is_empty())
        {
            card["progress"].clone()
        } else {
            card["label"].clone()
        };
    }
    let mut parts: Vec<String> = Vec::new();
    if group == "review" {
        parts.push("A proposal waits for your review".into());
        let proposal = &card["proposal"];
        if !proposal.is_null() && !proposal["proposed"].is_null() && !proposal["current"].is_null()
        {
            parts.push(format!(
                "predicted {} vs {} now",
                fixed2(&proposal["proposed"]),
                fixed2(&proposal["current"])
            ));
        }
    } else {
        parts.push(card["label"].as_str().unwrap_or_default().to_string());
    }
    if !card["mean_score"].is_null() {
        parts.push(format!(
            "{} ratings · mean {}",
            card["rated"],
            fixed2(&card["mean_score"])
        ));
    }
    json!(parts.join(" · "))
}

/// `created_at` in the local time zone, such as "Nov 5, 2:00 PM".
fn local_time(value: &str) -> std::result::Result<String, String> {
    let zoned = parse_time(value)?.to_zoned_datetime(TimeZone::system());
    Ok(zoned.strftime("%b %-d, %-I:%M %p").to_string())
}

pub fn status(path: &Path, now: Timestamp) -> Result<Value> {
    let (cards, truncated) = cards::list(path, STATUS_ITEM_LIMIT, false)?;
    let found = blockers(now).map_err(Failure::Other)?;
    let running = cards
        .iter()
        .filter(|card| card["group"] == json!("running"))
        .count();
    let (mut words, mut dot) = if running > 0 {
        let plural = if running > 1 { "s" } else { "" };
        (format!("Running {running} run{plural}"), "running")
    } else if let Some(newest) = cards.first() {
        let created = newest["created_at"].as_str().unwrap_or_default();
        (
            format!(
                "Idle · last run {}",
                local_time(created).map_err(Failure::Other)?
            ),
            "idle",
        )
    } else {
        ("Idle · no runs yet".to_string(), "idle")
    };
    if !found.is_empty() {
        let blocker = if found.len() == 1 {
            found[0]["title"].as_str().unwrap_or_default().to_string()
        } else {
            format!("{} blockers", found.len())
        };
        words = format!("{words} · {blocker}");
        dot = "error";
    }
    let items: Vec<Value> = cards
        .iter()
        .map(|card| {
            let mut actions = Vec::new();
            if !card["next_stage"].is_null() {
                actions.push("continue");
            }
            if matches!(card["group"].as_str(), Some("running" | "waiting")) {
                actions.push("cancel");
            }
            actions.push("rerun");
            if card["deletable"] == json!(true) {
                actions.push("delete");
            }
            json!({
                "id": card["run_id"],
                "group": card["group"],
                "title": card["title"],
                "detail": item_detail(card),
                "dot": card["dot"],
                "project": null,
                "updated_at": card["updated_at"],
                "route": format!("/runs/{}", card["run_id"].as_str().unwrap_or_default()),
                "actions": actions,
            })
        })
        .collect();
    Ok(json!({
        "format": 2,
        "agent": {"words": words, "dot": dot},
        "blockers": found,
        "items": items,
        "truncated": truncated,
    }))
}
