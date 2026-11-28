//! A stand-in for CES (CoreWeave Evaluations) over HTTP, so black-box tests and Python-vs-Rust
//! parity checks run against the same answers without reading or writing a real CES.
//!
//! It serves the endpoints Monopole calls, under `/v1/namespaces/wandb/scopes/<scope>`, from a
//! synthetic Dataset (`Fake::start`): Evaluations, Scorers and their versions, Evaluation Scorer
//! selection, Case row searches, Trajectory rows, a Trajectory's Cases, Cases, the Dataset's
//! Trajectories, EvaluationQueries (mean and count grouped by input fields, depth, and Score
//! values), and Score writes. IDs derive from each create's Idempotency-Key, so two clients that
//! send the same creates see the same IDs whatever order their threads send them in. Every
//! request is logged (method, path, query, key, body) for comparing clients.
//!
//! The Dataset JSON:
//! `{"dataset_id", "trajectories": [{trajectory_id, name, root_case_id, parent_trajectory_id,
//! depth}], "cases": [{case_id, trajectory_id, input, output, child_trajectory_ids}],
//! "scorers": [{name, value_type, target_kind, evaluations: ["turns"|"sessions"]}],
//! "scores": [{scorer, target: {kind, id}, value}], "faults": {"storage_limit": N,
//! "busy_requests": N, "histogram_too_large": true, "refused_score_targets": [ID]}}`. A seeded Scorer gets the ID Monopole's own create of it would get, and
//! a seeded Evaluation selection uses the label Monopole's Evaluation create names.
//! `storage_limit` answers any page larger than N with 503 storage_capacity_exceeded;
//! `busy_requests` answers the first N requests with 503 and `Retry-After: 0`.
//! `histogram_too_large` answers the results of Monopole's value-histogram queries (named
//! "... values by ...") with CES's 400 result-row guard. `refused_score_targets` answers a Score
//! write on any of those targets with 400, every time.

pub mod filter;

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::filter::Filter;

const PAGE_DEFAULT: usize = 100;
const RESULT_ROWS_MAX: usize = 10_000;

pub struct Fake {
    url: String,
    state: Arc<Mutex<State>>,
}

impl Fake {
    /// Serves `dataset` on 127.0.0.1 at a free port until the process exits.
    pub fn start(dataset: Value) -> Fake {
        Fake::start_on(dataset, 0)
    }

    pub fn start_on(dataset: Value, port: u16) -> Fake {
        let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind 127.0.0.1");
        let url = format!("http://{}", listener.local_addr().expect("an address"));
        let state = Arc::new(Mutex::new(State::new(dataset)));
        let shared = Arc::clone(&state);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let state = Arc::clone(&shared);
                thread::spawn(move || {
                    let _ = serve(stream, &state);
                });
            }
        });
        Fake { url, state }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// Every request so far, in arrival order.
    pub fn requests(&self) -> Vec<Value> {
        self.state.lock().unwrap().log.clone()
    }

    /// Every Score written so far, seeded ones first.
    pub fn scores(&self) -> Vec<Value> {
        self.state.lock().unwrap().scores.clone()
    }

    /// From now on, refuses every Score write on these targets, as the `refused_score_targets`
    /// fault does.
    pub fn refuse_score_targets(&self, ids: &[&str]) {
        self.state.lock().unwrap().refused_score_targets = ids.iter().map(|id| json!(id)).collect();
    }

    /// Drops every Score stored so far, as if none had been written.
    pub fn forget_scores(&self) {
        self.state.lock().unwrap().scores.clear();
    }

    /// Calls `each` with every request as it arrives, such as to append it to a file.
    pub fn on_request(&self, each: impl Fn(&Value) + Send + 'static) {
        self.state.lock().unwrap().listener = Some(Box::new(each));
    }
}

type Listener = Box<dyn Fn(&Value) + Send>;

struct Scorer {
    scorer_id: String,
    version_id: String,
    name: String,
    value_type: String,
}

struct Evaluation {
    kind: String,
    selected: Vec<(String, String)>,
}

struct State {
    dataset_id: String,
    trajectories: Vec<Value>,
    cases: Vec<Value>,
    scorers: Vec<Scorer>,
    evaluations: BTreeMap<String, Evaluation>,
    queries: HashMap<String, Value>,
    scores: Vec<Value>,
    writes: HashMap<String, (Value, Vec<String>)>,
    storage_limit: Option<usize>,
    busy: usize,
    histogram_too_large: bool,
    refused_score_targets: Vec<Value>,
    log: Vec<Value>,
    listener: Option<Listener>,
}

fn hashed(prefix: &str, key: &str) -> String {
    let digest = hex::encode(Sha256::digest(key.as_bytes()));
    format!("{prefix}-{}", &digest[..12])
}

fn scorer_key(name: &str, value_type: &str, target_kind: &str) -> String {
    format!("monopole-scorer-v1:{name}:{value_type}:{target_kind}")
}

type Answer = (u16, Value);

fn error(status: u16, code: &str, message: &str) -> Answer {
    (status, json!({"error": {"code": code, "message": message}}))
}

fn not_found(what: &str) -> Answer {
    error(404, "not_found", &format!("{what} not found"))
}

impl State {
    fn new(dataset: Value) -> State {
        let dataset_id = dataset["dataset_id"]
            .as_str()
            .unwrap_or("dataset")
            .to_string();
        let mut state = State {
            dataset_id: dataset_id.clone(),
            trajectories: array(&dataset["trajectories"]),
            cases: array(&dataset["cases"]),
            scorers: Vec::new(),
            evaluations: BTreeMap::new(),
            queries: HashMap::new(),
            scores: Vec::new(),
            writes: HashMap::new(),
            storage_limit: dataset["faults"]["storage_limit"]
                .as_u64()
                .map(|n| n as usize),
            busy: dataset["faults"]["busy_requests"].as_u64().unwrap_or(0) as usize,
            histogram_too_large: dataset["faults"]["histogram_too_large"] == json!(true),
            refused_score_targets: array(&dataset["faults"]["refused_score_targets"]),
            log: Vec::new(),
            listener: None,
        };
        for (label, kind) in [("turns", "case"), ("sessions", "trajectory")] {
            let id = hashed(
                "evaluation",
                &format!("monopole-evaluation-v1:{dataset_id}:{label}"),
            );
            state.evaluations.insert(
                id,
                Evaluation {
                    kind: kind.into(),
                    selected: Vec::new(),
                },
            );
        }
        for seeded in array(&dataset["scorers"]) {
            let (name, value_type, kind) = (
                seeded["name"].as_str().unwrap_or_default(),
                seeded["value_type"].as_str().unwrap_or("number"),
                seeded["target_kind"].as_str().unwrap_or("case"),
            );
            let made = state.scorer(name, value_type, kind);
            for label in array(&seeded["evaluations"]) {
                let id = hashed(
                    "evaluation",
                    &format!(
                        "monopole-evaluation-v1:{dataset_id}:{}",
                        label.as_str().unwrap_or_default()
                    ),
                );
                if let Some(evaluation) = state.evaluations.get_mut(&id)
                    && !evaluation.selected.contains(&made)
                {
                    evaluation.selected.push(made.clone());
                }
            }
        }
        for seeded in array(&dataset["scores"]) {
            let name = seeded["scorer"].as_str().unwrap_or_default();
            if let Some(scorer) = state.scorers.iter().find(|s| s.name == name) {
                let score = json!({
                    "score_id": format!("seed-{}", state.scores.len()),
                    "scorer_id": scorer.scorer_id,
                    "scorer_version_id": scorer.version_id,
                    "target": seeded["target"],
                    "value": seeded["value"],
                });
                state.scores.push(score);
            }
        }
        state
    }

    /// The Scorer with this create key, made on first use.
    fn scorer(&mut self, name: &str, value_type: &str, target_kind: &str) -> (String, String) {
        let key = scorer_key(name, value_type, target_kind);
        let scorer_id = hashed("scorer", &key);
        if !self.scorers.iter().any(|s| s.scorer_id == scorer_id) {
            self.scorers.push(Scorer {
                scorer_id: scorer_id.clone(),
                version_id: hashed("version", &key),
                name: name.into(),
                value_type: value_type.into(),
            });
        }
        let found = self
            .scorers
            .iter()
            .find(|s| s.scorer_id == scorer_id)
            .expect("just made");
        (found.scorer_id.clone(), found.version_id.clone())
    }

    fn version(&self, version_id: &str) -> Option<&Scorer> {
        self.scorers.iter().find(|s| s.version_id == version_id)
    }

    /// The newest Score of each selected Scorer on a target, ordered by Scorer ID.
    fn target_scores(&self, kind: &str, id: &str, selected: &[(String, String)]) -> Vec<Value> {
        let mut newest: BTreeMap<String, Value> = BTreeMap::new();
        for score in &self.scores {
            if score["target"]["kind"] == kind
                && score["target"]["id"] == id
                && selected
                    .iter()
                    .any(|(_, v)| score["scorer_version_id"] == *v)
            {
                let mut row = score.clone();
                row.as_object_mut().unwrap().remove("target");
                newest.insert(score["scorer_id"].as_str().unwrap().to_string(), row);
            }
        }
        newest.into_values().collect()
    }

    fn handle(
        &mut self,
        method: &str,
        path: &str,
        query: &Map<String, Value>,
        body: &Value,
        key: Option<&str>,
    ) -> Answer {
        let Some(rest) = path.strip_prefix("/v1/namespaces/wandb/scopes/") else {
            return not_found("route");
        };
        let route = match rest.find('/') {
            Some(at) => &rest[at..],
            None => return not_found("route"),
        };
        if self.busy > 0 {
            self.busy -= 1;
            return error(503, "busy", "no query slot free");
        }
        let parts: Vec<&str> = route.trim_start_matches('/').split('/').collect();
        match (method, parts.as_slice()) {
            ("POST", ["evaluations"]) => self.create_evaluation(body, key),
            ("POST", ["scorers"]) => self.create_scorer(body, key),
            ("GET", ["scorers", scorer, "versions", version]) => self.get_version(scorer, version),
            ("PATCH", ["evaluations", evaluation, "scorers"]) => self.select(evaluation, body),
            ("POST", ["evaluations", evaluation, "rows", "search"]) => {
                self.search(evaluation, body)
            }
            ("GET", ["evaluations", evaluation, "trajectory-rows"]) => {
                self.trajectory_rows(evaluation, query)
            }
            ("GET", ["evaluations", evaluation, "trajectory-rows", trajectory]) => {
                self.trajectory_row(evaluation, trajectory)
            }
            ("POST", ["evaluations", evaluation, "queries"]) => {
                self.create_query(evaluation, body, key)
            }
            ("GET", ["evaluations", evaluation, "queries", id, "results"]) => {
                self.results(evaluation, id, query)
            }
            ("GET", ["trajectories", trajectory, "cases"]) => {
                self.trajectory_cases(trajectory, query)
            }
            ("GET", ["trajectories", trajectory]) => match self.trajectory(trajectory) {
                Some(found) => (200, found.clone()),
                None => not_found("trajectory"),
            },
            ("GET", ["cases", case]) => match self.cases.iter().find(|c| c["case_id"] == *case) {
                Some(found) => (200, public_case(found)),
                None => not_found("case"),
            },
            ("GET", ["datasets", dataset, "trajectories"]) if *dataset == self.dataset_id => {
                let all = self.trajectories.clone();
                self.page(all, query.get("limit"), query.get("cursor"), "trajectories")
            }
            ("POST", ["scores"]) => self.write_scores(body, key),
            _ => not_found("route"),
        }
    }

    fn trajectory(&self, id: &str) -> Option<&Value> {
        self.trajectories.iter().find(|t| t["trajectory_id"] == id)
    }

    fn create_evaluation(&mut self, body: &Value, key: Option<&str>) -> Answer {
        let Some(key) = key else {
            return error(400, "missing_key", "creates need an Idempotency-Key");
        };
        let id = hashed("evaluation", key);
        let kind = body["primary_target_kind"]
            .as_str()
            .unwrap_or("case")
            .to_string();
        self.evaluations.entry(id.clone()).or_insert(Evaluation {
            kind,
            selected: Vec::new(),
        });
        (200, json!({"evaluation_id": id}))
    }

    fn create_scorer(&mut self, body: &Value, key: Option<&str>) -> Answer {
        let (name, value_type) = (
            body["name"].as_str().unwrap_or_default(),
            body["value_type"].as_str().unwrap_or_default(),
        );
        let kind = body["allowed_target_kinds"][0].as_str().unwrap_or_default();
        if key != Some(scorer_key(name, value_type, kind).as_str()) {
            return error(
                400,
                "unexpected_key",
                "the fake expects Monopole's Scorer key",
            );
        }
        let (scorer_id, version_id) = self.scorer(name, value_type, kind);
        (
            200,
            json!({"scorer_id": scorer_id, "version_id": version_id}),
        )
    }

    fn get_version(&self, scorer: &str, version: &str) -> Answer {
        match self.version(version).filter(|s| s.scorer_id == scorer) {
            Some(found) => (
                200,
                json!({"scorer_id": found.scorer_id, "version_id": found.version_id,
                       "name": found.name, "value_type": found.value_type}),
            ),
            None => not_found("scorer version"),
        }
    }

    fn select(&mut self, evaluation: &str, body: &Value) -> Answer {
        let wanted: Vec<(String, String)> = array(&body["scorers"])
            .iter()
            .map(|s| {
                (
                    s["scorer_id"].as_str().unwrap_or_default().to_string(),
                    s["version_id"].as_str().unwrap_or_default().to_string(),
                )
            })
            .collect();
        if wanted.iter().any(|(_, v)| self.version(v).is_none()) {
            return error(400, "unknown_scorer", "no such Scorer version");
        }
        let Some(found) = self.evaluations.get_mut(evaluation) else {
            return not_found("evaluation");
        };
        for pair in wanted {
            if !found.selected.contains(&pair) {
                found.selected.push(pair);
            }
        }
        let scorers: Vec<Value> = found
            .selected
            .iter()
            .map(|(s, v)| json!({"scorer_id": s, "version_id": v}))
            .collect();
        (200, json!({"scorers": scorers}))
    }

    fn selected(&self, evaluation: &str, kind: &str) -> Result<Vec<(String, String)>, Answer> {
        match self.evaluations.get(evaluation) {
            Some(found) if found.kind == kind => Ok(found.selected.clone()),
            Some(_) => Err(error(
                400,
                "wrong_kind",
                "the Evaluation has another target kind",
            )),
            None => Err(not_found("evaluation")),
        }
    }

    fn search(&self, evaluation: &str, body: &Value) -> Answer {
        let selected = match self.selected(evaluation, "case") {
            Ok(selected) => selected,
            Err(answer) => return answer,
        };
        let filter = match body["filter"].as_str().map(Filter::parse).transpose() {
            Ok(filter) => filter,
            Err(message) => return error(400, "bad_filter", &message),
        };
        let columns = &body["columns"];
        let score_columns = match columns.get("score") {
            None if columns.is_object() => Some(Vec::new()),
            None => None,
            Some(names) => {
                let mut picked = Vec::new();
                for name in array(names) {
                    let name = name.as_str().unwrap_or_default();
                    match selected
                        .iter()
                        .find(|(_, v)| self.version(v).is_some_and(|s| s.name == name))
                    {
                        Some(pair) => picked.push(pair.clone()),
                        None => {
                            return error(
                                400,
                                "unknown_column",
                                &format!("score column {name} is not selected"),
                            );
                        }
                    }
                }
                Some(picked)
            }
        };
        let mut rows: Vec<&Value> = self
            .cases
            .iter()
            .filter(|case| {
                filter
                    .as_ref()
                    .is_none_or(|f| f.matches(&|name: &str| field(&case["input"], name, None)))
            })
            .collect();
        if let Some(order) = body["order_by"].as_str() {
            let (name, descending) = match order.split_once(' ') {
                Some((name, direction)) => (name, direction.eq_ignore_ascii_case("desc")),
                None => (order, false),
            };
            let name = name.trim_start_matches("i.");
            rows.sort_by(|a, b| {
                let (a, b) = (sort_text(&a["input"][name]), sort_text(&b["input"][name]));
                if descending { b.cmp(&a) } else { a.cmp(&b) }
            });
        }
        let built: Vec<Value> = rows
            .into_iter()
            .map(|case| {
                let id = case["case_id"].as_str().unwrap_or_default();
                let mut row = Map::new();
                row.insert("case_id".into(), json!(id));
                match columns.get("input") {
                    Some(names) => {
                        let mut input = Map::new();
                        for name in array(names) {
                            let name = name.as_str().unwrap_or_default();
                            input.insert(name.into(), case["input"][name].clone());
                        }
                        row.insert("input".into(), Value::Object(input));
                    }
                    None if !columns.is_object() => {
                        row.insert("input".into(), case["input"].clone());
                    }
                    None => {}
                }
                if !columns.is_object() {
                    row.insert("output".into(), case["output"].clone());
                }
                let picked = score_columns.as_ref().unwrap_or(&selected);
                if !(columns.is_object() && picked.is_empty()) {
                    row.insert(
                        "scores".into(),
                        json!(self.target_scores("case", id, picked)),
                    );
                }
                Value::Object(row)
            })
            .collect();
        self.page(built, body.get("limit"), body.get("cursor"), "rows")
    }

    fn trajectory_row_of(&self, trajectory: &Value, selected: &[(String, String)]) -> Value {
        let id = trajectory["trajectory_id"].as_str().unwrap_or_default();
        let root = self
            .cases
            .iter()
            .find(|c| c["case_id"] == trajectory["root_case_id"])
            .map(public_case)
            .unwrap_or(Value::Null);
        json!({
            "trajectory": trajectory,
            "root_case": root,
            "scores": self.target_scores("trajectory", id, selected),
        })
    }

    fn root_input(&self, trajectory: &Value) -> Value {
        self.cases
            .iter()
            .find(|c| c["case_id"] == trajectory["root_case_id"])
            .map(|c| c["input"].clone())
            .unwrap_or(Value::Null)
    }

    fn trajectory_rows(&self, evaluation: &str, query: &Map<String, Value>) -> Answer {
        let selected = match self.selected(evaluation, "trajectory") {
            Ok(selected) => selected,
            Err(answer) => return answer,
        };
        let filter = match query
            .get("filter")
            .and_then(Value::as_str)
            .map(Filter::parse)
            .transpose()
        {
            Ok(filter) => filter,
            Err(message) => return error(400, "bad_filter", &message),
        };
        let rows: Vec<Value> = self
            .trajectories
            .iter()
            .filter(|t| {
                let input = self.root_input(t);
                filter
                    .as_ref()
                    .is_none_or(|f| f.matches(&|name: &str| field(&input, name, Some(t))))
            })
            .map(|t| self.trajectory_row_of(t, &selected))
            .collect();
        self.page(rows, query.get("limit"), query.get("cursor"), "rows")
    }

    fn trajectory_row(&self, evaluation: &str, id: &str) -> Answer {
        let selected = match self.selected(evaluation, "trajectory") {
            Ok(selected) => selected,
            Err(answer) => return answer,
        };
        match self.trajectory(id) {
            Some(found) => (200, self.trajectory_row_of(found, &selected)),
            None => not_found("trajectory row"),
        }
    }

    fn trajectory_cases(&self, id: &str, query: &Map<String, Value>) -> Answer {
        let Some(trajectory) = self.trajectory(id) else {
            return not_found("trajectory");
        };
        let cases: Vec<Value> = self
            .cases
            .iter()
            .filter(|c| c["trajectory_id"] == id && c["case_id"] != trajectory["root_case_id"])
            .map(public_case)
            .collect();
        self.page(cases, query.get("limit"), query.get("cursor"), "cases")
    }

    fn page(
        &self,
        items: Vec<Value>,
        limit: Option<&Value>,
        cursor: Option<&Value>,
        name: &str,
    ) -> Answer {
        let limit = number(limit).unwrap_or(PAGE_DEFAULT);
        if self.storage_limit.is_some_and(|most| limit > most) {
            return error(503, "storage_capacity_exceeded", "the page reads too much");
        }
        let start = cursor
            .and_then(Value::as_str)
            .and_then(|c| c.strip_prefix("at-"))
            .and_then(|c| c.parse::<usize>().ok())
            .unwrap_or(0);
        let end = (start + limit).min(items.len());
        let page: Vec<Value> = items.get(start..end).unwrap_or_default().to_vec();
        let next = if end < items.len() {
            json!(format!("at-{end}"))
        } else {
            Value::Null
        };
        (200, json!({name: page, "next_cursor": next}))
    }

    fn create_query(&mut self, evaluation: &str, body: &Value, key: Option<&str>) -> Answer {
        let Some(key) = key else {
            return error(400, "missing_key", "creates need an Idempotency-Key");
        };
        let Some(found) = self.evaluations.get(evaluation) else {
            return not_found("evaluation");
        };
        let definition = &body["definition"];
        if definition["target_kind"] != found.kind.as_str() {
            return error(
                400,
                "wrong_kind",
                "the query's target kind isn't the Evaluation's",
            );
        }
        for metric in array(&definition["metrics"]) {
            let aggregation = metric["aggregation"].as_str().unwrap_or_default();
            if !matches!(aggregation, "mean" | "count") {
                return error(
                    422,
                    "invalid",
                    &format!("metrics.aggregation: unknown value {aggregation}"),
                );
            }
            let version = metric["scorer_version_id"].as_str().unwrap_or_default();
            if !found.selected.iter().any(|(_, v)| v == version) {
                return error(400, "unknown_scorer", "the metric's Scorer isn't selected");
            }
        }
        for group in array(&definition["group_by"]) {
            if group["kind"] == "dataset_field" {
                let name = group["name"].as_str().unwrap_or_default();
                if !self.cases.iter().any(|c| c["input"].get(name).is_some()) {
                    return error(
                        400,
                        "invalid",
                        &format!("column input.{name} is not catalogued"),
                    );
                }
            }
        }
        let id = hashed("query", key);
        self.queries.insert(id.clone(), body.clone());
        (200, json!({"evaluation_query_id": id}))
    }

    fn results(&self, evaluation: &str, id: &str, query: &Map<String, Value>) -> Answer {
        let Some(body) = self.queries.get(id) else {
            return not_found("query");
        };
        if number(query.get("limit")).is_some_and(|n| n > RESULT_ROWS_MAX) {
            return error(400, "invalid", "at most 10000 result rows per request");
        }
        let Some(found) = self.evaluations.get(evaluation) else {
            return not_found("evaluation");
        };
        let definition = &body["definition"];
        if self.histogram_too_large && str_of(&body["name"]).contains(" values by ") {
            return error(400, "invalid", "at most 10000 result rows per request");
        }
        let kind = found.kind.as_str();
        // Each target: (ID, root or Case input, depth).
        let targets: Vec<(String, Value, Value)> = if kind == "case" {
            self.cases
                .iter()
                .map(|c| (str_of(&c["case_id"]), c["input"].clone(), Value::Null))
                .collect()
        } else {
            self.trajectories
                .iter()
                .map(|t| {
                    (
                        str_of(&t["trajectory_id"]),
                        self.root_input(t),
                        t["depth"].clone(),
                    )
                })
                .collect()
        };
        let newest = |target: &str, version: &str| -> Option<Value> {
            self.scores
                .iter()
                .rev()
                .find(|s| {
                    s["target"]["kind"] == kind
                        && s["target"]["id"] == target
                        && s["scorer_version_id"] == version
                })
                .map(|s| s["value"].clone())
        };
        let by_name = |name: &str| -> Option<String> {
            found
                .selected
                .iter()
                .find(|(_, v)| self.version(v).is_some_and(|s| s.name == name))
                .map(|(_, v)| v.clone())
        };
        let mut groups: BTreeMap<String, (Value, Vec<String>)> = BTreeMap::new();
        for (target, input, depth) in &targets {
            let values: Vec<Value> = array(&definition["group_by"])
                .iter()
                .map(|group| match group["kind"].as_str() {
                    Some("dataset_field") => {
                        input[group["name"].as_str().unwrap_or_default()].clone()
                    }
                    Some("depth") => depth.clone(),
                    Some("score") => by_name(group["name"].as_str().unwrap_or_default())
                        .and_then(|version| newest(target, &version))
                        .unwrap_or(Value::Null),
                    _ => Value::Null,
                })
                .collect();
            let values = Value::Array(values);
            groups
                .entry(values.to_string())
                .or_insert_with(|| (values.clone(), Vec::new()))
                .1
                .push(target.clone());
        }
        let rows: Vec<Value> = groups
            .into_values()
            .map(|(values, members)| {
                let metrics: Vec<Value> = array(&definition["metrics"])
                    .iter()
                    .map(|metric| {
                        let version = metric["scorer_version_id"].as_str().unwrap_or_default();
                        let found: Vec<f64> = members
                            .iter()
                            .filter_map(|t| newest(t, version))
                            .filter_map(|v| match v {
                                Value::Bool(b) => Some(f64::from(u8::from(b))),
                                Value::Number(n) => n.as_f64(),
                                _ => None,
                            })
                            .collect();
                        let value = match metric["aggregation"].as_str() {
                            Some("count") => json!(found.len()),
                            _ if found.is_empty() => Value::Null,
                            _ => json!(found.iter().sum::<f64>() / found.len() as f64),
                        };
                        json!({"name": metric["name"], "value": value})
                    })
                    .collect();
                json!({"group": values, "targets": members.len(), "metrics": metrics})
            })
            .collect();
        self.page(rows, query.get("limit"), query.get("cursor"), "rows")
    }

    fn write_scores(&mut self, body: &Value, key: Option<&str>) -> Answer {
        let Some(key) = key else {
            return error(400, "missing_key", "creates need an Idempotency-Key");
        };
        if let Some((seen, ids)) = self.writes.get(key) {
            if seen == body {
                return (200, json!({"score_ids": ids}));
            }
            return error(
                409,
                "idempotency_conflict",
                "the key was used for another body",
            );
        }
        if array(&body["scores"])
            .iter()
            .any(|score| self.refused_score_targets.contains(&score["target"]["id"]))
        {
            return error(400, "invalid", "the Score write was refused");
        }
        let mut ids = Vec::new();
        for (index, score) in array(&body["scores"]).into_iter().enumerate() {
            let version = score["scorer_version_id"].as_str().unwrap_or_default();
            if self
                .version(version)
                .is_none_or(|s| s.scorer_id != score["scorer_id"])
            {
                return error(400, "unknown_scorer", "no such Scorer version");
            }
            let id = hashed("score", &format!("{key}:{index}"));
            let mut stored = score.clone();
            stored["score_id"] = json!(id);
            self.scores.push(stored);
            ids.push(id);
        }
        self.writes.insert(key.into(), (body.clone(), ids.clone()));
        (200, json!({"score_ids": ids}))
    }
}

fn public_case(case: &Value) -> Value {
    let mut out = case.clone();
    if let Some(map) = out.as_object_mut() {
        map.remove("trajectory_id");
        map.entry("child_trajectory_ids").or_insert(json!([]));
    }
    out
}

fn field(input: &Value, name: &str, trajectory: Option<&Value>) -> Value {
    if name == "depth" {
        return trajectory.map_or(Value::Null, |t| t["depth"].clone());
    }
    input[name.trim_start_matches("i.")].clone()
}

fn sort_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn array(value: &Value) -> Vec<Value> {
    value.as_array().cloned().unwrap_or_default()
}

fn str_of(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

fn number(value: Option<&Value>) -> Option<usize> {
    match value? {
        Value::Number(n) => n.as_u64().map(|n| n as usize),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}

fn decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'+' => out.push(b' '),
            b'%' if at + 2 < bytes.len() => match u8::from_str_radix(&text[at + 1..at + 3], 16) {
                Ok(byte) => {
                    out.push(byte);
                    at += 2;
                }
                Err(_) => out.push(b'%'),
            },
            byte => out.push(byte),
        }
        at += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn serve(stream: TcpStream, state: &Mutex<State>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let mut parts = line.split_whitespace();
        let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
            return Ok(());
        };
        let (method, target) = (method.to_string(), target.to_string());
        let (mut length, mut key, mut chunked, mut close) = (0usize, None, false, false);
        loop {
            let mut header = String::new();
            reader.read_line(&mut header)?;
            if header.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':') {
                let value = value.trim();
                match name.to_ascii_lowercase().as_str() {
                    "content-length" => length = value.parse().unwrap_or(0),
                    "idempotency-key" => key = Some(value.to_string()),
                    "transfer-encoding" => chunked = value.eq_ignore_ascii_case("chunked"),
                    "connection" => close = value.eq_ignore_ascii_case("close"),
                    _ => {}
                }
            }
        }
        let mut body = Vec::new();
        if chunked {
            loop {
                let mut size = String::new();
                reader.read_line(&mut size)?;
                let size = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
                let mut chunk = vec![0; size + 2];
                reader.read_exact(&mut chunk)?;
                if size == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..size]);
            }
        } else {
            body.resize(length, 0);
            reader.read_exact(&mut body)?;
        }
        let body: Value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap_or(Value::Null)
        };
        let (path, raw_query) = target.split_once('?').unwrap_or((&target, ""));
        // The scope segment stays percent-encoded, so a scope holding `/` stays one segment.
        let path = path.to_string();
        let mut query = Map::new();
        for pair in raw_query.split('&').filter(|p| !p.is_empty()) {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            query.insert(decode(name), json!(decode(value)));
        }
        let (status, answer) = {
            let mut state = state.lock().unwrap();
            let entry = json!({
                "method": method,
                "path": path,
                "query": query,
                "key": key,
                "body": body,
            });
            if let Some(listener) = &state.listener {
                listener(&entry);
            }
            state.log.push(entry);
            state.handle(&method, &path, &query, &body, key.as_deref())
        };
        let text = answer.to_string();
        let extra = if status == 503 {
            "Retry-After: 0\r\n"
        } else {
            ""
        };
        write!(
            writer,
            "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}{}\r\n{text}",
            text.len(),
            if close { "Connection: close\r\n" } else { "" }
        )?;
        writer.flush()?;
        if close {
            return Ok(());
        }
    }
}
