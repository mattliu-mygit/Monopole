# weave-agent-signals

Monopole provides layered evaluation and human-reviewed instruction improvement
for agent sessions that `weave-agent-adapter` writes to the CoreWeave
Evaluations service (CES). It reads and scores those sessions, writes CES Scores,
analyzes regressions, and manages human-reviewed instruction promotion. The
package and CLI remain `weave-agent-signals`.

## Communication

For direct questions, answer concisely—usually one or two sentences plus only
the minimum useful elaboration. Let follow-up questions drive deeper
explanation instead of preemptively expanding into a full walkthrough.

## Engineering proportionality

Optimize guarantees and architecture for the service's actual product goals and
risk level. A service does not need to be perfect when the implementation,
operational, or maintenance cost of stronger guarantees is substantially larger
than their practical benefit. For meaningful design choices, compare the
benefits, costs, failure modes, and reversibility explicitly, then choose the
simplest design whose tradeoffs are acceptable. Do not preserve complexity only
because it provides a theoretically stronger guarantee.

Match planning and documentation effort to the size of the change. Small,
localized changes normally need only a concise implementation outline in the
task; do not create standalone design or plan documents unless the behavior,
architecture, or tradeoffs are genuinely complex or the user requests one.

## Setup

Python 3.11 or newer is required. Use the lockfiles rather than ad hoc installs:

```bash
uv sync --frozen --all-extras
cd page && npm ci
```

The CES scope and Dataset come from the adapter's
`~/.weave-agent-adapter/evaluations.json`, or the `--ces-*` flags and
`WEAVE_AGENT_SIGNALS_CES_*` env vars. Credentials come from `WANDB_API_KEY` or the
`api.wandb.ai` entry in `~/.netrc`.

## Verification

Run backend gates from the repository root:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src/ tests/
.venv/bin/ruff format --check src/ tests/
```

Run the Prompting Time plugin page's gates from `page/`, whose
`@prompting-time/ui` dependency is the npm package Prompting Time publishes:

```bash
npm test
npm run typecheck
npm run build
npm run check:types
```

Run the Rust port's gates from the repository root. `bin/monopole` runs the
actions in its `ported` list through `libexec/monopole` (built from `crates/`;
in a checkout `cargo build --release && install -m 755 target/release/monopole
libexec/monopole`) and the rest, or all when that binary is missing, through
Python. `scripts/shadow -- <action args>` runs an action both ways on copies of
the state folder and run database and prints any difference:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`crates/ces/tests/fixtures/golden.json` is Python's canonical JSON, digests, and
Idempotency-Keys (`scripts/golden_ces.py`); the Rust port must match it byte for
byte. Live CES fixtures are recorded from read-only GETs into a private file
outside the repository and replayed with `MONOPOLE_CES_RECORDED=<file> cargo
test -- --ignored`.

`crates/ces-fake` is a stand-in for CES over HTTP serving a synthetic Dataset
(`crates/ces-fake/fixtures/dataset.json`, from `scripts/fake_ces_dataset.py`);
Rust tests run actions against it. `scripts/shadow_ces.py -- <action args>`
runs a CES action through Python and Rust, each against its own fake, and
compares output and the request sets, idempotency keys included; `score` and
`backfill` write under the fixed pass `WEAVE_AGENT_SIGNALS_PASS_ID` (for tests
only), so their Score bodies and keys must match. `scripts/golden_scorers.py`
records every scorer regex on a shared corpus and the Scores of synthetic
sessions, which the Rust scorers must reproduce. `scripts/golden_cli_providers.py`
records what a stand-in claude/codex/devin CLI (`crates/eval/tests/fixtures/fake-judge-cli`)
receives from the confined CLI judge (argv, environment, working folder, stdin,
prompt/schema/config files, HOME), which `crates/eval/src/judges/cli.rs` must match;
`scripts/golden_windows.py` records sliding judging's window plans and renderings;
`scripts/golden_sliding.py` records sliding judging's digest, window, and merge
prompts, bound schemas, request identities, and response-parser errors, which
`crates/eval/src/judges/{sliding,contracts}.rs` must match byte for byte;
`scripts/golden_plan.py` records canonical judging plans and their IDs;
`scripts/golden_http_inference.py` records the HTTP judge client's requests, waits,
events, and results against scripted provider answers;
`scripts/golden_netrc.py` records Python's netrc parse and set-key's ~/.netrc edit.
`scripts/shadow_providers.py` runs check-providers, set-key, and sign-in both ways
against fake CLIs and a local stand-in for W&B Inference and OpenAI, which the
Rust binary reaches through `MONOPOLE_TEST_INFERENCE_BASE` and
`MONOPOLE_TEST_OPENAI_BASE` (tests only).

`check:types` checks that `page/src/shared/api.gen.ts` matches the pydantic
models the actions print; `npm run generate:types` rewrites it.

Tests use synthetic spans and mocked HTTP. Prefer focused tests while iterating,
then run all gates before declaring completion.

## Architecture map

- [`specs/DESIGN.md`](specs/DESIGN.md) — product purpose and system overview
- [`specs/01-ces-io.md`](specs/01-ces-io.md) — session reads, Scores, pinning, writes
- [`specs/02-evaluation.md`](specs/02-evaluation.md) — deterministic and model
  evaluation, sliding context policy, fixed-panel aggregation, and inference trust
- [`specs/03-analysis-monitoring.md`](specs/03-analysis-monitoring.md) —
  comparable evidence, trends, coaching, and alerts
- [`specs/04-evaluation-runs.md`](specs/04-evaluation-runs.md) — reproducible runs,
  review, promotion, and the Prompting Time plugin
- `src/weave_agent_signals/` — CES I/O (`ces_client` for HTTP, `ces_sessions` for
  rebuilding sessions from Cases, `ces_queries` for EvaluationQueries),
  evaluation, analysis (`patterns`, with interval statistics in `stats`), CLI,
  and API
- `src/weave_agent_signals/runs/` — durable run, reflection, review, and
  promotion lifecycle
- `src/weave_agent_signals/plugin/` and `page/` — Monopole as a Prompting Time
  plugin: its JSON actions and the page Prompting Time shows
- `tests/` — domain-organized Python tests; page tests sit beside `page/src/`

Specifications describe product intent, observable behavior, boundaries,
invariants, tradeoffs, and current architecture. Do not duplicate class/function
inventories, schemas, route tables, algorithms, or framework details that an
agent can read from source, CLI help, or tests.

## Current commands

The installed entry point is `weave-agent-signals`. Use command `--help` for
arguments and defaults.

- `score` — deterministic recent scoring
- `backfill` — paginated historical scoring
- `judge` — sliding-window session rubric inference
- `inspect` — read-only session and Score inspection
- `analyze` — summary, cohort, trend, and coaching analysis
- `monitor` — deduplicated regression alerts
- `reflect` — proposal preview only
- `serve` — the legacy Python server (superseded by `monopole daemon`; to be removed)
- `plugin` — the JSON actions Prompting Time runs, as
  `prompting-time-plugin.json` declares them through `bin/monopole`

Evaluation-run persistence, proposal editing, promotion, and receipts are
plugin-page behavior (`plugin` actions); standalone reflection does not mutate
managed files.

Commands exit 2 on a configuration error (`ConfigurationError`: missing CES
settings or credentials, an unknown model choice, a Dataset without `day`), 3 on
a CES or API error, and 1 on any other error.

## Prompting Time plugin

- `prompting-time-plugin.json` must fit Prompting Time's manifest schema, which
  rejects unknown keys. `schemas/prompting-time-*.json` are exact copies of
  Prompting Time's schemas; recopy them rather than editing them.
- Only one daemon (or legacy server) may use a run database: each holds an
  exclusive lock on `<db>.daemon-lock`, and `bin/monopole-run` allows one daemon
  per state folder. Run actions hand stages to the daemon through
  `runs.stage_claim` (NULL = waiting); never run paid stage work in an action.
- Plugin state (settings, provider check and sign-in, tool runs, the OpenAI key,
  and the `runs-changed` file Prompting Time watches) lives in
  `$XDG_STATE_HOME/monopole`, default `~/.local/state/monopole`; tests point
  `XDG_STATE_HOME` at a temporary folder.
- An action marked `confirm: true` must accept `--print`, which only saves and
  fingerprints its request, and `--expect <sha256>`, which runs only when the
  request rebuilt now, never the saved file, still has that fingerprint. Mark
  paid, CES-writing, and destructive actions confirm.
- A refused action prints its reason to stderr and exits 1, or 13 when a
  confirmed request changed, so Prompting Time previews it again and asks.
- Review actions name the review revision the page read (`--revision`, and
  `--draft-revision` while a draft is saved) and exit 10 when the run store's
  compare-and-swap refuses them, so the page reads the run again.
- Never run a real provider login command in tests; use fake CLIs on a temporary
  `PATH`. Starting a real `codex login` deletes the user's Codex login.

## Code conventions

- Scorer names normally use `<category>.<subcategory>`; the aggregate turn
  efficiency scorer remains `efficiency`.
- Feedback types use `weave_agent_signals.<scorer_name>`.
- Ratings are booleans or finite floats in `[0, 1]`, always use higher-is-better
  direction, and declare turn/session granularity.
- Measurements (`measure.*`, catalog kind `measurement`) are numbers with no
  better direction, such as turns or tokens. Queries sum and count them; they
  never enter rating summaries, the A/B leaderboard's ratings, trends, alerts,
  or coaching. Dimensions (`dim.*`, catalog kind `dimension`) are strings, such
  as the repository, that queries group sessions by; they are neither ratings
  nor measurements. Mark any new non-rating Scorer with its catalog kind so
  rating paths skip it.
- Payloads include scorer version and score time; scorer-specific data belongs
  under `payload.details`.
- Trends place a turn Score on its turn Case's `day` field and a session Score on its
  session's `dim.day` Score, not on their write time. Reflection's digest, which reads only
  the raw Scores it pins, places each on the UTC day of `details.turn_started_at`.
- `--force` writes newer Scores under a new pass; nothing is purged, and reads take
  the newest Score per Scorer.
- Evaluation runs pin exact trace identities and configuration before work.
- Judging pins its context policy, complete raw-turn coverage, reviewer-specific
  window plans, and digest/window/merge protocol before inference.
- Judge feedback is session-only. Ordinary analysis requires a complete review
  and a fully identified comparison context.
- Runs pin model and rubric catalog versions, rubric thresholds, proposal
  writer, one through three ordered judge choices, and proposal evaluator;
  recommendations never remain runtime defaults.
- Runs pin one pipeline version in their effective configuration; each stage
  fails closed before external work when that version is incompatible.
- Persisted judging artifacts are content-authenticated and reusable only when
  their exact plan, reviewer, protocol, model, phase, and schema still match.
- Explicit judge overrides are honored in order. Family overlap and low
  diversity warn for bias risk but do not silently replace selected models.
- Review scores belong to immutable whole-bundle revisions, not individual files.
- Reflection pins separate proposal-writer and evaluator models plus a candidate
  budget (default three), and stops after two consecutive scored, distinct,
  non-baseline candidate iterations without a better predicted evaluator score.
- Reflection score basis is `predicted_evaluator`; it is not a verification run.
- A local CLI provider is one name in `LOCAL_CLI_PROVIDERS` (`judges/process.py`)
  and one `_PROVIDERS` entry (`judges/cli_backend.py`) holding its command,
  environment, cleanup, and answer parsing.
- Local judge and reflection CLIs receive only platform essentials and stored
  credential locations, never arbitrary parent secrets or token/proxy variables.
  Claude is tool-disabled. Codex uses a deny-by-default filesystem profile with
  an isolated `HOME`; only its empty workspace and minimal runtime paths are
  readable, and network, web search, apps, login shells, customizations, and
  persistence are disabled.
  Devin, which runs Claude models without the `claude` CLI, can't turn its tools
  off. It runs with an isolated `HOME` that links only Devin's stored login, so
  the user's rules, config, and plugins don't load, and with an explicit
  `--config` in that home that denies every tool (read, edit, grep, glob, exec,
  fetch, MCP). It starts from an empty workspace with the prompt in a file
  outside it, and each call's session is deleted when the call ends. Devin still
  loads plugins its account's team manages; the deny rules block their tools.

## CES correctness checklist

These constraints are operationally dangerous to get wrong. The details live in
[`specs/01-ces-io.md`](specs/01-ces-io.md).

1. A turn's identity is its first Case ID. Turn Scores target that Case, and run
   cohorts pin every member Case ID; never rebuild a turn's identity another way.
2. CES filters cannot range-compare string fields. Scan newest first and stop at
   the bound instead of filtering on `started_at`.
3. Every create carries an `Idempotency-Key` built from its content. Score keys
   include the pass ID and a body digest, so a retry replays and a changed body
   writes a newer Score. Never reuse a key for different content.
4. Reads return the newest Score per Scorer. Rescoring writes newer Scores; there
   is no purge.
5. Only finished judge reviews write Scores, and each rubric and panel has its
   own Scorer.
6. CoreWeave Serverless Inference is `https://api.inference.wandb.ai/v1` and
   requires bearer W&B auth plus `OpenAI-Project: {entity}/{project}`. HTTP 402
   means credits are disabled.

## Run and promotion safety

Do not simplify away cohort/config pinning, reflection-input provenance, review
compare-and-swap revisions, cancellation coordination, whole-scope drift checks,
per-file atomic writes and outcomes, or monotonic progress accounting. They
protect current correctness and auditability. Promotion intentionally does not
journal, roll back, or recover a multi-file transaction; completed files may
remain applied when a later file fails.

The local run database is disposable pre-release state. Do not add schema
migrations or retired payload adapters unless the product support policy changes.
