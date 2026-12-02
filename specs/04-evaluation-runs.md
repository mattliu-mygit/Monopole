# Evaluation runs

Evaluation runs make scoring, judging, reflection, review, and promotion
reproducible. They persist every important input boundary so the product can
show what was evaluated, what is proposed, and what will change.

## Pinned execution

The pipeline is linear:

```text
created -> scoring -> judging -> reflecting -> complete
```

`failed` and `cancelled` are terminal exits. Selection, configuration, and
automatic chaining are mutable only while a run is created. Starting requires
an explicit nonempty session selection.

New-run setup remains an unpersisted browser draft until the user starts
scoring. Starting creates the run, saves its requested inputs, and advances it;
opening the setup form alone does not add a run. Users may permanently delete
created, complete, failed, or cancelled runs and their owned audit records after
explicit confirmation. Active scoring, judging, or reflecting runs must be
cancelled before deletion so workers cannot write to a removed run.

Start atomically pins:

- the ordered turn cohort and its session identities;
- the evaluated model family, model ID, and effort level for every pinned turn. A
  turn that records no model, such as a `/compact`, takes the model and effort of
  the closest earlier pinned turn in its session, else the first later one;
- the resolved model and rubric catalogs, including each model's context
  capacity, reading budgets, and token-counter identity;
- the proposal writer, one through three ordered run judges, and proposal evaluator;
- rubric versions, thresholds, judging context policy, candidate-attempt budget,
  and other effective configuration; and
- one pipeline version.

Later stages re-query only the pinned traces and restore their stored order.
Missing or identity-changed evidence fails the run. Newly recorded turns cannot
enter an active cohort. Before inference, judging separately pins complete raw
session coverage, a planned-or-skipped disposition for every selected reviewer
per session, every applicable reviewer's bounded window plan, and the exact
digest/window/merge protocol. Authentication recomputes applicability and the
window plan before external work rather than trusting a self-consistent stored
disposition. Reflection applies the same evidence-eligibility boundary as
analysis, then pins the exact eligible feedback records it consumes and an
exact baseline bundle before generating proposals. Audit-only judgment rows are
neither pinned as reflection evidence nor sent to proposal models.

Each stage has an explicit success marker distinct from the presence of a
partial result. Manual continuation requires that marker. Automatic handoff
persists success and the next status together.

After restart, compatible digest, window, merge, and reflection work may be
finalized or resumed from persisted evidence without repeating paid work.
Judge calls are reusable only when their request identity binds the exact model,
messages, response schema, options, and protocol, and their validated result is
still present. Incomplete outcomes may resume from valid earlier calls;
incompatible or tampered records fail
visibly instead of being adapted. Cancellation consults durable state,
terminates active model processes, and cannot interleave with protected
external write batches or finalized review evidence.

## Model roles and activity

Runs pin four independent roles:

1. the proposal writer generates candidate Markdown bundles;
2. run judges evaluate complete sessions through sliding raw windows and a final
   merge;
3. the proposal evaluator predicts whole-bundle scores for Past A and candidate
   revisions, then authors one blinded verification task package for the
   provisional B; and
4. a separately pinned A/B verification panel compares A and the provisional B
   on that task.

The form uses catalog-backed selectors with user overrides allowed. It shows
the configuration only once sessions are selected and the judging token
estimates it requests for exactly those sessions arrive, then preselects the
recommendations that fit every selected session, and keeps following the
selection until the user changes a choice. Normal judging recommends up to
three fitting reviewers from distinct model families, recommended models first;
A/B verification independently recommends one and permits one through three.
When no model fits a role, its recommendation stays selected and the capacity
error blocks starting.
The user's `models` setting, when it names a listed model with the role,
replaces that role's catalog recommendation for new runs, so switching the CLI
a role runs on is a settings change; a chosen evaluator becomes the only
evaluator preference. It changes the model catalog version like any other
recommendation change, and runs already created keep what they pinned.
The evaluator recommendation prefers a different model family from the writer
when available, but explicit compatible choices remain authoritative and
produce visible bias warnings rather than silent replacement.

Reflection records semantic activity rather than raw process logs. Its progress
contains phase, status, start time, configured attempt budget, and monotonic
counts for attempted, valid, rejected, and evaluated proposals. Shared bounded
event rows may identify role, model, attempt, evaluation, score, changed
paths, and safe failure evidence. Rejected writer output keeps a digest and a
bounded redacted structural excerpt, never proposal bodies, prompts, reasoning,
credentials, or arbitrary subprocess output.

Progress is observational. Failure to publish an activity update cannot change
judging, candidate generation, evaluation, or selection.

Judging progress separately reports planned sessions, turns, raw windows,
applicable reviewer attempts, and unique completed digest, window, and merge
calls. Capacity-skipped reviewers remain visible with the sole skip reason
`insufficient_context_capacity`, but perform no inference, do not count as
failed or completed attempts, and have zero planned model work. If every
reviewer for a session is skipped, its rubrics are auditable not-evaluable
outcomes and the run continues without opening a model client for that work.
Reused calls retain ordered inference provenance without incrementing
unique completed-work counts.

Scoring, judging, and reflection append to one bounded chronological event table
and retain one current plain-language stage status. Semantic events identify session, rubric, reviewer,
digest, window, merge, and feedback-write work. Local CLI transport events make
retries, recovery, and terminal request failures visible with safe diagnostic
metadata: model, request attempt, elapsed time, categorical reason, exit code,
prompt and output sizes, estimated input and context limits, output mode, and a
content hash. Exact prompt echoes are removed before failure classification and
hashing. A recognized provider error envelope may additionally contribute only
its HTTP status, error code, and a bounded redacted message. Prompts, raw model
output, credentials, and unstructured provider output are never stored in
progress. The product emphasizes the current operation, failures, retries, and
recoveries, including digest, window, and merge boundaries. Low-level transport
attempts and cache-reuse events remain available through a debug-event control
across refreshes.

## Managed instruction targets

Reflection runs and standalone `reflect` require one closed, versioned JSON target
registry. Exact file entries admit one Markdown file and may point inside or
outside Git. Skill collection entries admit only direct
`<validated-skill-name>/SKILL.md` children beneath one configured root; they do
not grant recursive or wildcard Markdown access. Markdown-root entries capture
and update only their explicit relative `files`. When `allow_create` is true,
they admit new recursive `.md` paths beneath the root.

The service exposes stable registry locators to models, not absolute paths.
Relative configured paths resolve from the registry document, while absolute
and tilde paths support global instruction files. Duplicate or overlapping
targets, path escape, non-Markdown exact files, invalid UTF-8, and symlinks at a
target or existing parent fail before model work. The registry manifest and
digest are pinned with reflection input.

Each registry target may include a concise model-facing description of its
purpose and when instructions in that target should be updated or created. The
pinned proposal scope presents that description together with the target kind,
stable ID, allowed actions, and locator format. It never exposes filesystem
paths. These profiles help the proposal writer choose the right managed target;
the registry remains authoritative and rejects any unadmitted action or locator.

A proposal may create or update admitted files. Before target publication, new
Markdown-root paths are added to the registry with an atomic compare-and-swap
write. Registry drift or registration failure blocks every target write. A
failure before any target is published restores registrations added by that
attempt so the pending review can retry against the same A. A partial terminal
promotion may retain an explicitly registered absent target. Delete, archive,
rename, and broad update discovery are not supported.

## Reflection

The proposal writer and evaluator are separate pinned models. A run allows one
through ten proposal attempts, with three by default. Invalid proposals are
recorded and may be followed by another attempt. Reflection stops early after
two consecutive scored attempts fail to improve the best predicted evaluator
score; rejected or duplicate revisions do not falsely count as scored
non-improvements.

Writer, evaluator, run-judge, and A/B-judge choices all resolve through one
versioned model catalog. A model's provider-qualified ID is the durable
selection and audit identity; its pinned provider and exact provider model name
determine whether the call uses Claude, Codex, Devin, CoreWeave
Serverless Inference, or OpenAI. Roles may independently select models from
different providers.

Every proposal is a complete action set against A, not an unstructured patch.
The writer must return valid create or update actions for registry locators,
and a no-op proposal is rejected. Candidate provenance must map
unambiguously to a successful generation attempt.
All structured writer, evaluator, task-author, and paired-judge requests include
their exact schema and schema-owned canonical examples. A second example is
included only when the contract has a materially different valid mode.

The proposal evaluator scores exact immutable bundle revisions. Its output is a
predicted artifact-quality score over the pinned evaluation feedback, not a
verification run. Evaluation failure or an invalid score cannot become scored
evidence. The baseline and each candidate retain evaluator identity, score, and
rationale; generation attempts retain writer identity, outcome, usage, changed
paths, and safe rejection evidence.

The predicted scores choose one provisional B. A provisional B that strictly
beats A remains available for human review even when paired verification is
incomplete or invalid. Ties keep the earliest revision, so A wins a
predicted-score tie.
When eligible feedback or managed targets are empty, reflection performs no
model calls and records why it did not run.
Valid deterministic scores are eligible; model judgments are eligible only as
complete current session judgments with fully identified comparison context.
When every proposal is invalid, the product still shows evaluated A and the
failed-attempt audit. When A beats every valid B, alternatives remain read-only
evidence and no promotion review is created. When B wins the predicted
comparison, the product creates a pending review for that exact provisional B
regardless of the paired-verification outcome.

## Paired sandbox verification

After a provisional B is selected, the proposal evaluator acts as a
blinded material planner and task author. A first structured call receives the
pinned bounded evaluation digest, a compact deterministic summary of the
seed workspace with managed instruction contents removed, and the workspace's
file-count and file-size limits, and selects a setup
mode plus pinned public materials for a fresh analogous task. After those
materials are fetched, a second structured call receives their bounded path
manifest and authors the prompt, measurable goal, task-specific judging
criteria, descriptive starting-state checks, and declarative file, executable,
and Git-metadata prerequisites. Neither call sees an instruction bundle, arm
identity, or evaluated agent identity. The generated task is grounded in the
currently fetched revision; it does not claim to replay the historical task or
source tree exactly.

Public source preparation is deliberately narrow. A material may name an HTTPS
Git repository on GitHub, GitLab, Bitbucket, or Codeberg and a safe relative
destination. Trusted service code resolves the repository's advertised `HEAD`
to a full commit SHA before constructing the pinned material plan; the model
does not supply revisions. Model-authored host shell commands, credentials,
private sources, and moving branches are rejected. A repository that cannot be
resolved anonymously, or whose fetched files cannot be prepared, such as one over
the workspace's file limits, is rejected and returned to the planner for a
different public-only analogous material choice, for at most three complete
planning attempts. The service fetches each pinned revision once into a temporary checkout,
checks symlinks out as plain files holding their targets, and excludes Git
metadata before task authoring. In `prepared_workspace` mode,
it overlays the fetched files on the common execution workspace before forking
A and B. In `agent_bootstrap` mode, fetched files are authoring context only;
both agents receive the same pinned material specification and must perform the
requested clone or other repository setup themselves. A prepared task cannot
require Git metadata. Exact required files are checked against the common
initial snapshot. The task author checks its own task against that snapshot
first and gets one corrective attempt when the task names a missing file; a
second invalid task remains visible in the run and fails closed before sandbox
preflight. When the sandbox runtime declares the executables its image provides,
both calls receive that list, and a required executable outside it fails the
same check, with the same one correction, before any sandbox boots. One disposable sandbox verifies the pinned harness and
required executable names before either arm starts. Fetch, file-preflight, or
capability-preflight failure invalidates the task without running A or B. The
product does not choose a different harness by task category; coding and
research tasks use the same configured runtime boundary. Author-supplied
starting-state checks remain task and judge context; they are not executed as
arbitrary host commands.

The service creates two concurrent local Smol Machines microVMs from one
content-addressed OCI image or digest-authenticated local `.smolmachine`
artifact. Each receives a private copy of the same prepared or bootstrap
workspace snapshot, allowlisted environment, declared config and credential files,
network policy, memory, timeout, and command. Memory defaults to 4 GiB per
machine, because Smol's own default is too small for an agent. The image digest
pins the remaining
toolchain and filesystem. A gets
the captured managed Markdown; B gets exactly the provisional bundle changes.
The Smol CLI owns machine lifecycle and agent execution, because the SDK cannot
create a local machine from the pinned image. File payloads never appear in
process arguments, file transfer avoids the CLI's unreliable stdin and copy
paths, and cancellation stops a transfer between steps. On macOS, deleting a
machine also detaches its disk image and removes its exact cache directory
([upstream observations](../docs/upstream-smol-issues.md)).
Managed paths beneath the configured workspace remain in `/workspace`;
managed paths beneath the host home are mirrored at the corresponding guest
home path. Materialization proves that these declared Markdown paths are the
only initial differences. There are no live host mounts.

The evaluated turn cohort must identify one model, family, and effort level.
That identity selects the Codex or Claude CLI command; the guest CLI version
must equal the pinned host version before either task counts. The immutable
runtime image supplies the CLI, repository toolchain, and excluded dependency
trees. Explicit runtime files reproduce local CLI configuration or stored
credentials without persisting their contents. Every forwarded environment
value and runtime file is named and content-hashed in the execution identity.

Both agent processes receive the same task package and run until they exit or
reach the pinned timeout. The example runtime defaults to 1,800 seconds, while
the deployed runtime may pin another positive timeout for longer experiments.
A nonzero exit, timeout, or unsuccessful task is
behavioral evidence. VM creation, image, workspace setup, harness preflight, or
artifact-extraction failure makes the pair incomplete and is not scored as an
agent failure. Workspace file count, per-file bytes, total bytes, archive bytes,
process-output capture, and persisted text diffs are bounded; exceeding a
sandbox evidence bound fails infrastructure closed rather than exhausting the
service. Dependency and cache trees excluded from the frozen source snapshot
are also excluded from final artifact capture in both arms.

The separately configured ordered panel of one through three A/B judges then
receives blinded arm labels, the task package, bounded transcripts, exit
outcomes, artifact counts, bounded changed-file diffs, and the exact run
rubrics. Managed instruction
paths, shortened path forms, and contents are excluded from artifact counts,
transcript evidence, and diff evidence so they cannot reveal which blinded arm
received A or B. The complete request, including its schema, is token-counted
against each configured judge and evidence is reduced
deterministically before inference when necessary. Each judge first decides
whether the task was achievable, workspace-applicable, and fair; an invalid-task
panel majority fails closed without selecting either arm. The A/B catalog
recommendation is one judge by default for cost, independent of the three-judge
normal evaluation recommendation; users may explicitly choose two or three. A
multi-model A/B panel receives the same family-diversity and evaluated-family
bias warnings as the normal judge panel. A
strict panel majority selects A or B; otherwise the result is a tie. Each panel
member uses the backend pinned by its own selected model descriptor. A complete
B win marks the provisional candidate as sandbox verified. An A win, tie,
invalid task, or incomplete comparison does not erase the predicted result or
make B read-only; it marks B unverified. Promoting an unverified B requires an
explicit human acknowledgement. The task, execution identity, arm evidence,
blinded verdicts, per-rubric A/B scores, signed deltas, transcripts, and
changed-file diffs remain attached to the immutable reflection result and are
lazily inspectable in review. A decided comparison is also saved to CES as a
record, never as part of the result: the reflection result names the saved
Comparison and verdict Score, or keeps why saving failed, such as
`weave-agent-adapter` missing from the daemon's PATH, without failing the run.

## A, B, and C

- **A — Past** is the exact evaluated baseline and owns its score.
- **B — Proposed** is an exact immutable generated bundle and owns its predicted
  score, rationale, A-to-B delta, writer provenance, evaluator provenance, and
  paired sandbox evidence when it is the provisional candidate.
- **C — Edited proposal** is optional user-edited content derived from selected
  B. It is not evaluated and never inherits B's score.

A score belongs to a complete bundle revision, not an individual file. The
review keeps relevant Markdown snapshots and diffs beside the whole-bundle
scores so a user can audit interactions across multiple changed files.

For the selected proposal, review presents one affected-file selector above a
two-column workspace. The left column is an editable monospaced B-or-C editor
with line numbers and a total line count. The right column is a live unified
A-to-C diff, which is equivalent to A-to-B before the user edits. Editing
starts from the exact selected B or its saved C draft;
save and reset retain the existing whole-bundle draft contract.

C can alter file contents but must preserve B's target membership and
create/update action set. Promoting C requires explicit acknowledgement that C
differs from evaluated B and did not itself receive predicted evaluation or
paired verification. There is no second pre-promotion run for edited C. The
user accepts the deviation and can start a later evaluation run after
promotion.

An unverified B and an edited C are distinct conditions. Promotion requires a
separate acknowledgement for each condition that applies. The UI describes the
predicted and paired outcomes independently; it never states that A scored best
when B won the predicted comparison but verification retained no winner.

Review decisions use compare-and-swap revisions. Candidate selection, draft
save/reset, promotion, and dismissal cannot overwrite a concurrent or already
resolved decision. Evidence is immutable once review begins.

## Drift and promotion

The only product-level blocking promotion precheck is whole-scope drift from A.
Before candidate selection, draft mutation, or promotion, the registry compares
the complete live target scope—including skill membership—with evaluated A. Any
change makes the review stale. Detail view then shows A, B, optional C, the
changed locators, and Current when it can be captured; editing and promotion
remain disabled and a new run is required. Dismissal remains available because
it does not mutate managed files.

The local service serializes promotion for one loaded registry. Promotion
validates every action against A before writing, stages every complete UTF-8
file on the destination filesystem, and then rechecks each target immediately
before publication. Updates use atomic replacement; creates publish without
overwriting an independently created destination. No file is exposed with
partial contents.

Files are applied independently in deterministic order. A later drift or write
failure stops the remaining actions but does not roll back earlier complete
files. An all-applied receipt resolves the review as `promoted`; a mixed receipt
resolves it as terminal `partial`; failure before the first write leaves the
review pending. There is no filesystem journal, backup transaction, restart
recovery, or multi-file rollback.

The receipt anchors exact A, selected B, requested B-or-C, the review revision,
the paired-verification status and challenge identity or failure reason, both
human acknowledgement decisions, and an applied/not-applied outcome for every
file. A repeated decision is idempotent only after its receipt is persisted. If
persistence fails after a write, later reads report ordinary source drift
rather than inferring or recovering an unrecorded transaction. Git is not
required.

## Transported types

The Rust page types (`crates/monopole/src/page_types.rs`) are the authority for
transported run, review, catalog, and analysis data. ts-rs renders them into the
page's `page/src/shared/api.gen.ts`, which is never edited by hand; a freshness
test fails when the two differ, and tests deserialize real `run` and `catalog`
output into the types, rejecting unknown fields. Handwritten TypeScript types remain only
where the page needs richer local view state.

## List and detail views

The run list is a compact summary read straight from the run database. It
projects only the scalar status, selection, success, and review-summary fields
with SQLite's JSON functions and does not load full evidence or inspect the
live repository.

Run detail is the authoritative full evidence view. For a pending review it
derives live drift by comparing the current registry scope with A, and it
displays exact per-file receipt outcomes. This separation keeps list reads
cheap without weakening promotion safety.

Runtime reads only schema epoch 11. The run database is disposable pre-release
state, so a database from any other epoch fails closed with an error that names
the file to delete; it is never migrated, reset, or adapted.

## One daemon per run database

Stages run in Monopole's daemon (`monopole daemon`, which Prompting Time starts
through `bin/monopole-run`). Plugin actions start, continue, and cancel runs by
writing the run database and exit; they never run paid stage work. A run whose
active stage waits has no stage claim; the daemon notices database commits,
claims waiting runs (at most three at a time), and runs their stages. A claim
names the daemon instance, so a starting daemon can tell a run an earlier daemon
was executing, which it recovers or fails without repeating paid calls, from a
run that was only requested, which it starts. A cancelled run's stage stops
within one poll of the database. Only one daemon may use a run database: one
that cannot take the database's lock refuses to start and names the database.

## Prompting Time plugin

Monopole can run as a [Prompting Time](https://github.com/mattliu-mygit/prompting-time)
plugin, so its runs appear beside the user's other agent work. Prompting Time
starts Monopole's daemon, at most one copy at a time. The page is Monopole's
only interface besides the CLI, including proposal review and promotion.

### What Prompting Time shows

Prompting Time reads Monopole's status to draw an agent row, saying whether runs
are running, and to list work:

- Runs that failed, runs whose proposal waits for review, and runs that wait
  for Continue between stages are Needs you items. Running and finished runs are
  reachable from Monopole's page and Prompting Time's work search. Status covers the newest 50 runs that are not
  drafts.
- A provider that the last check, within a day, found signed out, or a missing
  W&B key, which every run needs for CES, is a blocker. Blockers list first in
  Needs you and open Providers. A missing OpenAI key or local CLI blocks
  nothing, because only runs that choose those models need it.
- A run's item offers Continue when the run waits between stages, Cancel when
  it runs or waits, Rerun, and Delete when the run may be deleted.

Opening an item or blocker shows Monopole's page in Prompting Time's main view,
at that run or at Providers. Prompting Time and the page read again soon after
the run database or the plugin's own state changes.

### What the page offers

Prompting Time folds its own sidebar while a plugin page is open, so the page
draws Monopole's own tab sidebar (Runs, Trends, New run, Providers, Tools,
Settings) with
Monopole's status line, how many runs wait on the user, and how many providers
stop runs. Each tab's header carries its actions as buttons and one ⋯ menu.

- **Runs** lists the runs of a span the user picks (today until they pick the
  last 7 days, the last 30 days, or all time) and every older run that isn't
  done, so a short span never hides a run that needs the user, all read with
  `runs --since` and none left out. Compact cards show each run's sessions,
  judges, mean rating, failure cause, and how a proposal's predicted evaluator
  score compares with the current instructions, with a search over titles, run
  IDs, and judges. The cards sit in one section per status, in the order
  Prompting Time lists them (Run failed, Review needed, Waiting for you,
  Running, Done), then drafts. Each section's header counts its runs, folds the
  section, selects all its runs on every page, shows the most useful action on
  that whole status as a link with its count (rerun failed runs, continue
  waiting ones, cancel running ones, delete finished runs and drafts; a
  proposal waits for its own review, so Review needed has none), and keeps
  every other action that fits any of its runs in a ⋯ menu. Each section pages
  on its own: 10 runs, then 50 more per press until all show, or all at once.
  As in Whooper's review list, j and k select the next and previous run across
  sections and Enter opens it; Esc closes a popover or menu. Every card has a
  checkbox, which selects its run without opening it. Runs selected in any
  sections (their checkboxes, x, Shift+click for a range within a section, ⌘A
  for every run shown, Esc to clear; a new search or span clears them) share
  one bar that offers each action fitting at least one of them, with how many
  it acts on, and runs it with one call on those. An action on several runs,
  from a section or the bar, asks first: Rerun, Continue, and Delete confirmed
  once in Prompting Time for every run, Cancel asked on the page, with how
  many. The moment an action on runs is pressed, on the list or a run's page,
  a line under the header says what it does ("Rerunning 4 runs…", adding
  "still working" after 10 seconds), the cards it runs on say so, and the
  action controls wait, so a double click sends one call. The line, in view
  however far the list is scrolled, then says what happened to each run,
  which runs it left alone and why, and after "Failed:" in red why any failed;
  a cancelled confirmation says nothing ran, as no failure. For exactly two selected runs, the bar offers a comparison of their
  rubric ratings, mean rating, and proposals' predicted current and proposed scores. Run detail shows, from the run serializer: why the run stopped, its pinned
  sessions and settings, scoring's turns and Scores, judging's activity, failed
  reviews with their cause, pinned sliding windows, and each judge's attempt,
  and reflection's activity, proposals, evaluator reasons, A/B check, and
  rejected attempts, and the proposal review below. A running or waiting run
  offers Cancel, which cancels it in the run database; the daemon then stops
  its stage.
  Prompting Time passes a page at most 8 MiB of an action's output, and none of
  it when the output is larger. Monopole keeps a run's view near 1 MB so the
  page parses it quickly, so a larger run, usually from up to 1,000 judging
  events or long A/B transcripts, arrives with its longest texts and lists cut,
  newest events kept, and the page says so; such a run's proposal can't be
  edited on the page, since its file texts may be cut.
- **Proposal review** on a reflected run's page selects the proposal to
  promote, shows each changed file's diff against A, edits a whole-bundle draft
  C of it, discards that draft, promotes, or dismisses. Each decision names the
  review revision the page read, and C's revision while one is saved; the run
  store's compare-and-swap refuses a stale one, and the action exits 10 so the
  page reads the run again. The page shows live drift first, and Promote
  refuses when the whole managed scope no longer matches A. Promote is a
  confirm action: its preview lists each file with its diff from A and any
  warning, an unevaluated C or a B the A/B check did not verify, and
  confirming it is the acknowledgement promotion requires. Its promotion ID
  derives from the confirmed decision, so a retry after a committed promotion
  replays it. Promotion takes a file lock beside the target registry, so a
  plugin process and the server never publish at once, and the server reloads
  the registry for each use, since a promotion may add files to it.
- **Trends** shows Monopole's analysis, from the server's analysis route:
  recent score changes, every scorer's summary, scores by instruction
  configuration, and coaching. It reads CES, which can take minutes, so it reads
  when Trends first opens and on Read again rather than on every change.
- **Rerun** starts a new run with an old run's session selection and settings
  under the current catalogs, so turns added to those sessions since join it. It
  refuses, naming the cause, when a chosen model or rubric has left the catalog.
  **Edit and rerun** opens New run filled with the old run's settings. **New
  run** chooses sessions, judges, proposal writer and evaluator, and whether
  stages continue automatically, then starts scoring at once. It shows capacity
  and model-family hints; they warn and do not block, and the server decides.
  Until the user picks a model, a blank New run's models follow the selection
  with the catalog's recommendation, the most diverse panel that fits; Edit and
  rerun keeps the old run's models.
- **Continue** starts the stage a run that does not continue automatically waits
  for: scoring, judging, or reflection. Its confirmation refuses when the server
  is not answering.
- **Delete** removes a run that is not active, with its owned audit records,
  after confirmation. Its Scores in CES stay.
- Delete, Rerun, and Continue take several runs in one request whose single
  preview and fingerprint cover all of them, so a change to any run asks
  again. Delete refuses the whole request when any run can't be deleted, and a
  run that turns active after the confirmation stops the deletes there and
  names the runs already deleted; Rerun and Continue go on past a run the
  server refuses and report each run's result, failing only when every run was
  refused. A request over about 1 MB, more than Prompting Time shows in a
  confirmation, is refused with a request to check fewer runs.
- **Providers** shows the last sign-in check and offers Check, Sign in for the
  Claude, Codex, and Devin CLIs, Codex's device-code sign-in, and fields for the
  W&B and OpenAI keys.
- **Tools** runs deterministic scoring, a date-range backfill, and a regression
  check that posts to the configured alert webhook, and shows analysis's
  subagent, judge-agreement, and segment insights as tables.
- **Settings** edits the same settings as Prompting Time's own Settings tab for
  Monopole: the same schema, drawn with the settings-form logic
  `@prompting-time/ui` exports for that tab, read with `get-settings` and saved
  with `save-settings`, which checks them; a refusal shows under the field it
  names.
  The server reads every setting but the alert webhook and the models when it
  starts, so after changing one the page says to restart Monopole. Monopole's prerequisites
  don't depend on settings, so a save here can't change what Prompting Time
  checks.

Rerun, Continue, and New run, the session and catalog lists New run needs, and
Trends go through Monopole's running server, so it validates them against its
catalogs and runs the stages on its executor.

### Trust boundaries

- The page runs in a scripts-only sandbox with no network and no access to
  Monopole's server. It can only ask Prompting Time to run actions the plugin's
  manifest declares, which run as local commands.
- Paid, CES-writing, file-writing, and destructive actions (Rerun, Continue,
  New run, Delete, Promote, Sign in, and the scoring, backfill, and regression tools) run only after the
  user confirms a preview of the request in Prompting Time. The action rebuilds
  the request and refuses when it no longer matches what the user confirmed;
  Prompting Time then shows the new request and asks again. A request that
  can no longer be made, such as deleting a run that started meanwhile,
  refuses with its reason. Reads and the free provider check need
  no confirmation and spend nothing.
- After an action, the page keeps its action buttons disabled briefly, so a
  second click cannot act on an item Prompting Time has moved on to. A sign-in
  or a tool, which can run for minutes, disables only its own button while it
  runs.
- Sign in runs the provider's own CLI login command and waits, for at most ten
  minutes, for the user to finish in the browser; Monopole never handles the
  user's password. A code the browser shows is relayed to the waiting login.
  Starting Codex's login removes the current Codex login, even if cancelled.
- A key is checked with the provider's free model list before it is saved,
  W&B's in `~/.netrc` and OpenAI's in the plugin's state folder. Only the
  `api.wandb.ai` entry's password changes in `~/.netrc`, and nothing is saved
  unless a netrc parse matching Python's netrc module, which wandb reads the
  file with, reads the new file and finds only that change; otherwise the user edits the
  file by hand. Keys are
  write-only: no action prints a saved key or returns it to the page.
  Prompting Time passes actions only arguments, so a key is briefly visible in
  the process list: the page hands it to an action that holds it in a file only
  the user can read and exits, and a second action, given no key, checks and
  saves it. A held key the page abandons is never used once five minutes old;
  the next key or status action deletes it, so it stays on disk until one runs.
  Keeping it out entirely needs Prompting Time to pass secrets on stdin.
- Saving an OpenAI key restarts the plugin's own server, the one holding the
  state folder's run lock, so it reads the key; it does not restart while a
  run's stage executes, since the restarted server would fail that run.
- The plugin's settings, last provider check and sign-in, tool runs, and OpenAI
  key live in its own state folder, apart from the disposable run database.
