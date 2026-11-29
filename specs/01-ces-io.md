# CES I/O

This boundary reads the agent sessions that `weave-agent-adapter` writes to the
CoreWeave Evaluations service (CES) and writes Monopole's scores back as CES
Scores. `crates/ces/src/client.rs` holds every request; `sessions.rs` rebuilds
sessions and turns from the Cases it reads, without I/O; `catalog.rs` names the
Scorers.

## Identity model

A session is the adapter's session Trajectory, and its Trajectory ID is the
session's `conversation_id`. A turn is the session's Cases that share a
`turn_id`, ordered by `step_index`. The turn's `trace_id` is its first Case ID,
and the turn keeps every member Case ID in step order. A subagent is a child
Trajectory rooted at the `tool_call` Case that launched it.

Every turn resolves to one trace role from its `trace_role` field. Only a session
whose every turn is `agent_session` enters listing, detail, scoring, judging, or
evaluation-run selection. Mixed-role and non-agent sessions are excluded whole.

Cases and Scores never change. An evaluation run pins its session Trajectory IDs
and each turn's Case IDs (cohort schema v3). Every stage rereads the pinned
sessions, keeps only the pinned turns, and fails closed when a session or turn is
missing or its pinned metadata differs. Turns added after pinning are ignored.

## Reading sessions

`read_session` lists the session Trajectory's Cases and every child Trajectory's
Cases, and attaches each subagent, nested ones included, to the turn whose tool
call launched it. Scoring alone also needs each subagent Trajectory's own view,
so whole-Trajectory Scorers can score a subagent like a session; it reads the
session with `read_session_tree`, and other readers don't build those views. A
read indexes which Case launched each subagent once, so its time grows linearly
with the subagent count: a session of 1,200 subagents builds in under a second. A subagent span
carries the tokens of its own turns.

Most readers need nothing of a subagent but what a judge renders: its type (its
first Case's agent ID) and its tool-call count. Estimates, judging (the CLI and
a run's judging stage), `inspect`, and the turn-subagents endpoint read
sessions with `SubagentCounts`, which takes both from two Dataset-wide reads
shared by every session in the request: the Dataset's Trajectory listing and one
saved query counting Cases by session, agent ID, and kind. The adapter names
each subagent Trajectory `<harness> subagent <agent ID>` and writes that agent
ID, and the session's Trajectory ID, on every Case of it and of no other
Trajectory, so the name keys the counts. A subagent is still read in full when
anything is in doubt: the listing lacks it, its name gives no agent ID or one
another subagent of the session shares, no Case has that agent ID, or it
launched subagents of its own, whose launch order only its Cases hold. A
counted subagent has no tool calls or tokens (`None`), so a scorer given one
fails instead of scoring nothing. Scoring (`score`, `backfill`, and a run's
scoring stage) reads every subagent in full, since outcomes and efficiency need
the calls themselves, and run discovery reads no subagents, since the cohort
pins only turns. In November 2026 the counts were 1.5 MB in about 10 requests
and gave all 2,117 subagents of the Dataset's 10 sessions the same type, count,
and order as reading them, which took 603 MB in 2,191 requests. Both reads grow
with the whole Dataset, about 300 bytes per Trajectory and 3 query rows per
subagent, so a Dataset holding far more subagents than one request reads would
favor reading them again. CES takes no filter on a saved query, so the counts
can't be narrowed to the sessions read.

Listing a Trajectory's Cases leaves out
its root Case, so `root_case_input` reads the Trajectory and then that Case;
scoring uses it for the session Case's fields. Turn status maps `completed` to `OK`, `aborted` to `ERROR`, and anything
else to `UNSET`. A turn without a user prompt starts with a reply or tool call;
that span's ID gets a `/span` suffix so judge evidence IDs stay unique.

`find_sessions` reads turn rows newest first and stops at the first turn before
`since`, because CES filters cannot range-compare string fields. With no
`since`, it reads sessions of any age until its limit. The Sessions page sends no
`since`, so it lists the newest sessions however old they are; the list reads at
most three times its limit of sessions. When the scan reaches the Dataset's
oldest turn, it has already read every turn row of the sessions it found, and
the list builds them from those rows; otherwise it searches the listed sessions'
turn rows. Its signal callouts use only the turn Scores on those rows, so it
reads no session Scores. In November 2026 a cold list took 8-12 s, almost all in
the turn rows: they carry each turn's Score details, about 12 MB for 1,075
turns, which CES serves only in small pages. CES can't return only newer turns,
so the API keeps each list query's last result, serves it, and rebuilds it in
the background; a just-finished turn appears one load later.

The list carries no judging token estimates. Run setup asks for them only for
the sessions the user selects, at most 100 per request, because each estimate
reads the whole session; the judge renders each subagent's type and tool-call
count, which the estimate takes from `SubagentCounts`. Estimating a 55-day
window's sessions with the list once read 627 MB in about 2,250 requests per
cold load, almost all of it subagent Cases. The
API keeps each session's estimate with its turn IDs and reuses it while they
are unchanged. Each request first searches the named sessions' turn rows,
asking only for each row's session, so a kept estimate costs that one search
and an unknown session is left out without a read.

## Scores

Each Monopole scorer is two CES Scorers: `<name>` holds the number, boolean, or
string value, and `<name>.details` holds tags, reason, confidence, and scorer
details as JSON. Turn Scores target the turn's first Case; session Scores target
the session Trajectory, and the whole-Trajectory ones (session outcomes,
measurements, and dimensions) also target each subagent Trajectory. The catalog
marks each Scorer's kind (rating, measurement, or dimension); raw Score records
carry only ratings. The `monopole turns` (Case) and `monopole sessions` (Trajectory)
Evaluations select them over the adapter's Dataset. Each judge rubric and panel
has its own Scorer, `<rubric>.panel-<digest>`, and only finished reviews write.

Setting the catalog up is about 40 creates and selections that replay to the
same IDs. The Rust actions are short-lived processes, so they keep the IDs, and
every Scorer version name they learn, in the state folder's `ces-catalog.json`,
keyed by the CES URL, scope, Dataset, and a digest of the scorer specs; an
action with a kept catalog skips the setup. A read CES answers 400 or 404 with a
kept catalog drops it and runs once more after a fresh setup. The commands that
write Scores (`score`, `backfill`) set the catalog up fresh every time, since a stale kept catalog would fail each write rather than the read that
retries.

A target's Scores and their details go in one create-scores request keyed
`score-v2:<pass>:<kind>:<target>:<body digest>`. A run's pass is its run ID; a
command's pass is a new UUID. Reads return the newest Score per Scorer, so a
forced rescore writes newer Scores and never purges. Without force, a Scorer that
already has a Score on the target is skipped, so `backfill` over an old range adds
only the Scorers each turn, session, and subagent lacks, such as Scorers added
since it was scored. The exception is a whole-session Scorer whose Score recorded
other turns than the Trajectory has now; it is rewritten
([`02-evaluation.md`](02-evaluation.md)).

Turn Scores are read through the turns Evaluation's row searches, filtered to
one session's turns or ordered newest first. Session Scores are read through
the sessions Evaluation's Trajectory rows, and CES filters them, so a read
fetches only the sessions it needs: each named session by its own row, every
session with the filter `depth = 0`, and a session's subagents at every depth
with `i.session_trajectory_id = "<session>"`. That last filter works because
a subagent Trajectory's root Case is the parent's Case that launched it, and
the adapter writes the session's Trajectory ID on every Case of a session.
`score` and `backfill` read each session's row and its subagents' rows before
writing, so the number of reads grows with the sessions scored, not with the
Dataset. CES can't filter Trajectory rows by ID, so analysis and monitoring,
which want the sessions of the newest turns, read every session's row with
`depth = 0` in one paged read and keep those sessions: all 10 sessions in
0.2-0.4 s in November 2026, against 0.8-4.8 s for ten single-row reads two at a
time. That read grows with the Dataset's sessions; it stops paying once the
Dataset holds far more sessions than the newest turns reach.

Analysis, reflection, and the session pages read Scores as records shaped
`{id, feedback_type, target_id, payload}`. Reflection pins each record's Score
ID and digest.

Each turn row search asks CES for only the columns its reader uses. Score
details are about 89% of a turn row's bytes, mostly the outcome Scorers' lists
of classified commands. Finding sessions selects each turn's session and start
time; estimates select only each turn's session; skip checks before scoring
select only value Scores; analysis and monitoring select the values, the
details of Scorers whose tags don't follow from their value (efficiency), and
the four input fields a record reads, and take each outcome Scorer's tag from
its value. Reflection and the session detail
page select every turn Scorer with its details, so their records don't change.
The Sessions list reads whole rows: every turn Scorer is a rating, and its
callouts need the reason of each Score at or below 0.5, which held 7.9 of the
10.5 MB of details in November 2026. CES selects whole Scorers by name, not
fields inside a details Score, and rejects a selected input field its Dataset
lacks, so selections name only fields the adapter writes on every Case.
Selecting fewer columns cuts bytes but not CES's `503` refusals, which depend
on the rows per page.

## Queries

`crates/eval/src/queries.rs` asks CES for each config's count, mean, and spread per Scorer
with two saved EvaluationQueries. A Case query groups turn Scores by
`i.config_version`; a Trajectory query groups session Scores by the root Case's
`i.config_version` and `depth` and keeps depth 0, because whole-Trajectory
Scorers also score subagents. Both name only rating Scorers. Turn Scores target
only a turn's first Case, so
its other Cases have no Score and drop out of a mean and count. Every scored
Case belongs to the main agent, because turns are read from the session
Trajectory's own Cases and the adapter writes subagent Cases to child
Trajectories. The turn query does not group by `i.agent_id`: CES rejects grouping
by a field no Case has set, which is every Dataset that never ran a subagent.

The turn query runs on the turns Evaluation and every Trajectory query on the
sessions Evaluation, which already selects every session Scorer, so a query can
group by any session Score without selecting it first; judge panel Scorers are
found in its selection. Queries never change either Evaluation's Scorers.

A query definition never changes. Its create is keyed
`monopole-query-v1:<evaluation>:<body digest>`, so a rerun replays to the same
query ID, a query saved on the turns Evaluation is never reused for the sessions
Evaluation, and a new Scorer such as a new judge panel makes a new query. A query
holds at most 100 metrics, so a Scorer list that needs more is split.

CES runs only two queries at a time per instance. Row reads, Trajectory-row
reads (one row or a page), and query results share those two slots, and a
request that finds none free gets 503. So Monopole sends at most two of those
requests at once from the whole process, however many sessions it reads in
parallel. Entity reads (a Trajectory's Cases, a Case, a Scorer version) and
creates take no slot. Trends runs its stats queries, their value-histogram
queries, and the coaching feed's row pages side by side within those two slots.

Every request retries a 429, 5xx, or network error with waits of 1, 2, 4, 8, and
16 seconds. In November 2026 prod CES answered about one request in six of every
kind, entity reads and Score writes included, with 503
`storage_capacity_exceeded`, whether Monopole sent 2 requests at once or 16.

Prod CES also answers a page that reads too much, such as 100 whole Cases
(about 450 KB) or 200 turn rows, with the same 503 `storage_capacity_exceeded`,
and keeps failing it on retry. So every paged read (a Trajectory's Case list,
row searches, Trajectory rows, query results) asks for 1,000 rows a page, and on
that error halves the page instead of resending it. After three accepted pages
in a row it doubles the page again, up to 1,000, because the refusals come and go
with CES load and with how large the page's rows and Scores are. At 20 rows it
stops shrinking, and the page gets the usual retries, since CES also refuses
small pages now and then. Measured in November 2026, keeping the shrunken size
for the rest of the read took 62-66 s for session 8138dbc5's Cases; doubling
again took 7-18 s.

## External correctness constraints

1. Every path sits under `/v1/namespaces/wandb/scopes/<scope>`, where the scope
   is the W&B project's internal ID that `weave-agent-adapter evaluations setup`
   records.
2. Filters name input fields with `i.`. String fields support only equality and
   pattern operators.
3. Creates are idempotent by `Idempotency-Key`; reusing a key with a different
   body is a conflict.
4. `429` and `503` are retried with doubling waits, never shorter than
   `Retry-After`. CES answers `503 storage_capacity_exceeded` when one page
   reads too much, which a session with large Cases hits at 1,000 Cases, so lists
   and searches halve their page size on that error until CES accepts it, down to
   20 rows, instead of resending the same page, and grow it again after three
   accepted pages.
5. CoreWeave Serverless Inference uses bearer W&B authentication plus the
   entity/project header; HTTP 402 means inference credits are unavailable.

Credentials come from `WANDB_API_KEY` or the `api.wandb.ai` netrc entry. The CES
URL, scope, and Dataset come from flags, `WEAVE_AGENT_SIGNALS_CES_*` env vars, or
the adapter's `~/.weave-agent-adapter/evaluations.json`.
