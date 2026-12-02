# Monopole

Monopole evaluates Claude Code and Codex sessions recorded by
[`weave-agent-adapter`](https://github.com/wandb/weave-agent-adapter). It reads
those sessions from the CoreWeave Evaluations service (CES), writes CES Scores on
the same turns and sessions, detects regressions, and prepares instruction
improvements for human review.

The repository is named `weave-agent-signals`. Monopole is one Rust binary,
`libexec/monopole`, which `bin/monopole` runs: Prompting Time's plugin actions,
the run daemon, and the terminal commands.

## Quick start

This path installs the contributor toolchain and runs Monopole as a
[Prompting Time](https://github.com/mattliu-mygit/prompting-time) plugin from
this folder.

### 1. Install prerequisites

- [Rust](https://rustup.rs) (stable, with `cargo`)
- Node.js `20.19.x` or `22.12+` and npm
- Apple Silicon macOS, or Linux with KVM, for local paired verification
- The self-contained [Smol CLI](https://smolmachines.com/docs/installation), version
  `1.6.13` or newer
- The CES Dataset that `weave-agent-adapter evaluations setup` created

Clone the repository if you have not already:

```bash
git clone https://github.com/mattliu-mygit/Monopole.git
cd Monopole
```

### 2. Install dependencies

From the repository root:

```bash
cargo build --release --locked && install -m 755 target/release/monopole libexec/monopole
npm --prefix page ci
```

The lockfiles (`Cargo.lock`, `page/package-lock.json`) provide the exact
dependency versions used by the project.

Install and verify the local microVM runtime separately:

```bash
curl -sSL https://raw.githubusercontent.com/smol-machines/smol/main/scripts/install.sh | bash
smol --version
```

### 3. Configure W&B access

Set `WANDB_API_KEY` in your shell or in a repo-root `.env` file, or save the key
from the plugin page's provider settings (`set-key`):

```dotenv
WANDB_API_KEY=your-key
```

Monopole reads the nearest `.env` at or above the folder holding its binary
(`libexec/`) and sets only the variables your environment doesn't already have.

If you already use the W&B CLI, its `api.wandb.ai` entry in `~/.netrc` also
works. Monopole finds the CES scope and Dataset in the adapter's
`~/.weave-agent-adapter/evaluations.json`; override them with `--ces-scope-ref`,
`--ces-dataset-id`, and `--ces-url`, or the matching `WEAVE_AGENT_SIGNALS_CES_*`
env vars. The `--entity` and `--project` arguments of `judge` and `reflect` only
choose the CoreWeave Serverless Inference project; by default it is the
adapter's `project` from the same file.

### 4. Create your local instruction-target registry

The target registry defines the Markdown files Monopole may read and update
during reflection and promotion. Start with the safe, repo-relative example:

```bash
cp targets.example.json targets.local.json
```

`targets.local.json` is ignored by Git. Edit it when you want to evaluate a
different repository or a larger set of instruction files. Do not add secrets
or credentials to it.

### 5. Configure the paired Smol Machines runtime

Every evaluation run verifies its provisional instruction proposal in two local
microVMs. Copy the runtime example and set its workspace, image, and exact image
digest:

```bash
cp smol-runtime.example.json smol-runtime.local.json
```

The image may be an OCI `@sha256:` reference or an absolute local
`.smolmachine` artifact whose bytes match `image_digest`. A local artifact also
supports offline/no-network evaluations. It must contain the same Codex and/or
Claude CLI, repository toolchain, and tools used by the recorded agent. The
service copies the source workspace into each VM without a live host mount.
Each arm's environment holds only the shell basics (`PATH`, `LANG`, `LC_ALL`,
`LC_CTYPE`, `TERM`, `TZ`), the harness API keys (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `WANDB_API_KEY`) when the server has them, the names listed in
`passthrough_environment`, and the values in `environment_overrides`, such as
the guest `HOME` and `PWD`. Other server variables, such as cloud or
source-control tokens, stay on the host. Explicit host config or credential
files may be copied through `runtime_files`. Those files are written only
inside each disposable VM; persisted evidence contains their hashes, not their
contents. Keep the runtime file local and never commit credentials.

Monopole drives the Smol CLI rather than its SDK, moves files through bounded,
retried guest commands rather than the CLI's stdin and copy paths, and detaches
each deleted machine's disk image on macOS. The reasons are in
[docs/upstream-smol-issues.md](docs/upstream-smol-issues.md).

Managed instruction files inside the configured workspace stay under
`/workspace`. Managed files under the host home, such as `~/.codex/AGENTS.md`,
are mirrored to the same relative location under the guest home. Dependency
and cache directories omitted from the frozen source are also omitted from
final artifact capture, so installs do not dominate comparison evidence.

The same runtime is used for coding and research tasks. Enable network only
when the evaluated agent should retain network access; forwarded credentials
are reachable by the sandboxed agent when network is enabled.

### 6. Install the plugin

Follow [Run Monopole as a Prompting Time plugin](#run-monopole-as-a-prompting-time-plugin)
below.

## Run Monopole as a Prompting Time plugin

From a checkout, build the Rust binary every action runs:

```bash
cargo build --release && install -m 755 target/release/monopole libexec/monopole
```

[Prompting Time](https://github.com/mattliu-mygit/prompting-time) can run Monopole as a
plugin from this folder. `prompting-time-plugin.json` declares it: Prompting Time starts
`bin/monopole-run`, which runs Monopole's daemon (`libexec/monopole daemon`), the process that executes run stages; lists runs that failed, wait for review, or wait for
Continue under Needs you, from `bin/monopole status`; and shows the page in `page/`, through the plugin's
actions. The page draws its own tab sidebar, since Prompting Time folds its sidebar while a plugin
page is open:

- **Runs**: today's runs, or the last 7 days', the last 30 days', or all of them, from a menu beside
  the search over titles, run IDs, and judges, and each older run that isn't done, as cards in one
  section per status: Run failed, Review needed, Waiting for you, Running, Done, then drafts. A
  section's header counts its runs, folds it with a click, has a checkbox that selects all of them,
  on every page, shows the most useful action for that whole status as a link with its count
  (`Rerun all 12` for failed runs, `Continue all 3` for waiting ones, `Cancel all 2` for running
  ones, and `Delete all 14` for Done and drafts; none for Review needed), and keeps every other
  action that fits any of its runs in a ⋯ menu. Each section shows 10 runs, then `Show 50 more`, or
  the rest when fewer are left, as often as you press it, and `Show all`. Every card has a checkbox,
  which never opens the run. Runs selected in any sections, with those checkboxes, x, Shift and a
  click, or ⌘A, get one bar, such as `7 selected in 3 sections`, offering each action that fits any
  of them with how many it acts on, such as `Rerun 5 of 7`; it runs with one call, and a notice
  under the page's header, in view however far down you are, says which runs it left alone and
  why. Those and the ones Monopole refused stay selected. Each card's ⋯ menu opens, continues,
  reruns, edits and reruns, or deletes it. A run's page shows each stage in detail: scoring's turns, judging's activity, failed reviews and
  their cause, pinned windows, and each judge's attempt, and reflection's proposals and A/B
  check. A running or waiting run offers Cancel run, which stops its stage. Rerun
  starts a new run with the old run's sessions and settings, so turns added to those sessions
  since join it; a judge that has left the catalog stops it with a message naming the judge. A
  run that waits between stages, because it doesn't continue automatically, says "Waiting to
  judge" or "Waiting to reflect", is listed under Needs you as "Waiting for you", and offers
  Continue in its card's menu, on its page, and on its row in Prompting Time; Continue hands that
  stage to the daemon.
- **Proposal review**, on a reflected run's page: choose which proposal to promote, read each
  changed file's diff against the current instructions, edit a draft of it, then Promote or
  Dismiss. The page shows when a managed file changed after evaluation, and Promote then refuses.
  Promote's confirmation lists each file it writes with its diff, and any warning: an edited draft
  no evaluator scored, or a proposal the A/B check didn't verify. Each change names the review
  revision the page read, so a change another window made first is refused, and the page reads
  the run again.
- **Trends** (`/trends`): Monopole's analysis (recent score changes, every scorer's summary,
  scores by instruction configuration, and coaching), read from CES when the
  tab first opens and on Read again.
- **New run** (`/new`, or `/new?from=<run id>` for Edit and rerun): sessions, judges, proposal
  writer and evaluator, and Continue automatically. Each model says whether it
  fits the chosen sessions, and hints name a chosen model that doesn't and models that share a
  family. Until you pick a model, a blank New run's models follow the chosen sessions with the
  catalog's recommendation: the most diverse panel that fits them. Edit and rerun keeps the old
  run's models.
- **Providers**: the last sign-in check, Sign in for Claude, Codex, and Devin, which runs the
  CLI's own login and waits for the browser, or for Codex, a device-code sign-in that shows a link
  and a one-time code (starting either Codex login removes the current Codex login, even if you
  cancel), and a field for the W&B and OpenAI keys, checked with the free `GET /v1/models` before
  they're saved. The W&B key goes in the `api.wandb.ai` entry of `~/.netrc`; the OpenAI key goes in
  the plugin's state folder, and Monopole's daemon restarts to read it once no run stage is running.
  Prompting Time passes an action only arguments, so the page hands the key to a `stage-key`
  action that holds it in a mode-600 file and exits in about 0.2 s; `set-key` then checks and
  saves it, so the key isn't in the process list while the check runs.
- **Tools**: `score`, `backfill`, `monitor` (posting to the alert webhook in the plugin's
  settings), and `analyze`'s subagent, judge-agreement, and segment insights, shown as tables.

Rerun, Continue, New run, Delete, Promote, Sign in, Score, Backfill, and Check now run only after Prompting
Time's confirmation, which for several runs says how many; the page asks before it cancels more than one
run. Runs started while Monopole isn't running wait until Prompting Time starts it. After you press one of the page's action buttons, the page
disables them until 600 ms after the action's reply, and 600 ms more when Prompting Time opens
another item in that time, so a second click can't act on the item Prompting Time moved on to. A
sign-in or a tool holds them only after its reply; while it runs, only its own button waits.

To install the development folder:

1. Build the Rust binary as above.
2. Build the page. Its `@prompting-time/ui` dependency is Prompting Time's npm package, pinned to an
   exact version in `page/package.json`:

   ```bash
   cd page && npm ci && npm run build
   ```

3. In Prompting Time, install a plugin from a folder and choose this repository.
4. In the plugin's settings, set the target registry and the sandbox runtime, and the run
   database if yours is not `~/.weave-agent-signals/runs-v12.db`. Blank CES fields use the adapter's
   `~/.weave-agent-adapter/evaluations.json`. Restart the plugin to apply them.

The plugin keeps its settings, the last provider check and sign-in, each tool's last run, the
OpenAI key, and a file it rewrites when runs change in `$XDG_STATE_HOME/monopole` (default
`~/.local/state/monopole`), which Prompting Time watches. Only one daemon may use a run database,
so stop a `libexec/monopole daemon` you started yourself before Prompting Time starts Monopole on
the same database.

Page checks, from `page/`: `npm test`, `npm run typecheck`, `npm run build`, and `npm run
check:types`, which checks that `src/shared/api.gen.ts` matches the Rust page types
(`crates/monopole/src/page_types.rs`, rendered by ts-rs; `npm run generate:types` rewrites it). `npm run dev` serves
the page with a fake host at http://localhost:5176/dev/index.html.

## Releases

Pushing a tag `v<version>`, where `<version>` is `prompting-time-plugin.json`'s, runs
`.github/workflows/release.yml`: after every gate in `lint.yml` passes, it builds `monopole-<version>.tar.gz` with
`scripts/build-release` and attaches it and its SHA-256 to the tag's GitHub release, which
Prompting Time installs from, so the Mac needs neither Rust nor Node. The archive holds one
folder, `monopole-<version>/`: the manifest, `bin/`, `schemas/`, `README.md`, `LICENSE`,
`libexec/monopole` (universal: Apple silicon and Intel), and `page/dist`, the plugin's page, with
its fonts' license as `fonts-OFL.txt`. Run `scripts/build-release` to build
the same archive locally in `release/`. `page/package.json` may not install a `file:` package,
which the workflow checks.

## Model-backed features

Deterministic scoring and trace inspection need only W&B access. Judging and
reflection additionally need a usable model backend:

- CoreWeave Serverless Inference uses `WANDB_API_KEY` and requires
  inference credits.
- OpenAI inference uses `OPENAI_API_KEY`.
- Local Claude, Codex, or Devin inference requires an installed,
  authenticated `claude`, `codex`, or `devin` CLI on `PATH`. Devin judges
  run with their own home, `~/.devin-judge/home`, which links only Devin's
  stored login, so your Devin rules, config, and plugins don't reach them.

One provider-qualified model catalog supplies proposal writers, judges, A/B
verification judges, and proposal evaluators. New run only offers local
models whose provider executable it detects.

### Choosing the AI

A catalog model ID names the CLI or service, then the model:
`devin:claude-sonnet-5-medium` runs Claude Sonnet 5 through Devin's CLI,
`claude:claude-sonnet-5` through Claude Code, `codex:gpt-5.6-sol` through
Codex, and `wandb:GLM-5.3` on W&B Inference. `bin/monopole catalog` lists them
all with the roles each can fill. To change which models new runs start with,
set `models` in Monopole's settings (Prompting Time's Settings tab, the page's
Settings tab, or `~/.local/state/monopole/settings.json`):

```json
"models": {
  "judges": ["devin:claude-sonnet-5-medium", "codex:gpt-5.6-sol"],
  "ab_judges": ["devin:claude-sonnet-5-medium"],
  "proposal_writer": "codex:gpt-5.6-sol",
  "proposal_evaluator": "devin:claude-sonnet-5-medium"
}
```

`judges` and `ab_judges` take one to three models each; `ab_judges` defaults to
the first judge. A blank field, or a model whose CLI isn't on `PATH`, keeps the
catalog's recommendation, and `save-settings` refuses a model the catalog
doesn't list or that can't fill the role, such as a Devin model as proposal
writer. The settings apply the next time New run opens and to `judge` and
`reflect` without model flags; New run still keeps one judge per model family
and skips a model too small for the selected sessions. Runs already created
keep the models they pinned, and Rerun reuses them.

Each catalog model pins its context capacity and four reading budgets, for one
question, one raw window, one whole-thread request, and one merge; a model may
have no window or whole-thread budget. Judging uses only the window budget
today: it packs session turns into windows of up to that size, and any turn
larger than that still gets a window of its own when it fits the context left
after the model's reserved space and the other windows' digests. The question,
whole-thread, and merge budgets are pinned for reading plans that later versions
add. Once sessions are selected, each model selector disables the models that do
not fit that role for those sessions. A model with no window budget, such as
Llama 3.1 8B, cannot be a session judge.

## Try the CLI

Run a read-only inspection first:

```bash
bin/monopole inspect --recent 5
```

Run `bin/monopole COMMAND --help` for arguments and defaults. `score`,
`backfill`, and `monitor` are also plugin actions: Prompting Time passes
`--print`/`--expect` for its confirmation; without them they run in the
terminal with their terminal options (`--since`, `--limit`, `--force`,
`--alert-webhook`, `--state-file`).

| Command | Purpose |
|---|---|
| `score` | Score recent turns and sessions deterministically |
| `backfill` | Paginate and score a historical date range |
| `judge` | Run sliding-window session model rubrics |
| `inspect` | Inspect recent sessions and their Scores |
| `analyze` | Summarize scores, cohorts, trends, and coaching |
| `monitor` | Alert on new significant regressions |
| `reflect` | Preview candidate instruction bundles and diffs |

Standalone `reflect` only previews output. Use an evaluation run in the plugin
page to persist candidates, edit a proposal, promote it, or retain a receipt.
Displayed reflection scores are predicted evaluator scores, not verification
runs. The default proposal loop evaluates up to three candidate bundles, then
runs only the selected provisional B against A. Normal session judging defaults
to three recommended reviewers; the independently configured A/B verification
panel defaults to one for cost.

## Target registries

The starter registry allows updates to this repository's `AGENTS.md` and
`CLAUDE.md` without allowing new files:

```json
{
  "schema_version": "1",
  "targets": [
    {
      "kind": "markdown_root",
      "id": "this-repo",
      "description": "Repository-wide agent instructions. Update an existing file for behavior in its scope; create a focused Markdown file only for narrower directory-specific guidance.",
      "root": ".",
      "files": ["AGENTS.md", "CLAUDE.md"],
      "allow_create": false
    }
  ]
}
```

Paths are resolved relative to the registry file. Locators use
`markdown:<id>/<relative-path.md>`. A Markdown root can only access its explicit
`files`; setting `allow_create` to `true` additionally permits new `.md` files
beneath that root. Paths cannot escape the root, cross symlinks, enter
dependency or cache directories, or target non-Markdown files.
The optional, concise `description` tells the proposal writer what the target
contains and when it should update or create instructions there.

## What Monopole does

- Extracts deterministic test, build, lint, install, Git, and command outcomes.
- Measures completion, correction-free rate, and repeated-work efficiency.
- Judges complete sessions with bounded context windows and evidence-cited
  model reviews.
- Compares compatible evaluation cohorts, identifies trends, and emits
  deduplicated regression alerts.
- Runs a reproducible scoring-to-reflection workflow over pinned CES sessions.
- Keeps instruction proposals human-reviewed and records exact promotion
  outcomes.

Scores are CES Scores on the turn's first Case or the session Trajectory they
describe. Local SQLite state tracks evaluation runs and review evidence.

## Development

Run Rust checks from the repository root:

```bash
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
```

Run page checks from the repository root:

```bash
npm --prefix page test
npm --prefix page run typecheck
npm --prefix page run build
npm --prefix page run check:types
```

Additional contributor conventions live in [AGENTS.md](AGENTS.md). Start the
architecture tour in [specs/DESIGN.md](specs/DESIGN.md), then use the component
specifications:

- [CES I/O](specs/01-ces-io.md)
- [Evaluation](specs/02-evaluation.md)
- [Analysis and monitoring](specs/03-analysis-monitoring.md)
- [Evaluation runs](specs/04-evaluation-runs.md)

Implementation is under `crates/` (`ces`: CES client, sessions, catalog, Score
writes; `eval`: scorers, judges, queries, statistics, analysis; `monopole`: the
binary, its actions, runs, reflection, review, and challenges; `ces-fake`: the
CES stand-in tests use), and the plugin page under `page/src/`; Rust tests live
in each crate's `tests/` and beside the code, and page tests beside the page's
sources. Golden fixtures under `crates/*/tests/fixtures` hold the Python
implementation's answers, so the behavior they pin stays as it was.

## Troubleshooting

- **`Configuration error: ...` (exit 2):** a setting is missing or wrong, such as
  the CES scope and Dataset, the W&B API key, or a model ID; the message says
  which.
- **`No W&B API key found`:** set `WANDB_API_KEY` or add an `api.wandb.ai`
  entry to `~/.netrc`.
- **A new or continued run stays waiting:** start Monopole in Prompting Time; its
  daemon picks up waiting runs when it starts.
- **No proposal-writer model is available:** install and authenticate Claude,
  Codex, or Devin, then restart Monopole so the model catalog is rebuilt.
- **Paired verification cannot start:** verify that the Smol runtime uses an
  immutable OCI `@sha256:` reference or digest-matching local `.smolmachine`,
  contains the pinned agent CLI and tools, and that every declared runtime file
  exists. Prepared task repositories additionally require host `git` access to
  their exact commit on GitHub, GitLab, Bitbucket, or Codeberg; bootstrap tasks
  require guest network access when cloning or pulling is part of the agent task.
- **CoreWeave Serverless Inference returns HTTP 402:** inference credits are
  disabled for the configured project; choose another backend or enable credits.
