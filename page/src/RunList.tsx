import { createMemo, createSignal, For, onSettled, Show, untrack } from "solid-js";
import { Button, ChevronDownIcon, ChevronRightIcon, ConfirmDialog, EllipsisIcon, Menu, StatusDot } from "@prompting-time/ui";
import manifest from "../../prompting-time-plugin.json";
import { createFeedback, FeedbackLine, type Feedback, type Said } from "./feedback";
import { meta, ratings } from "./format";
import { PageHeader } from "./PageHeader";
import type { Card, Dot } from "./protocol";
import { ProposalRow } from "./ProposalRow";
import type { BatchAction, BatchOutcome, PageStore, RunGroup, SectionId, Span } from "./store";

/** What a run card and the run page can do with a run: Continue a run that waits between stages,
 * Rerun with the same settings, open New run filled in with them, and delete; Continue, Rerun, and
 * Delete confirm in Prompting Time first. Each says at once on `feedback`'s line what it does to the
 * run `name` words, "Rerunning “Fix the flaky test”…", passes `mark` the run while its call runs, and
 * then says what it did or why it failed. `held` says when their buttons wait. */
export function runActions(
  store: PageStore,
  feedback: Feedback,
  name: (runId: string) => string,
  mark: (runId: string | null, words: string) => void = () => {},
) {
  const act = (action: BatchAction, work: (runId: string) => Promise<unknown>) => async (runId: string) => {
    if (store.heldNow() || feedback.busy()) return;
    const { doing, did, card } = ACTIONS[action];
    const what = name(runId);
    mark(runId, card);
    await feedback.run(`${doing} ${what}…`, async () => {
      try {
        await work(runId);
      } finally {
        mark(null, "");
      }
      return { text: `${did} ${what}.` };
    });
  };
  return {
    held: () => store.held() || feedback.pending(),
    continueRun: act("continue", store.continueRun),
    rerun: act("rerun", store.rerun),
    editAndRerun: (runId: string) => store.open(`/new?from=${encodeURIComponent(runId)}`),
    remove: act("delete", store.deleteRun),
    cancel: act("cancel", store.cancelRun),
  };
}

/** The spans the list offers, as its menu names them and its header counts them. */
const SPANS: { value: Span; label: string; words: string }[] = [
  { value: "today", label: "Today", words: "from today" },
  { value: "week", label: "Last 7 days", words: "from the last 7 days" },
  { value: "month", label: "Last 30 days", words: "from the last 30 days" },
  { value: "all", label: "All time", words: "" },
];
const spanOf = (span: Span) => SPANS.find((s) => s.value === span)!;

/** How many runs a section shows at first, and how many more each Show more adds, until it shows
 * them all. */
export const FIRST_PAGE = 10;
export const PAGE = 50;

/** A section's dot, beside its title, and the one action its header shows as a link, for all its
 * runs: the most useful one for that whole status. A proposal waits for its own review, so Review
 * needed has no link. The header's ⋯ menu holds every other action that fits any of the section's
 * runs. */
const SECTION_LOOK: Record<SectionId, { dot: Dot; primary: BatchAction | null }> = {
  failed: { dot: "error", primary: "rerun" },
  review: { dot: "attention", primary: null },
  waiting: { dot: "attention", primary: "continue" },
  running: { dot: "running", primary: "cancel" },
  done: { dot: "success", primary: "delete" },
  draft: { dot: "idle", primary: "delete" },
};

interface Section {
  id: SectionId;
  title: string;
  dot: Dot;
  primary: BatchAction | null;
}

/**
 * The list's sections, in a fixed order: the status groups prompting-time-plugin.json declares,
 * with their titles, those that wait on the user first (Run failed, Review needed, Waiting for you)
 * and then by their order (Running, Done), as Prompting Time lists them; then drafts, which status
 * leaves out.
 */
export const SECTIONS: Section[] = [
  ...[...manifest.status.groups]
    .sort((a, b) => Number(b.needs_you) - Number(a.needs_you) || a.order - b.order)
    .map((group) => ({ id: group.id as RunGroup, title: group.title, ...SECTION_LOOK[group.id as RunGroup] })),
  { id: "draft", title: "Drafts", ...SECTION_LOOK.draft },
];

const sectionOf = (card: Card): SectionId => card.group ?? "draft";

/** What each batch action is called, what its line says while it runs and once it did, what a card
 * it runs on adds, which runs it fits, as status's item actions decide, and why it leaves the others
 * alone; in the order of the manifest's item_actions. */
const ACTIONS: Record<
  BatchAction,
  { label: string; doing: string; did: string; card: string; fits: (card: Card) => boolean; alone: (left: Card[]) => string }
> = {
  continue: { label: "Continue", doing: "Continuing", did: "Continued", card: "continuing…", fits: (card) => card.next_stage !== null, alone: () => "not waiting for Continue" },
  cancel: { label: "Cancel", doing: "Cancelling", did: "Cancelled", card: "cancelling…", fits: (card) => card.group === "running" || card.group === "waiting", alone: () => "not running" },
  rerun: { label: "Rerun", doing: "Rerunning", did: "Reran", card: "rerunning…", fits: (card) => card.group !== null || card.next_stage !== null, alone: () => "drafts that aren't set up" },
  delete: {
    label: "Delete",
    doing: "Deleting",
    did: "Deleted",
    card: "deleting…",
    fits: (card) => card.deletable,
    alone: (left) => {
      const running = left.some((card) => card.group === "running");
      const waiting = left.some((card) => card.group === "waiting");
      return running && waiting ? "still running or waiting for Continue" : waiting ? "waiting for Continue" : "still running";
    },
  },
};
const ORDER = Object.keys(ACTIONS) as BatchAction[];

/** Whether the card's title, run ID, or a judge's name contains the search text, ignoring case. */
export function matches(card: Card, query: string): boolean {
  const wanted = query.trim().toLowerCase();
  if (!wanted) return true;
  return [card.title, card.run_id, ...card.judges.map((judge) => judge.label)].some((text) => text.toLowerCase().includes(wanted));
}

// A focused checkbox, such as a card's after a click, still lets the list's keys work.
const typing = (event: KeyboardEvent) =>
  event.target instanceof HTMLElement &&
  (event.target.isContentEditable ||
    ["TEXTAREA", "SELECT"].includes(event.target.tagName) ||
    (event.target instanceof HTMLInputElement && event.target.type !== "checkbox"));

const layerOpen = () =>
  [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], [role="menu"]:not([hidden])')].some((element) => element.checkVisibility?.() ?? true);

const runs = (n: number) => `${n} run${n === 1 ? "" : "s"}`;

/** What a batch action did, as its line says it: which runs it acted on and which it left alone and
 * why, such as "Deleted 5 runs. Left 2 alone: still running.", and each run Monopole refused and why,
 * one per line, which the line shows after "Failed:". */
export function batchNotice(action: BatchAction, outcome: BatchOutcome, left: Card[] = []): Said {
  const { did, alone } = ACTIONS[action];
  const parts: string[] = [];
  if (outcome.done.length > 0) parts.push(`${did} ${runs(outcome.done.length)}.`);
  if (left.length > 0) parts.push(`Left ${left.length} alone: ${alone(left)}.`);
  return {
    text: parts.join(" ") || undefined,
    failed: outcome.failed.length > 0 ? outcome.failed.map((failure) => `${failure.item}: ${failure.error}`).join("\n") : undefined,
  };
}

/** A batch action's words for the `fit` of `total` runs it acts on: "Rerun 5 of 7" when it fits only
 * some, else "Rerun 7" in the bar for the selected runs and "Rerun all 7" in a section's header, and
 * "Rerun" for one run. */
function countedLabel(action: BatchAction, fit: number, total: number, where: "bar" | "header"): string {
  const { label } = ACTIONS[action];
  if (total === 1) return label;
  if (fit < total) return `${label} ${fit} of ${total}`;
  return where === "header" ? `${label} all ${total}` : `${label} ${total}`;
}

/**
 * The runs of the span the user picks, Today until they pick Last 7 days, Last 30 days, or All
 * time, and each older run that isn't done, in one section per status (see SECTIONS), with a
 * search over title, run ID, and judge. Each section's header names its status with how many runs
 * it holds, has a checkbox that selects all of them, on every page, shows the most useful action
 * for that whole status as a link with its count, such as "Rerun all 12" for Run failed, and holds
 * every other action that fits any of its runs in a ⋯ menu; a click on its title folds it to that
 * header or opens it again. A section shows 10 runs, then one button adds 50 more at a
 * time, or the rest when fewer are left, and another shows all of them.
 *
 * Each run is a tight card: the session's first prompt, the run ID, time, and turns, the judges
 * and mean rating, and for a run that reached reflection, a Proposal row. A failed run's status is
 * a button that opens its cause in a popover; only a click opens it, and a click elsewhere or Esc
 * closes it. Each card's ⋯ menu opens, continues, reruns, edits and reruns, or deletes it.
 *
 * As in Whooper's review list, j and k select the next and previous run shown, across sections,
 * from the first or the last and around, and move the focus to its title; Enter opens it, also once
 * the focus left the list, as after coming back from the run. A click on a card outside its
 * controls selects it too. Not while typing, with a modifier, or while a popover, menu, or dialog
 * is open, where Esc closes it.
 *
 * Runs can be selected in any sections for one action on all of them, with the checkbox every card
 * shows, which never opens the run; Shift+click selects or clears the range from the last box
 * clicked in the same section, x selects or clears the selected run, ⌘A selects every run shown,
 * and Esc clears them. A bar then says how many are selected in how many sections and offers each
 * action that fits at least one of them, with how many it acts on ("Rerun 5 of 7"), and Compare for
 * exactly two. An action, from the bar or a section's header, runs with one call on the runs it
 * fits; Rerun, Continue, and Delete confirm in Prompting Time first, and Cancel of more than one
 * asks here, with how many. The moment it is pressed, a line under the header says what it does,
 * "Rerunning 4 runs…", with "still working" after 10 seconds, the cards it runs on say so, and the
 * action controls wait; then the line says what it did, which runs it left alone and why, and after
 * "Failed:" which runs Monopole refused. The line and the bar stay in view however far the list is
 * scrolled; the runs it left alone or Monopole refused stay selected.
 */
export function RunList(props: { store: PageStore }) {
  const store = props.store;
  const [openRun, setOpenRun] = createSignal<string | null>(null);
  // The line under the header: what the action pressed does, then what it did or why it failed; and
  // the runs it runs on, whose cards say so.
  const feedback = createFeedback();
  const [acting, setActing] = createSignal<{ ids: ReadonlySet<string>; words: string } | null>(null);
  // The cancel of several runs waiting for the user to confirm it, and the selected runs it leaves alone.
  const [confirming, setConfirming] = createSignal<{ fit: Card[]; left: Card[] } | null>(null);
  const titleOf = (runId: string) => {
    const card = store.state.runs?.runs.find((c) => c.run_id === runId);
    return card ? `“${card.title}”` : runId;
  };
  const actions = runActions(store, feedback, titleOf, (runId, words) => setActing(runId === null ? null : { ids: new Set([runId]), words }));
  const held = actions.held;
  const found = createMemo(() => (store.state.runs?.runs ?? []).filter((card) => matches(card, store.state.runQuery)));
  const bySection = createMemo(() => {
    const grouped = new Map<SectionId, Card[]>();
    for (const card of found()) {
      const runs = grouped.get(sectionOf(card));
      if (runs) runs.push(card);
      else grouped.set(sectionOf(card), [card]);
    }
    return grouped;
  });
  const runsIn = (id: SectionId) => bySection().get(id) ?? [];
  const sections = () => SECTIONS.filter((section) => runsIn(section.id).length > 0);
  const folded = (id: SectionId) => store.state.runFolded.includes(id);
  const shownIn = (id: SectionId) => (folded(id) ? [] : runsIn(id).slice(0, store.state.runLimits[id] ?? FIRST_PAGE));
  // Every run shown, in order, which j and k step through and ⌘A selects.
  const shown = () => sections().flatMap((section) => shownIn(section.id));
  const checkedIds = createMemo(() => new Set(store.state.runChecked));
  const isChecked = (runId: string) => checkedIds().has(runId);
  // Only listed runs the search finds count, so a run deleted meanwhile drops out; in the order
  // the sections show them, which is the order an action lists them in.
  const checked = () => sections().flatMap((section) => runsIn(section.id).filter((card) => isChecked(card.run_id)));
  const checkedSections = () => SECTIONS.filter((section) => checked().some((card) => sectionOf(card) === section.id));
  // The last run whose box was clicked or toggled with x, where a Shift+click's range starts.
  let anchor: string | null = null;
  let listArea: HTMLDivElement | undefined;

  const setChecked = (runIds: string[], on: boolean) => {
    const now = untrack(() => store.state.runChecked);
    store.checkRuns(on ? [...now, ...runIds.filter((id) => !now.includes(id))] : now.filter((id) => !runIds.includes(id)));
  };
  /** Selects or clears the run, or with range every run shown from the anchor to it when the anchor
   * is in the same section. */
  const toggle = (card: Card, range: boolean) => {
    const rows = untrack(() => shownIn(sectionOf(card))).map((row) => row.run_id);
    const on = !untrack(() => isChecked(card.run_id));
    const from = range && anchor !== null ? rows.indexOf(anchor) : -1;
    const to = rows.indexOf(card.run_id);
    setChecked(from < 0 || to < 0 ? [card.run_id] : rows.slice(Math.min(from, to), Math.max(from, to) + 1), on);
    anchor = card.run_id;
  };
  /** Selects every run of the section, on every page, or clears them when all are selected. */
  const toggleSection = (id: SectionId) => {
    const ids = untrack(() => runsIn(id)).map((card) => card.run_id);
    setChecked(ids, !untrack(() => ids.every(isChecked)));
    anchor = null;
  };
  const selectShown = () => {
    setChecked(untrack(shown).map((card) => card.run_id), true);
    anchor = null;
  };

  /** Runs the action with one call on the picked runs it fits, after a confirmation that counts
   * them for a cancel of more than one. */
  const act = (action: BatchAction, picked: Card[]) => {
    if (store.heldNow() || feedback.busy()) return;
    const fit = picked.filter(ACTIONS[action].fits);
    const left = picked.filter((card) => !ACTIONS[action].fits(card));
    if (fit.length === 0) return;
    if (action === "cancel" && fit.length > 1) setConfirming({ fit, left });
    else void run(action, fit, left);
  };
  const run = async (action: BatchAction, fit: Card[], left: Card[]) => {
    if (store.heldNow() || feedback.busy()) return;
    const ids = fit.map((card) => card.run_id);
    setActing({ ids: new Set(ids), words: ACTIONS[action].card });
    const what = ids.length === 1 ? titleOf(ids[0]) : runs(ids.length);
    await feedback.run(`${ACTIONS[action].doing} ${what}…`, async () => {
      try {
        const outcome = await store.runBatch(action, ids);
        // The runs it acted on leave the selection, and those Monopole refused join it, to try again;
        // those it left alone stay as they were.
        const done = new Set(outcome.done);
        const kept = store.state.runChecked.filter((id) => !done.has(id));
        store.checkRuns([...kept, ...outcome.failed.map((failure) => failure.item).filter((id) => !kept.includes(id))]);
        return batchNotice(action, outcome, left);
      } finally {
        setActing(null);
      }
    });
  };
  const compare = () => {
    const [a, b] = checked();
    store.open(`/compare/${encodeURIComponent(a.run_id)}/${encodeURIComponent(b.run_id)}`);
  };
  const barActions = () => {
    const picked = checked();
    return ORDER.flatMap((action) => {
      const fit = picked.filter(ACTIONS[action].fits).length;
      return fit > 0 ? [{ action, label: countedLabel(action, fit, picked.length, "bar") }] : [];
    });
  };
  const selectedWords = () => {
    const where = checkedSections();
    return `${checked().length} selected in ${where.length === 1 ? where[0].title : `${where.length} sections`}`;
  };
  /** The header's line: how many runs the span holds, and how many older ones that aren't done the
   * list shows too, such as "12 runs from today, and 2 older ones that aren't done". */
  const summary = () => {
    const list = store.state.runs;
    if (!list) return "";
    const since = list.since === null ? null : Date.parse(list.since);
    const recent = since === null ? list.runs.length : list.runs.filter((card) => Date.parse(card.created_at) >= since).length;
    const older = list.runs.length - recent;
    const words = spanOf(store.state.runSpan).words;
    const first = (recent === 0 ? `No runs ${words}` : `${runs(recent)} ${words}`).trim();
    return older === 0 ? first : `${first}, and ${older} older ${older === 1 ? "one that isn't" : "ones that aren't"} done`;
  };
  const wider = () => SPANS[SPANS.findIndex((span) => span.value === store.state.runSpan) + 1];

  onSettled(() => {
    const onClick = (event: MouseEvent) => {
      const target = event.target as Element | null;
      if (!target?.closest(".m-popover, .m-status-button")) setOpenRun(null);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        // Esc closes the innermost thing: an open popover or menu first, then the selection.
        if (untrack(openRun) !== null) setOpenRun(null);
        else if (!event.defaultPrevented && !typing(event) && !layerOpen() && untrack(() => store.state.runChecked.length) > 0) {
          event.preventDefault();
          store.checkRuns([]);
        }
        return;
      }
      if (event.defaultPrevented || typing(event) || event.altKey) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "a" && !event.shiftKey) {
        if (layerOpen()) return;
        event.preventDefault();
        selectShown();
        return;
      }
      if (event.metaKey || event.ctrlKey) return;
      if (event.key !== "j" && event.key !== "k" && event.key !== "Enter" && event.key !== "x") return;
      if (layerOpen()) return;
      const cards = untrack(shown);
      const now = cards.findIndex((card) => card.run_id === untrack(() => store.state.runSelected));
      if (event.key === "x") {
        if (now < 0) return;
        event.preventDefault();
        toggle(cards[now], false);
        return;
      }
      if (event.key === "Enter") {
        // A focused button, the selected run's title among them, takes Enter itself.
        if (now < 0 || (document.activeElement && document.activeElement !== document.body)) return;
        event.preventDefault();
        store.open(`/runs/${encodeURIComponent(cards[now].run_id)}`);
        return;
      }
      if (cards.length === 0) return;
      event.preventDefault();
      const by = event.key === "j" ? 1 : -1;
      const next = cards[now < 0 ? (by > 0 ? 0 : cards.length - 1) : (now + by + cards.length) % cards.length];
      store.selectRun(next.run_id);
      // It jumps there at once, with no smooth scroll, as keyboard moves don't animate.
      const title = listArea?.querySelector<HTMLButtonElement>(`[data-run="${CSS.escape(next.run_id)}"] .m-title`);
      title?.focus();
      title?.scrollIntoView?.({ block: "nearest" });
    };
    document.addEventListener("click", onClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("click", onClick);
      document.removeEventListener("keydown", onKey);
    };
  });

  return (
    <section class="m-tab">
      <div class="m-sticky">
        <PageHeader
          title="Runs"
          meta={summary() || undefined}
          menu={[
            { value: "select-shown", label: "Select every run shown · ⌘A" },
            { value: "refresh", label: "Read again" },
          ]}
          onMenu={(value) => (value === "select-shown" ? selectShown() : store.refresh())}
        >
          <Button variant="primary" onClick={() => store.open("/new")}>
            New run
          </Button>
          <Button onClick={() => void store.checkProviders()} disabled={store.state.checking || store.held()}>
            {store.state.checking ? "Checking…" : "Check providers"}
          </Button>
        </PageHeader>
        {/* The bar for the selected runs, and what the last action did, stay under the header, in
            view however far the list is scrolled. */}
        <Show when={checked().length > 0 || feedback.line() !== null}>
          <div class="m-batch-row">
            <Show when={checked().length > 0}>
              <div class="m-batch" role="toolbar" aria-label="Selected runs">
                <strong>{selectedWords()}</strong>
                <Show when={checked().length === 2}>
                  <Button onClick={compare}>Compare</Button>
                </Show>
                <For each={barActions()}>
                  {(item) => (
                    <Button onClick={() => act(item.action, checked())} disabled={held()}>
                      {item.label}
                    </Button>
                  )}
                </For>
                <button type="button" class="m-link" onClick={() => store.checkRuns([])}>
                  Clear · Esc
                </button>
              </div>
            </Show>
            <FeedbackLine feedback={feedback} />
          </div>
        </Show>
      </div>
      <div class="m-column">
        <div class="m-toolbar">
          <input
            class="m-search"
            type="search"
            aria-label="Search runs"
            placeholder="Search titles, run IDs, judges…"
            value={store.state.runQuery}
            onInput={(event) => store.filterRuns(event.currentTarget.value)}
          />
          <Menu
            label="How far back the list goes"
            text={spanOf(store.state.runSpan).label}
            items={SPANS.map((span) => ({ value: span.value, label: span.label, type: "radio" as const, checked: span.value === store.state.runSpan }))}
            onSelect={(value) => store.setSpan(value as Span)}
          />
        </div>
        <Show when={store.state.loadError}>
          {(error) => (
            <p class="m-error" role="alert">
              {error()}
            </p>
          )}
        </Show>
        <Show when={store.state.runs} fallback={<p class="m-hint" role="status">Reading runs…</p>}>
          {(list) => (
            <Show
              when={list().runs.length > 0}
              fallback={
                <Show when={wider()} fallback={<p class="m-hint">No runs yet. Start one from New run.</p>}>
                  {(next) => (
                    <p class="m-hint">
                      <button type="button" class="m-link" onClick={() => store.setSpan(next().value)}>
                        Show the {next().label.toLowerCase()}
                      </button>
                    </p>
                  )}
                </Show>
              }
            >
              <Show
                when={found().length > 0}
                fallback={
                  <p class="m-hint">
                    No runs match.{" "}
                    <button type="button" class="m-link" onClick={() => store.filterRuns("")}>
                      Clear the search
                    </button>
                  </p>
                }
              >
                <div class="m-sections" ref={(element: HTMLDivElement) => (listArea = element)}>
                  <For each={sections()}>
                    {(section) => {
                      const all = () => runsIn(section.id);
                      const count = () => all().length;
                      const every = () => all().every((card) => isChecked(card.run_id));
                      const some = () => all().some((card) => isChecked(card.run_id));
                      const rest = () => count() - shownIn(section.id).length;
                      const fitting = (action: BatchAction) => all().filter(ACTIONS[action].fits).length;
                      const sectionLabel = (action: BatchAction) => countedLabel(action, fitting(action), count(), "header");
                      // The header's link, while its action fits any of the section's runs, and
                      // the other actions that fit any of them, for its ⋯ menu.
                      const link = () => (section.primary !== null && fitting(section.primary) > 0 ? section.primary : null);
                      const more = () => ORDER.filter((action) => action !== section.primary && fitting(action) > 0);
                      return (
                        <section class="m-section" aria-label={section.title}>
                          <div class="m-section-head">
                            <input
                              type="checkbox"
                              class="m-check"
                              aria-label={`Select all ${count()} in ${section.title}`}
                              checked={every()}
                              prop:indeterminate={some() && !every()}
                              onClick={(event) => {
                                // The list's state decides; the box only draws it.
                                event.preventDefault();
                                toggleSection(section.id);
                              }}
                            />
                            <h2>
                              <button
                                type="button"
                                class="m-section-toggle"
                                aria-expanded={folded(section.id) ? "false" : "true"}
                                onClick={() => store.foldSection(section.id, !folded(section.id))}
                              >
                                <span class="m-fold-icon" aria-hidden="true">
                                  {folded(section.id) ? <ChevronRightIcon /> : <ChevronDownIcon />}
                                </span>
                                <StatusDot status={section.dot} />
                                {section.title} · {count()}
                              </button>
                            </h2>
                            <div class="m-section-actions">
                              <Show when={link()}>
                                {(action) => (
                                  <button type="button" class="m-link" disabled={held()} onClick={() => act(action(), all())}>
                                    {sectionLabel(action())}
                                  </button>
                                )}
                              </Show>
                              <Show when={more().length > 0}>
                                <Menu
                                  label={`More actions for ${section.title}`}
                                  icon={<EllipsisIcon />}
                                  items={more().map((action) => ({ value: action, label: sectionLabel(action), disabled: held() }))}
                                  onSelect={(value) => act(value as BatchAction, all())}
                                />
                              </Show>
                            </div>
                          </div>
                          <Show when={!folded(section.id)}>
                            <ul class="m-runs" aria-label={`${section.title} runs`}>
                              <For each={shownIn(section.id)}>
                                {(card) => (
                                  <RunCard
                                    card={card}
                                    sectionTitle={section.title}
                                    open={openRun() === card.run_id}
                                    selected={store.state.runSelected === card.run_id}
                                    checked={isChecked(card.run_id)}
                                    acting={acting()?.ids.has(card.run_id) ? acting()!.words : null}
                                    onCheck={(range) => toggle(card, range)}
                                    onSelect={() => store.selectRun(card.run_id)}
                                    onToggle={() => setOpenRun(openRun() === card.run_id ? null : card.run_id)}
                                    onOpenRun={() => store.open(`/runs/${encodeURIComponent(card.run_id)}`)}
                                    actions={actions}
                                  />
                                )}
                              </For>
                            </ul>
                            <Show when={rest() > 0}>
                              <div class="m-more">
                                <Button onClick={() => store.showRuns(section.id, shownIn(section.id).length + PAGE)}>
                                  Show {Math.min(PAGE, rest())} more
                                </Button>
                                <Show when={rest() > PAGE}>
                                  <Button onClick={() => store.showRuns(section.id, Infinity)}>Show all {count()}</Button>
                                </Show>
                              </div>
                            </Show>
                          </Show>
                        </section>
                      );
                    }}
                  </For>
                </div>
              </Show>
            </Show>
          )}
        </Show>
      </div>
      {/* Mounted only while it asks, since the list's keys stand aside for any dialog in the page. */}
      <Show when={confirming()}>
        {(cancel) => (
          <ConfirmDialog
            open
            title={`Cancel ${cancel().fit.length} runs?`}
            confirmLabel={`Cancel ${cancel().fit.length} runs`}
            cancelLabel="Keep them running"
            onConfirm={() => {
              const { fit, left } = cancel();
              setConfirming(null);
              void run("cancel", fit, left);
            }}
            onCancel={() => setConfirming(null)}
          >
            <p>Monopole's daemon stops each run's stage, its model calls, and its sandbox. The runs move to Done, and Rerun starts each again as a new run.</p>
            <Show when={cancel().left.length}>{(n) => <p>It leaves {runs(n())} you selected alone: not running.</p>}</Show>
          </ConfirmDialog>
        )}
      </Show>
    </section>
  );
}

function RunCard(props: {
  card: Card;
  /** The title of the card's section, whose words the card leaves out rather than repeat. */
  sectionTitle: string;
  open: boolean;
  selected: boolean;
  /** Whether the card's checkbox is checked. */
  checked: boolean;
  /** What an action running on the run does to it, such as "rerunning…", or null. */
  acting: string | null;
  /** Checks or clears the run; `range` for Shift+click. */
  onCheck: (range: boolean) => void;
  onSelect: () => void;
  onToggle: () => void;
  onOpenRun: () => void;
  actions: ReturnType<typeof runActions>;
}) {
  const card = () => props.card;
  const menu = () => [
    { value: "open", label: "Open" },
    ...(card().next_stage ? [{ value: "continue", label: "Continue", disabled: props.actions.held() }] : []),
    { value: "rerun", label: "Rerun", disabled: props.actions.held() },
    { value: "edit", label: "Edit and rerun" },
    { value: "delete", label: "Delete", disabled: !card().deletable || props.actions.held() },
  ];
  const onMenu = (value: string) => {
    const id = card().run_id;
    if (value === "open") props.onOpenRun();
    else if (value === "continue") void props.actions.continueRun(id);
    else if (value === "rerun") void props.actions.rerun(id);
    else if (value === "edit") props.actions.editAndRerun(id);
    else void props.actions.remove(id);
  };
  const popoverId = () => `cause-${card().run_id}`;
  return (
    <li
      class="m-card"
      data-group={card().group ?? "draft"}
      data-run={card().run_id}
      data-selected={props.selected ? "" : undefined}
      data-checked={props.checked ? "" : undefined}
      onClick={(event) => {
        if (!(event.target as Element).closest("button, input, a, [role='menu'], .m-popover")) props.onSelect();
      }}
    >
      <input
        type="checkbox"
        class="m-check"
        aria-label={`Select ${card().run_id}`}
        checked={props.checked}
        onClick={(event) => {
          // The list's state decides; the box only draws it.
          event.preventDefault();
          props.onCheck(event.shiftKey);
        }}
      />
      <div class="m-card-body">
        <button type="button" class="m-title" onClick={props.onOpenRun}>
          {card().title}
        </button>
        <div class="m-meta m-mono">{meta(card())}</div>
        <div class="m-facts">
          <Show when={card().judges.length > 0}>
            <span>{card().judges.map((judge) => judge.label).join(", ")}</span>
          </Show>
          <Show when={ratings(card())}>{(text) => <strong>· {text()}</strong>}</Show>
          <Show when={card().failure}>{(failure) => <span>· stopped at {failure().stopped_at}</span>}</Show>
          <Show when={card().progress}>{(progress) => <span>· {progress()}</span>}</Show>
          <Show when={props.acting}>{(words) => <span>· {words()}</span>}</Show>
        </div>
        <Show when={card().proposal}>{(proposal) => <ProposalRow proposal={proposal()} />}</Show>
      </div>
      <div class="m-card-side">
        {/* The section's header carries the status's dot; the card keeps its words, unless they
            are the header's own. */}
        <Show
          when={card().failure}
          fallback={
            <Show when={card().label !== props.sectionTitle}>
              <span class="m-status">{card().label}</span>
            </Show>
          }
        >
          {(failure) => (
            <>
              <button
                type="button"
                class="m-status m-status-button"
                aria-expanded={props.open ? "true" : "false"}
                aria-controls={popoverId()}
                onClick={props.onToggle}
              >
                {card().label}
                <span class="m-caret" aria-hidden="true">▾</span>
              </button>
              <Show when={props.open}>
                <div class="m-popover" id={popoverId()} role="dialog" aria-label={`Why ${card().run_id} failed`}>
                  <h3 class="m-failed">{card().label}</h3>
                  <p>{failure().cause}</p>
                  <dl class="m-kv">
                    <dt>Rubric or step</dt>
                    <dd>{failure().stopped_at}</dd>
                    <dt>Judges</dt>
                    <dd>{card().judges.map((judge) => judge.label).join(", ") || "—"}</dd>
                    <dt>Run</dt>
                    <dd class="m-mono">{card().run_id}</dd>
                  </dl>
                  <div class="m-actions">
                    <Button onClick={() => props.actions.rerun(card().run_id)} disabled={props.actions.held()}>
                      Rerun
                    </Button>
                    <Button onClick={() => props.actions.editAndRerun(card().run_id)}>Edit and rerun</Button>
                    <Button onClick={props.onOpenRun}>Open run</Button>
                  </div>
                </div>
              </Show>
            </>
          )}
        </Show>
        <Menu label={`More actions for ${card().run_id}`} icon={<EllipsisIcon />} items={menu()} onSelect={onMenu} />
      </div>
    </li>
  );
}
