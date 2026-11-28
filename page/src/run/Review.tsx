import { createMemo, createSignal, For, Show } from "solid-js";
import { Button, Diff, Textarea } from "@prompting-time/ui";
import type { ReflectionBundleSnapshot, ReflectionReviewState, ReflectionTargetSnapshot, SuccessfulReflectionResult } from "../../../frontend/src/types";
import type { RunDetail } from "../protocol";
import type { PageStore } from "../store";
import { fixed } from "./words";

const STATUS_WORDS = { pending: "Waiting for your review", promoted: "Promoted", partial: "Partly promoted", dismissed: "Dismissed" } as const;

/** Each file whose text differs between two bundles, with both texts; a file missing on a side
 * is empty there. */
function changedFiles(before: ReflectionBundleSnapshot, after: ReflectionBundleSnapshot) {
  const old = new Map(before.targets.map((target) => [target.locator, target]));
  return after.targets
    .map((target) => ({ locator: target.locator, before: old.get(target.locator), after: target }))
    .filter((file) => (file.before?.exists ? file.before.content : null) !== (file.after.exists ? file.after.content : null));
}

const text = (target: ReflectionTargetSnapshot | undefined) => (target?.exists ? (target.content ?? "") : "");

/**
 * The proposal review: pick which proposal to promote, read each changed file's diff from the
 * current instructions, edit a draft of it, then promote it or dismiss it. Every change names the
 * review revision this page read, so a review another window changed first is refused; the page
 * then reads the run again. Promote confirms in Prompting Time with each file's diff, and refuses
 * when a managed file changed after evaluation, which the drift check here shows first.
 */
export function Review(props: { store: PageStore; run: RunDetail; result: SuccessfulReflectionResult; review: ReflectionReviewState }) {
  const [editing, setEditing] = createSignal<Record<string, string> | null>(null);
  const [error, setError] = createSignal<string | null>(null);
  const [busy, setBusy] = createSignal(false);
  const review = () => props.review;
  const pending = () => review().status === "pending" && props.run.status === "complete";
  const draft = () => review().draft ?? null;
  const selected = () => props.result.candidates.find((candidate) => candidate.candidate_id === review().selected_candidate_id) ?? null;
  // What Promote writes: the saved draft of the selected proposal, else the proposal itself.
  const promoted = createMemo(() => draft()?.bundle ?? selected()?.bundle ?? null);
  const files = createMemo(() => (promoted() ? changedFiles(props.result.baseline, promoted()!) : []));
  const locked = () => busy() || props.store.held() || !pending() || review().stale === true;
  const revisionArgs = () => ["--revision", String(props.run.reflection_review_revision), ...(draft() ? ["--draft-revision", draft()!.revision] : [])];

  const act = async (action: string, args: string[]) => {
    setBusy(true);
    setError(null);
    try {
      await props.store.reviewAction(action, props.run.run_id, args);
      return true;
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
      return false;
    } finally {
      setBusy(false);
    }
  };
  const select = (candidateId: string) => act("select-candidate", ["--revision", String(props.run.reflection_review_revision), "--candidate", candidateId]);
  const startEditing = () => setEditing(Object.fromEntries((promoted()?.targets ?? []).filter((target) => target.exists).map((target) => [target.locator, text(target)])));
  const saveDraft = async () => {
    const edited = editing();
    if (!edited) return;
    // Every file of the proposal, with its text, or null for a file it leaves absent.
    const contents = Object.fromEntries((selected()?.bundle.targets ?? []).map((target) => [target.locator, target.exists ? edited[target.locator] : null]));
    if (await act("save-draft", [...revisionArgs(), JSON.stringify(contents)])) setEditing(null);
  };

  return (
    <section class="m-sub" aria-label="Proposal review">
      <h4>Review · {STATUS_WORDS[review().status]}</h4>
      <Show when={error()}>{(message) => <p class="m-error" role="alert">{message()}</p>}</Show>
      <Show when={review().stale}>
        <p class="m-error" role="alert">
          The managed instructions changed after evaluation, so this proposal can't be promoted: {review().stale_reason ?? "they differ"}.{" "}
          <Show when={review().changed_targets?.length}>Changed: {review().changed_targets!.join(", ")}.</Show>
        </p>
      </Show>
      <Show when={review().receipt}>
        {(receipt) => (
          <ul class="m-mono" aria-label="Promoted files">
            <For each={receipt().outcomes}>
              {(outcome) => (
                <li class={{ "m-failed": outcome.status !== "applied" }}>
                  {outcome.action} {outcome.locator}: {outcome.status === "applied" ? "written" : `not written (${outcome.message ?? outcome.reason})`}
                </li>
              )}
            </For>
          </ul>
        )}
      </Show>
      <Show when={pending()}>
        <fieldset class="m-candidates" disabled={locked()}>
          <legend>Proposal to promote</legend>
          <For each={props.result.candidates}>
            {(candidate, index) => (
              <label>
                <input
                  type="radio"
                  name={`candidate-${props.run.run_id}`}
                  checked={candidate.candidate_id === review().selected_candidate_id}
                  disabled={draft() !== null && candidate.candidate_id !== review().selected_candidate_id}
                  onChange={() => void select(candidate.candidate_id)}
                />{" "}
                Proposal {index() + 1} · predicted {fixed(candidate.score, 3)}
                {candidate.candidate_id === props.result.recommended_candidate_id ? " · passed the A/B check" : ""}
              </label>
            )}
          </For>
          <Show when={draft()}>
            <p class="m-hint">Discard the edited draft to choose another proposal.</p>
          </Show>
        </fieldset>
      </Show>
      <Show when={draft()}>
        <p class="m-hint">Promote writes your edited draft, which no evaluator scored.</p>
      </Show>
      <Show
        when={editing()}
        fallback={
          <For each={files()} fallback={<p class="m-quiet">The proposal changes no file.</p>}>
            {(file) => (
              <Diff layout="unified" oldFile={{ name: file.locator, contents: text(file.before) }} newFile={{ name: file.locator, contents: text(file.after) }} />
            )}
          </For>
        }
      >
        {(edited) => (
          <For each={Object.keys(edited())}>
            {(locator) => (
              <Textarea
                label={locator}
                grow
                rows={8}
                value={edited()[locator]}
                onInput={(event) => setEditing({ ...editing()!, [locator]: event.currentTarget.value })}
              />
            )}
          </For>
        )}
      </Show>
      <Show when={pending()}>
        <div class="m-actions">
          <Show
            when={editing()}
            fallback={
              <>
                <Button variant="primary" disabled={locked() || !promoted()} onClick={() => void act("promote", revisionArgs())}>
                  Promote
                </Button>
                <Button disabled={locked() || props.run.shortened} title={props.run.shortened ? "This run is cut to fit, so its files can't be edited here." : undefined} onClick={startEditing}>
                  Edit
                </Button>
                <Show when={draft()}>
                  <Button disabled={locked()} onClick={() => void act("reset-draft", revisionArgs())}>
                    Discard draft
                  </Button>
                </Show>
                <Button disabled={locked()} onClick={() => void act("dismiss", ["--revision", String(props.run.reflection_review_revision)])}>
                  Dismiss
                </Button>
              </>
            }
          >
            <Button variant="primary" disabled={locked()} onClick={() => void saveDraft()}>
              Save draft
            </Button>
            <Button onClick={() => setEditing(null)}>Cancel editing</Button>
          </Show>
        </div>
      </Show>
    </section>
  );
}
