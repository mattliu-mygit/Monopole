import { createSignal, onCleanup, Show } from "solid-js";
import { CallError } from "./protocol";

/** How long an action's call runs before its pending line adds "still working". */
export const SLOW_MS = 10_000;

/** What an action's call did, as its line says it: what worked, and what failed and why, either or both. */
export interface Said {
  text?: string;
  failed?: string;
}

type Line = { pending: string; slow: boolean } | Said;

/**
 * The line that says an action was pressed and then what it did: `run` shows its pending words the
 * moment the click lands, "Rerunning 4 runs…", adds "still working" once the call runs SLOW_MS, and
 * replaces them with what the call did or why it failed. A confirmation the user cancelled in
 * Prompting Time is no failure: the line says so in plain words. While one runs, `run` refuses
 * another, read from a plain variable rather than the line, since Solid draws the line only at its
 * next flush and a second click can land before that.
 */
export function createFeedback() {
  const [line, setLine] = createSignal<Line | null>(null);
  let running = false;
  let slow: ReturnType<typeof setTimeout> | undefined;
  onCleanup(() => clearTimeout(slow));
  return {
    line,
    /** Whether a call runs, for the controls that start one. */
    pending: () => {
      const current = line();
      return current !== null && "pending" in current;
    },
    /** Whether a call runs, read at once, for a click handler. */
    busy: () => running,
    clear: () => setLine(null),
    /** Shows pending, runs work, and shows what it says or why it threw; false, running nothing, while
     * another call runs. */
    async run(pending: string, work: () => Promise<Said>): Promise<boolean> {
      if (running) return false;
      running = true;
      setLine({ pending, slow: false });
      slow = setTimeout(() => setLine({ pending, slow: true }), SLOW_MS);
      let said: Said;
      try {
        said = await work();
      } catch (error) {
        const words = error instanceof Error ? error.message : String(error);
        said = error instanceof CallError && error.failure.stage === "cancelled" ? { text: words } : { failed: words };
      }
      clearTimeout(slow);
      running = false;
      setLine(said.text || said.failed ? said : null);
      return true;
    },
  };
}

export type Feedback = ReturnType<typeof createFeedback>;

/** A feedback's line: the pending words, or what the call did, and under it "Failed:" in red and
 * why; each result with Dismiss. */
export function FeedbackLine(props: { feedback: Feedback }) {
  const pending = () => {
    const now = props.feedback.line();
    return now && "pending" in now ? now : null;
  };
  const said = () => {
    const now = props.feedback.line();
    return now && !("pending" in now) ? now : null;
  };
  const dismiss = () => (
    <button type="button" class="m-link" onClick={() => props.feedback.clear()}>
      Dismiss
    </button>
  );
  return (
    <>
      <Show when={pending()}>
        {(now) => (
          <p class="m-result m-notice" role="status" aria-busy="true">
            <span>{now().slow ? `${now().pending} still working` : now().pending}</span>
          </p>
        )}
      </Show>
      <Show when={said()?.text}>
        {(text) => (
          <p class="m-result m-notice" role="status">
            <span>{text()}</span>
            <Show when={!said()?.failed}>{dismiss()}</Show>
          </p>
        )}
      </Show>
      <Show when={said()?.failed}>
        {(failed) => (
          <p class="m-result m-failed-line" role="alert">
            <span>
              <strong class="m-failed">Failed:</strong> {failed()}
            </span>
            {dismiss()}
          </p>
        )}
      </Show>
    </>
  );
}
