import { fireEvent as dom, screen, waitFor, within } from "@testing-library/dom";
import { flush } from "solid-js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createFeedback, FeedbackLine, SLOW_MS, type Feedback } from "./feedback";
import { renderWithFakeHost } from "./test/connect";
import { render } from "./test/render";

// What the page says the moment an action is pressed, while its call runs, as while Prompting Time's
// confirmation is open, and once it returns, with the fake host holding the call until the test
// lets it go.

const click = (element: Element) => (dom.click(element), flush());
const bar = () => screen.getByRole("toolbar", { name: "Selected runs" });
const card = (runId: string) => document.querySelector<HTMLElement>(`.m-card[data-run="${runId}"]`)!;

/** A call the fake host holds until `open` or `fail`. */
function gate<T = void>() {
  let open!: (value: T) => void;
  let fail!: (error: Error) => void;
  const promise = new Promise<T>((resolve, reject) => ((open = resolve), (fail = reject)));
  return { promise, open, fail };
}

describe("instant feedback on actions", () => {
  afterEach(() => vi.useRealTimers());

  it("sends one call for a double click on the bar, says at once what it does, marks the cards, then says what it did", async () => {
    const confirmed = gate<boolean>();
    const host = renderWithFakeHost({ confirm: () => confirmed.promise });
    await screen.findByText("Lets pause after scoring editing the skill copies");
    click(screen.getByRole("checkbox", { name: "Select run-review01" }));
    click(screen.getByRole("checkbox", { name: "Select run-failed01" }));
    const rerun = within(bar()).getByRole("button", { name: "Rerun 2" });

    // Two clicks before Solid draws the first one's disabled button.
    dom.click(rerun);
    dom.click(rerun);
    flush();
    expect(screen.getByRole("status")).toHaveTextContent(/^Rerunning 2 runs…$/);
    expect(rerun).toBeDisabled();
    expect(card("run-review01")).toHaveTextContent("· rerunning…");
    expect(card("run-failed01")).toHaveTextContent("· rerunning…");

    confirmed.open(true);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/^Reran 2 runs\.Dismiss$/));
    expect(card("run-review01")).not.toHaveTextContent("rerunning…");
    expect(host.calls().filter((call) => call[0] === "rerun")).toHaveLength(1);
  });

  it("says a card's Delete at once, and that nothing ran, as no failure, when the confirmation is cancelled", async () => {
    const confirmed = gate<boolean>();
    renderWithFakeHost({ confirm: () => confirmed.promise });
    await screen.findByText("Session 01a1ad64-7d0");
    click(screen.getByRole("button", { name: "More actions for run-failed01" }));
    click(await screen.findByRole("menuitem", { name: "Delete" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Deleting “Session 01a1ad64-7d0”…");
    expect(card("run-failed01")).toHaveTextContent("· deleting…");

    confirmed.open(false);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Nothing ran: the confirmation was cancelled."));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(card("run-failed01")).not.toHaveTextContent("deleting…");
  });

  it("says the run page's Cancel run at once, holds its buttons, and shows the failure, Failed: in red", async () => {
    const held = gate();
    const host = renderWithFakeHost({ openOnReady: "/runs/run-running1", wait: (action) => (action === "cancel" ? held.promise : undefined) });
    const cancel = await screen.findByRole("button", { name: "Cancel run" });
    dom.click(cancel);
    dom.click(cancel);
    flush();
    // The run page has other status lines, such as a stage's progress.
    expect(screen.getByText("Cancelling this run…").closest('[role="status"]')).not.toBeNull();
    expect(cancel).toBeDisabled();
    expect(screen.getByRole("button", { name: "Rerun" })).toBeDisabled();

    held.fail(new Error("Monopole's daemon isn't running"));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Failed: Monopole's daemon isn't running");
    expect(alert.querySelector(".m-failed")).toHaveTextContent(/^Failed:$/);
    expect(screen.queryByText("Cancelling this run…")).toBeNull();
    expect(host.calls().filter((call) => call[0] === "cancel")).toHaveLength(1);
  });

  it("adds still working once a call runs 10 seconds, and refuses a second call meanwhile", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    let feedback!: Feedback;
    render(() => {
      feedback = createFeedback();
      return <FeedbackLine feedback={feedback} />;
    });
    const held = gate();
    const first = feedback.run("Rerunning 4 runs…", async () => (await held.promise, { text: "Reran 4 runs." }));
    flush();
    expect(screen.getByRole("status")).toHaveTextContent(/^Rerunning 4 runs…$/);
    vi.advanceTimersByTime(SLOW_MS - 1);
    flush();
    expect(screen.getByRole("status")).toHaveTextContent(/^Rerunning 4 runs…$/);
    vi.advanceTimersByTime(1);
    flush();
    expect(screen.getByRole("status")).toHaveTextContent(/^Rerunning 4 runs… still working$/);

    expect(await feedback.run("Rerunning 4 runs…", async () => ({ text: "sent twice" }))).toBe(false);
    held.open();
    expect(await first).toBe(true);
    flush();
    expect(screen.getByRole("status")).toHaveTextContent(/^Reran 4 runs\.Dismiss$/);
  });
});
