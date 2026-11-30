import { fireEvent as dom, screen, waitFor, within } from "@testing-library/dom";
import { flush } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as fixtures from "./fixtures";
import { renderWithFakeHost } from "./test/connect";

// Selecting runs in any sections of the list and acting on them at once. The clock reads 3 PM on
// Nov 29, so fixtures.manyCards() and the page agree on what today is; only Date is faked, so the
// page's timers run.

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(2026, 10, 29, 15, 0));
});
afterEach(() => vi.useRealTimers());

const click = (element: Element, init: object = {}) => (dom.click(element, init), flush());
const key = (k: string, init: object = {}, target: Element = document.activeElement ?? document.body) => (dom.keyDown(target, { key: k, ...init }), flush());
const boxes = () => screen.queryAllByRole("checkbox", { name: /^Select run-/ }) as HTMLInputElement[];
const box = (runId: string) => screen.getByRole("checkbox", { name: `Select ${runId}` }) as HTMLInputElement;
const bar = () => screen.queryByRole("toolbar", { name: "Selected runs" });
const barButtons = () => within(bar()!).getAllByRole("button").map((button) => button.textContent);
const barButton = (name: string) => within(bar()!).queryByRole("button", { name });
const ready = () => screen.findByText("Lets pause after scoring editing the skill copies");
const many = () => screen.findByRole("region", { name: "Run failed" });

/** Selects the run with a click on its card, then selects it with x. */
function check(runId: string) {
  click(document.querySelector(`[data-run="${runId}"] .m-meta`)!);
  key("x", {}, document.body);
}

// After an action, the page holds the action buttons disabled for HOLD_MS, so a test waits for the
// next button it presses to be enabled.
const enabled = (find: () => HTMLElement | null) =>
  waitFor(
    () => {
      const button = find();
      expect(button).toBeEnabled();
      return button!;
    },
    { timeout: 2_000 },
  );

describe("selecting runs", () => {
  it("shows every card's box before any run is selected, and a click on one selects its run without opening it", async () => {
    const host = renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    const cards = document.querySelectorAll(".m-card");
    expect(cards.length).toBe(29);
    expect(boxes()).toHaveLength(cards.length);
    expect(bar()).toBeNull();

    click(box("run-review-002"));
    expect(box("run-review-002").checked).toBe(true);
    expect(within(bar()!).getByText("1 selected in Review needed")).toBeInTheDocument();
    // The run stays in the list: nothing read it to open it, and j and k's mark didn't move to it.
    expect(host.calls().some((call) => call[0] === "run")).toBe(false);
    expect(screen.getByRole("heading", { name: "Runs" })).toBeInTheDocument();
    expect(document.querySelector(".m-card[data-selected]")).toBeNull();

    // Boxes in other sections add to the selection; x adds the run j selected.
    click(box("run-done-003"));
    key("j", {}, document.body);
    key("x");
    expect(box("run-failed-001").checked).toBe(true);
    expect(within(bar()!).getByText("3 selected in 3 sections")).toBeInTheDocument();
    click(box("run-done-003"));
    expect(within(bar()!).getByText("2 selected in 2 sections")).toBeInTheDocument();

    key("Escape");
    expect(bar()).toBeNull();
    expect(boxes()).toHaveLength(cards.length);
  });

  it("closes an open menu with Esc before it clears the selection", async () => {
    renderWithFakeHost();
    await ready();
    check("run-review01");
    click(screen.getByRole("button", { name: "More actions for run-failed01" }));
    key("Escape", {}, await screen.findByRole("menu"));
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
    expect(box("run-review01").checked).toBe(true);
    key("Escape", {}, document.body);
    expect(bar()).toBeNull();
  });

  it("selects a range with Shift+click within a section, and only the clicked run across sections", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    click(box("run-failed-001"));
    click(box("run-failed-003"), { shiftKey: true });
    expect(["run-failed-001", "run-failed-002", "run-failed-003", "run-failed-004"].map((id) => box(id).checked)).toEqual([true, true, true, false]);
    expect(within(bar()!).getByText("3 selected in Run failed")).toBeInTheDocument();
    // The anchor is in Run failed, so Shift+click in Review needed selects that run alone.
    click(box("run-review-001"), { shiftKey: true });
    expect(within(bar()!).getByText("4 selected in 2 sections")).toBeInTheDocument();
    expect(box("run-failed-005").checked).toBe(false);
    // A plain click clears one box, and the list's keys still work from a focused box.
    click(box("run-failed-002"));
    expect(box("run-failed-002").checked).toBe(false);
    box("run-failed-001").focus();
    key("Escape");
    expect(bar()).toBeNull();
  });

  it("selects every run shown with ⌘A, past folded sections and later pages, and a new search clears them", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    click(screen.getByRole("button", { name: "Done · 14" }));
    key("a", { metaKey: true }, document.body);
    // Ten of Run failed's 12, and Review needed's, Waiting for you's, and Running's three each.
    expect(within(bar()!).getByText("19 selected in 4 sections")).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "Select run-failed-011" })).toBeNull();
    // In the search, ⌘A selects its text instead.
    key("a", { metaKey: true }, screen.getByRole("searchbox", { name: "Search runs" }));
    dom.input(screen.getByRole("searchbox", { name: "Search runs" }), { target: { value: "flaky" } });
    flush();
    expect(bar()).toBeNull();
    // The search finds one run in Run failed and one in Done, which stays folded.
    key("a", { ctrlKey: true }, document.body);
    expect(within(bar()!).getByText("1 selected in Run failed")).toBeInTheDocument();
  });
});

describe("the bar for runs selected across sections", () => {
  it("counts the runs and sections, and offers each action that fits any of them with how many of how many", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    check("run-failed-001");
    check("run-failed-002");
    check("run-running-001");
    check("run-waiting-001");
    expect(within(bar()!).getByText("4 selected in 3 sections")).toBeInTheDocument();
    expect(barButtons()).toEqual(["Continue 1 of 4", "Cancel 2 of 4", "Rerun 4", "Delete 2 of 4", "Clear · Esc"]);

    // Two selected also offer Compare; one names each action alone.
    key("Escape", {}, document.body);
    check("run-review-001");
    expect(barButtons()).toEqual(["Rerun", "Delete", "Clear · Esc"]);
    check("run-done-001");
    expect(barButtons()).toEqual(["Compare", "Rerun 2", "Delete 2", "Clear · Esc"]);
  });

  it("deletes the runs it fits with one call, says which it left alone and why, and keeps those selected", async () => {
    const confirm = vi.fn(() => true);
    const host = renderWithFakeHost({ runs: fixtures.manyCards(), confirm });
    await many();
    check("run-done-001");
    check("run-done-002");
    check("run-running-001");
    check("run-running-002");
    click(barButton("Delete 2 of 4")!);

    expect(await screen.findByText("Deleted 2 runs. Left 2 alone: still running.")).toBeInTheDocument();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(host.calls()).toContainEqual(["delete", "--item", "run-done-001", "--item", "run-done-002"]);
    await waitFor(() => expect(document.querySelector('[data-run="run-done-001"]')).toBeNull());
    expect(within(bar()!).getByText("2 selected in Running")).toBeInTheDocument();
    expect([box("run-running-001").checked, box("run-running-002").checked]).toEqual([true, true]);
  });

  it("reruns every selected run, keeps selected the one Monopole refused, and names why", async () => {
    const confirm = vi.fn(() => true);
    const host = renderWithFakeHost({ confirm, serverRefuses: { "run-failed01": "judge GPT-5.6 Sol is no longer in the catalog" } });
    await ready();
    check("run-review01");
    check("run-failed01");
    click(barButton("Rerun 2")!);

    expect(await screen.findByText("Reran 1 run.")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Failed: run-failed01: judge GPT-5.6 Sol is no longer in the catalog");
    expect(host.calls()).toContainEqual(["rerun", "--item", "run-failed01", "--item", "run-review01"]);
    expect(within(bar()!).getByText("1 selected in Run failed")).toBeInTheDocument();
    expect(box("run-failed01").checked).toBe(true);
    // The list stays open; it doesn't jump to a new run.
    expect(host.calls().some((call) => call[0] === "run")).toBe(false);
  });

  it("asks before it cancels more than one run, with how many, and cancels them with one call", async () => {
    const confirm = vi.fn(() => true);
    const host = renderWithFakeHost({ runs: fixtures.manyCards(), confirm });
    await many();
    check("run-running-001");
    check("run-waiting-001");
    check("run-failed-001");
    click(barButton("Cancel 2 of 3")!);

    const dialog = await screen.findByRole("alertdialog", { name: "Cancel 2 runs?" });
    expect(within(dialog).getByText("It leaves 1 run you selected alone: not running.")).toBeInTheDocument();
    click(within(dialog).getByRole("button", { name: "Keep them running" }));
    expect(host.calls().some((call) => call[0] === "cancel")).toBe(false);

    click(await enabled(() => barButton("Cancel 2 of 3")));
    click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Cancel 2 runs" }));
    expect(await screen.findByText("Cancelled 2 runs. Left 1 alone: not running.")).toBeInTheDocument();
    // Cancel isn't marked confirm, so Prompting Time doesn't ask; the page did.
    expect(confirm).not.toHaveBeenCalled();
    expect(host.calls()).toContainEqual(["cancel", "--item", "run-waiting-001", "--item", "run-running-001"]);
    expect(within(bar()!).getByText("1 selected in Run failed")).toBeInTheDocument();
  });

  it("keeps the selection and shows why when the confirmation is cancelled", async () => {
    renderWithFakeHost({ confirm: () => false });
    await ready();
    check("run-waiting1");
    click(barButton("Continue")!);

    expect(await screen.findByText("Nothing ran: the confirmation was cancelled.")).toBeInTheDocument();
    expect(box("run-waiting1").checked).toBe(true);
  });

  it("compares two selected runs' rubric ratings and proposal scores", async () => {
    const host = renderWithFakeHost();
    await ready();
    check("run-review01");
    check("run-failed01");
    click(barButton("Compare")!);

    const table = await screen.findByRole("table");
    expect(host.calls()).toEqual(expect.arrayContaining([["run", "--item", "run-failed01"], ["run", "--item", "run-review01"]]));
    const row = (name: string) => within(table).getByRole("row", { name: new RegExp(`^${name}`) }).textContent;
    expect(row("Verification Discipline")).toBe("Verification Discipline0.750.75+0.00");
    expect(row("Mean rating")).toBe("Mean rating—0.71—");
    expect(row("Proposal: current instructions")).toBe("Proposal: current instructions—0.15—");
    expect(row("Proposal: proposed")).toBe("Proposal: proposed—0.35—");

    click(screen.getByRole("button", { name: "More Compare runs actions" }));
    click(await screen.findByRole("menuitem", { name: "Back to runs" }));
    // The selection stays for the next action.
    expect(await screen.findByText("2 selected in 2 sections")).toBeInTheDocument();
  });
});
