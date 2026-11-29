import { fireEvent as dom, screen, waitFor, within } from "@testing-library/dom";
import { flush } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as fixtures from "./fixtures";
import { renderWithFakeHost } from "./test/connect";

// The run list's span, its sections by status, each section's pages, its header's checkbox and
// actions, and the keys across sections. The clock reads 3 PM on Nov 29, so fixtures.manyCards()
// and the page agree on what today is; only Date is faked, so the page's timers run.

const NOW = new Date(2026, 10, 29, 15, 0);
beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(NOW);
});
afterEach(() => vi.useRealTimers());

const click = (element: Element, init: object = {}) => (dom.click(element, init), flush());
const key = (k: string, target: Element = document.activeElement ?? document.body) => (dom.keyDown(target, { key: k }), flush());
const section = (title: string) => screen.getByRole("region", { name: title });
const headNames = () => [...document.querySelectorAll(".m-section-toggle")].map((b) => b.textContent);
const titlesIn = (title: string) => [...section(title).querySelectorAll(".m-title")].map((b) => b.textContent);
const idsIn = (title: string) => [...section(title).querySelectorAll("[data-run]")].map((li) => li.getAttribute("data-run"));
const sectionButtons = (title: string) => within(section(title).querySelector(".m-section-head") as HTMLElement).queryAllByRole("button").map((b) => b.textContent);
const bar = () => screen.queryByRole("toolbar", { name: "Selected runs" });
const many = () => screen.findByRole("region", { name: "Run failed" });
/** Midnight here at the start of the span's first day, as the page passes it to `runs --since`. */
const since = (days: number) => new Date(NOW.getFullYear(), NOW.getMonth(), NOW.getDate() - (days - 1)).toISOString();
const doneSince = (days: number | null) =>
  fixtures.manyCards(NOW).filter((card) => card.group === "done" && (days === null || Date.parse(card.created_at) >= Date.parse(since(days)))).length;

async function pickSpan(label: string) {
  click(screen.getByRole("button", { name: /How far back the list goes|Today|Last 7 days|Last 30 days|All time/ }));
  click(await screen.findByRole("menuitemradio", { name: label }));
}

describe("the run list's span", () => {
  it("lists today's runs and every older run that isn't done, with true counts, until a wider span is picked", async () => {
    const host = renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    expect(host.calls()).toContainEqual(["runs", "--since", since(1)]);
    expect(screen.getByRole("heading", { name: "Runs" }).closest("header")).toHaveTextContent("22 runs from today, and 13 older ones that aren't done");
    expect(headNames()).toEqual(["Run failed · 12", "Review needed · 3", "Waiting for you · 3", "Running · 3", "Done · 14"]);
    // The sidebar counts every run that waits on the user, however old, and the running ones.
    const sidebar = screen.getByRole("navigation", { name: "Monopole" });
    expect(within(sidebar).getByRole("button", { name: /^Runs\s*18 need you$/ })).toBeInTheDocument();
    expect(screen.getByText("Running 3 runs")).toBeInTheDocument();

    await pickSpan("Last 7 days");
    await waitFor(() => expect(headNames().at(-1)).toBe(`Done · ${doneSince(7)}`));
    expect(host.calls()).toContainEqual(["runs", "--since", since(7)]);
    await pickSpan("Last 30 days");
    await waitFor(() => expect(headNames().at(-1)).toBe(`Done · ${doneSince(30)}`));
    expect(doneSince(30)).toBeGreaterThan(doneSince(7));
    await pickSpan("All time");
    await waitFor(() => expect(headNames().at(-1)).toBe("Done · 129"));
    expect(host.calls().at(-2)).toEqual(["runs"]);
    expect(screen.getByRole("heading", { name: "Runs" }).closest("header")).toHaveTextContent("150 runs");
    // Run failed counts the same whatever the span, since older failed runs are always listed.
    expect(headNames()[0]).toBe("Run failed · 12");
  });

  it("offers the next wider span while a span lists no runs, and says when the newest run started", async () => {
    const host = renderWithFakeHost({ runs: [fixtures.runCard("done", 1, new Date(2026, 10, 10, 9, 0).toISOString())] });
    click(await screen.findByRole("button", { name: "Show the last 7 days" }));
    const wider = await screen.findByRole("button", { name: "Show the last 30 days" });
    expect(screen.getByRole("heading", { name: "Runs" }).closest("header")).toHaveTextContent("No runs from the last 7 days");
    click(wider);
    expect(await screen.findByRole("region", { name: "Done" })).toBeInTheDocument();
    expect(host.calls()).toContainEqual(["runs", "--since", since(30)]);
    // The status line dates the newest run, which today's list left out.
    expect(screen.getByText(/^Idle · last run Nov 10/)).toBeInTheDocument();
  });
});

describe("the run list's sections", () => {
  it("shows five runs of each section, then 50 more, then all, each section on its own", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    await pickSpan("Last 30 days");
    const done = doneSince(30);
    await waitFor(() => expect(headNames().at(-1)).toBe(`Done · ${done}`));
    expect(idsIn("Done")).toHaveLength(5);
    expect(sectionButtons("Done")).toContain("Delete all");
    expect(within(section("Done")).getByRole("button", { name: `Show all ${done}` })).toBeInTheDocument();

    click(within(section("Done")).getByRole("button", { name: "Show 50 more" }));
    expect(idsIn("Done")).toHaveLength(55);
    expect(within(section("Done")).queryByRole("button", { name: `Show all ${done}` })).toBeNull();
    click(within(section("Done")).getByRole("button", { name: `Show ${done - 55} more` }));
    expect(idsIn("Done")).toHaveLength(done);
    expect(within(section("Done")).queryByRole("button", { name: /^Show/ })).toBeNull();
    // Run failed kept its own page.
    expect(idsIn("Run failed")).toHaveLength(5);
    click(within(section("Run failed")).getByRole("button", { name: "Show 7 more" }));
    expect(idsIn("Run failed")).toHaveLength(12);

    // A new search shows first pages again.
    dom.input(screen.getByRole("searchbox", { name: "Search runs" }), { target: { value: "(" } });
    flush();
    expect(idsIn("Done")).toHaveLength(5);
  });

  it("folds a section to its header with a click on its title, and opens it again", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    const toggle = screen.getByRole("button", { name: "Run failed · 12" });
    click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(idsIn("Run failed")).toHaveLength(0);
    // The header keeps its checkbox and actions.
    expect(sectionButtons("Run failed")).toEqual(["Run failed · 12", "Rerun all", "Delete all"]);
    click(toggle);
    expect(idsIn("Run failed")).toHaveLength(5);
    expect(headNames()).toHaveLength(5);
  });

  it("selects all of a section's runs, on later pages too, from its header's checkbox, and clears them", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    const all = screen.getByRole("checkbox", { name: "Select all 12 in Run failed" }) as HTMLInputElement;
    click(all);
    expect(all.checked).toBe(true);
    expect(within(bar()!).getByText("12 selected in Run failed")).toBeInTheDocument();
    expect(within(bar()!).getAllByRole("button").map((b) => b.textContent)).toEqual(["Rerun 12", "Delete 12", "Clear · Esc"]);
    click(all);
    expect(bar()).toBeNull();

    // One run selected leaves the box half-checked.
    click(document.querySelector('[data-run="run-failed-002"] .m-meta')!);
    key("x", document.body);
    expect(all.indeterminate).toBe(true);
    expect(all.checked).toBe(false);
  });

  it("runs a header's action on every run of its section, on every page, with one call", async () => {
    const confirm = vi.fn(() => true);
    const host = renderWithFakeHost({ runs: fixtures.manyCards(), confirm });
    await many();
    expect(sectionButtons("Review needed")).toEqual(["Review needed · 3"]);
    expect(sectionButtons("Waiting for you")).toEqual(["Waiting for you · 3", "Continue all"]);
    expect(sectionButtons("Running")).toEqual(["Running · 3", "Cancel all"]);

    click(within(section("Run failed")).getByRole("button", { name: "Rerun all" }));
    expect(await screen.findByText("Reran 12 runs.")).toBeInTheDocument();
    const failed = Array.from({ length: 12 }, (_, i) => `run-failed-${String(i + 1).padStart(3, "0")}`);
    expect(confirm).toHaveBeenCalledWith("rerun", failed.flatMap((id) => ["--item", id]));
    // Nothing was selected, and nothing failed, so nothing is selected now.
    expect(bar()).toBeNull();

    const deleteAll = await waitFor(() => {
      const button = within(section("Done")).getByRole("button", { name: "Delete all" });
      expect(button).toBeEnabled();
      return button;
    });
    click(deleteAll);
    expect(await screen.findByText("Deleted 14 runs.")).toBeInTheDocument();
    expect(host.calls().filter((call) => call[0] === "delete")).toHaveLength(1);
    await waitFor(() => expect(screen.queryByRole("region", { name: "Done" })).toBeNull());

    const cancelAll = await waitFor(() => {
      const button = within(section("Running")).getByRole("button", { name: "Cancel all" });
      expect(button).toBeEnabled();
      return button;
    });
    click(cancelAll);
    // The 12 reruns run too, beside the 3 that ran before.
    click(within(await screen.findByRole("alertdialog", { name: "Cancel 15 runs?" })).getByRole("button", { name: "Cancel 15 runs" }));
    expect(await screen.findByText("Cancelled 15 runs.")).toBeInTheDocument();
    expect(confirm).toHaveBeenCalledTimes(2);
    await waitFor(() => expect(screen.queryByRole("region", { name: "Running" })).toBeNull());
  });
});

describe("the run list's keys across sections", () => {
  const selected = () => document.querySelector(".m-card[data-selected]")?.getAttribute("data-run");

  it("moves with j and k from one section into the next, skips folded ones, selects with x, and opens with Enter", async () => {
    const host = renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    key("j", document.body);
    expect(selected()).toBe(idsIn("Run failed")[0]);
    for (let i = 0; i < 5; i++) key("j");
    expect(selected()).toBe(idsIn("Review needed")[0]);
    expect(document.activeElement?.textContent).toBe(titlesIn("Review needed")[0]);
    key("k");
    expect(selected()).toBe(idsIn("Run failed")[4]);
    key("x");
    expect(within(bar()!).getByText("1 selected in Run failed")).toBeInTheDocument();

    // A folded section's runs are skipped.
    click(screen.getByRole("button", { name: "Review needed · 3" }));
    key("j", document.body);
    const waiting = idsIn("Waiting for you")[0];
    expect(selected()).toBe(waiting);

    (document.activeElement as HTMLElement).blur();
    key("Enter", document.body);
    await waitFor(() => expect(host.calls()).toContainEqual(["run", "--item", waiting]));
  });
});
