import { fireEvent as dom, screen, waitFor, within } from "@testing-library/dom";
import { flush } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as fixtures from "./fixtures";
import { renderWithFakeHost } from "./test/connect";

// The run list's span, its sections by status, each section's pages, its header's checkbox, link,
// and ⋯ menu, where an action's notice shows, and the keys across sections. The clock reads 3 PM
// on Nov 29, so fixtures.manyCards() and the page agree on what today is; only Date is faked, so
// the page's timers run.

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
/** The names of a section header's buttons: its title, its link, and its ⋯ menu. */
const sectionButtons = (title: string) =>
  within(section(title).querySelector(".m-section-head") as HTMLElement)
    .queryAllByRole("button")
    .map((b) => b.getAttribute("aria-label") ?? b.textContent);
const moreButtons = (title: string) => [...section(title).querySelectorAll(".m-more button")].map((b) => b.textContent);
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
  it("shows ten runs of each section, then 50 more per press, or the rest when fewer are left, until all show, each section on its own", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    await pickSpan("All time");
    await waitFor(() => expect(headNames().at(-1)).toBe("Done · 129"));
    expect(idsIn("Done")).toHaveLength(10);
    expect(moreButtons("Done")).toEqual(["Show 50 more", "Show all 129"]);

    click(within(section("Done")).getByRole("button", { name: "Show 50 more" }));
    expect(idsIn("Done")).toHaveLength(60);
    expect(moreButtons("Done")).toEqual(["Show 50 more", "Show all 129"]);
    click(within(section("Done")).getByRole("button", { name: "Show 50 more" }));
    expect(idsIn("Done")).toHaveLength(110);
    // 19 are left, so the one button shows them all, and Show all would repeat it.
    expect(moreButtons("Done")).toEqual(["Show 19 more"]);
    click(within(section("Done")).getByRole("button", { name: "Show 19 more" }));
    expect(idsIn("Done")).toHaveLength(129);
    expect(moreButtons("Done")).toEqual([]);

    // Run failed kept its own first page: 10 of its 12.
    expect(idsIn("Run failed")).toHaveLength(10);
    expect(moreButtons("Run failed")).toEqual(["Show 2 more"]);
    click(within(section("Run failed")).getByRole("button", { name: "Show 2 more" }));
    expect(idsIn("Run failed")).toHaveLength(12);

    // A new search shows first pages again, and Show all shows every run at once.
    dom.input(screen.getByRole("searchbox", { name: "Search runs" }), { target: { value: "(" } });
    flush();
    expect(idsIn("Done")).toHaveLength(10);
    click(within(section("Done")).getByRole("button", { name: "Show all 129" }));
    expect(idsIn("Done")).toHaveLength(129);
  });

  it("folds a section to its header with a click on its title, and opens it again", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    const toggle = screen.getByRole("button", { name: "Run failed · 12" });
    click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(idsIn("Run failed")).toHaveLength(0);
    // The header keeps its checkbox, its link, and its ⋯ menu.
    expect(within(section("Run failed")).getByRole("checkbox", { name: "Select all 12 in Run failed" })).toBeInTheDocument();
    expect(sectionButtons("Run failed")).toEqual(["Run failed · 12", "Rerun all 12", "More actions for Run failed"]);
    click(toggle);
    expect(idsIn("Run failed")).toHaveLength(10);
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
    click(screen.getByRole("checkbox", { name: "Select run-failed-002" }));
    expect(all.indeterminate).toBe(true);
    expect(all.checked).toBe(false);
  });

  it("shows each section's most useful action as a link with its count, and the others that fit in a ⋯ menu that opens on a click", async () => {
    const at = new Date(NOW.getTime() - 3_600_000).toISOString();
    const drafts = [fixtures.runCard(null, 1, at), { ...fixtures.runCard(null, 2, at), next_stage: "scoring" as const }];
    renderWithFakeHost({ runs: [...fixtures.manyCards(), ...drafts] });
    await many();
    expect(sectionButtons("Run failed")).toEqual(["Run failed · 12", "Rerun all 12", "More actions for Run failed"]);
    expect(sectionButtons("Review needed")).toEqual(["Review needed · 3", "More actions for Review needed"]);
    expect(sectionButtons("Waiting for you")).toEqual(["Waiting for you · 3", "Continue all 3", "More actions for Waiting for you"]);
    expect(sectionButtons("Running")).toEqual(["Running · 3", "Cancel all 3", "More actions for Running"]);
    expect(sectionButtons("Done")).toEqual(["Done · 14", "Delete all 14", "More actions for Done"]);
    expect(sectionButtons("Drafts")).toEqual(["Drafts · 2", "Delete all 2", "More actions for Drafts"]);

    // Pointing at a ⋯ opens nothing; a click does, and Esc closes it.
    const menuOf = (title: string) => within(section(title)).getByRole("button", { name: `More actions for ${title}` });
    dom.pointerEnter(menuOf("Run failed"));
    dom.mouseEnter(menuOf("Run failed"));
    dom.pointerMove(menuOf("Run failed"));
    flush();
    expect(screen.queryByRole("menu")).toBeNull();
    const items = async (title: string) => {
      click(menuOf(title));
      const shown = (await screen.findAllByRole("menuitem")).map((item) => item.textContent);
      key("Escape", screen.getByRole("menu"));
      await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
      return shown;
    };
    expect(await items("Run failed")).toEqual(["Delete all 12"]);
    expect(await items("Review needed")).toEqual(["Rerun all 3", "Delete all 3"]);
    expect(await items("Waiting for you")).toEqual(["Cancel all 3", "Rerun all 3"]);
    expect(await items("Running")).toEqual(["Rerun all 3"]);
    expect(await items("Done")).toEqual(["Rerun all 14"]);
    // Only the draft that is set up can continue or rerun.
    expect(await items("Drafts")).toEqual(["Continue 1 of 2", "Rerun 1 of 2"]);
  });

  it("runs a header's link or ⋯ item on every run of its section, on every page, with one call after Prompting Time's confirmation", async () => {
    const confirm = vi.fn(() => true);
    const host = renderWithFakeHost({ runs: fixtures.manyCards(), confirm });
    await many();
    const failed = Array.from({ length: 12 }, (_, i) => `run-failed-${String(i + 1).padStart(3, "0")}`);

    click(within(section("Run failed")).getByRole("button", { name: "Rerun all 12" }));
    expect(await screen.findByText("Reran 12 runs.")).toBeInTheDocument();
    expect(confirm).toHaveBeenCalledWith("rerun", failed.flatMap((id) => ["--item", id]));
    // Nothing was selected, and nothing failed, so nothing is selected now.
    expect(bar()).toBeNull();

    // After an action, the page holds the action buttons, and the menu's items, disabled for HOLD_MS.
    click(within(section("Run failed")).getByRole("button", { name: "More actions for Run failed" }));
    const deleteAll = await waitFor(
      () => {
        const item = screen.getByRole("menuitem", { name: "Delete all 12" });
        expect(item).not.toHaveAttribute("aria-disabled", "true");
        return item;
      },
      { timeout: 2_000 },
    );
    click(deleteAll);
    expect(await screen.findByText("Deleted 12 runs.")).toBeInTheDocument();
    expect(confirm).toHaveBeenLastCalledWith("delete", failed.flatMap((id) => ["--item", id]));
    expect(host.calls().filter((call) => call[0] === "delete")).toHaveLength(1);
    await waitFor(() => expect(screen.queryByRole("region", { name: "Run failed" })).toBeNull());
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  it("asks on the page before a header's Cancel acts on more than one run, with how many, and not for one run", async () => {
    const confirm = vi.fn(() => true);
    const host = renderWithFakeHost({ runs: fixtures.manyCards(), confirm });
    await many();
    const cancels = () => host.calls().filter((call) => call[0] === "cancel");

    click(within(section("Running")).getByRole("button", { name: "Cancel all 3" }));
    const dialog = await screen.findByRole("alertdialog", { name: "Cancel 3 runs?" });
    click(within(dialog).getByRole("button", { name: "Keep them running" }));
    expect(cancels()).toHaveLength(0);

    // The ⋯ menu's Cancel of Waiting for you's three asks too.
    click(within(section("Waiting for you")).getByRole("button", { name: "More actions for Waiting for you" }));
    click(await screen.findByRole("menuitem", { name: "Cancel all 3" }));
    click(within(await screen.findByRole("alertdialog", { name: "Cancel 3 runs?" })).getByRole("button", { name: "Cancel 3 runs" }));
    expect(await screen.findByText("Cancelled 3 runs.")).toBeInTheDocument();
    expect(cancels()).toEqual([["cancel", "--item", "run-waiting-001", "--item", "run-waiting-002", "--item", "run-waiting-003"]]);
    // Cancel isn't marked confirm, so Prompting Time didn't ask; the page did.
    expect(confirm).not.toHaveBeenCalled();
  });

  it("cancels the run of a one-run section from its header without asking", async () => {
    const host = renderWithFakeHost({ runs: [fixtures.runCard("running", 1, new Date(NOW.getTime() - 60_000).toISOString())] });
    click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(host.calls()).toContainEqual(["cancel", "--item", "run-running-001"]));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(await screen.findByText("Cancelled 1 run.")).toBeInTheDocument();
  });
});

describe("what an action did", () => {
  // The tab's header and what sits under it stay at the top while the sections scroll (.m-sticky),
  // so a notice there is in view wherever the action was pressed; jsdom draws no layout, so this
  // checks where the notice is.
  const sticky = () => document.querySelector(".m-sticky") as HTMLElement;
  const column = () => document.querySelector(".m-column") as HTMLElement;
  /** The line's result, once its pending words gave way to it. */
  const said = (text: string, within_: () => HTMLElement = () => document.body) =>
    waitFor(() => {
      const found = within(within_()).getByRole("status");
      expect(found).toHaveTextContent(text);
      return found;
    });

  it("says what a header's action did under the tab's header, not above the sections, until dismissed", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards(), confirm: () => true });
    await many();
    click(within(section("Done")).getByRole("button", { name: "Delete all 14" }));
    const notice = await said("Deleted 14 runs.", sticky);
    expect(within(column()).queryByText("Deleted 14 runs.")).toBeNull();
    click(within(notice).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByText("Deleted 14 runs.")).toBeNull();
  });

  it("says what the bar's action did beside the bar, with the runs it left alone still selected", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards(), confirm: () => true });
    await many();
    click(screen.getByRole("checkbox", { name: "Select run-done-001" }));
    click(screen.getByRole("checkbox", { name: "Select run-running-001" }));
    click(within(bar()!).getByRole("button", { name: "Delete 1 of 2" }));
    await said("Deleted 1 run. Left 1 alone: still running.", sticky);
    expect(within(sticky()).getByText("1 selected in Running")).toBeInTheDocument();
  });

  it("says under the tab's header that a header's action didn't run, as no failure, until dismissed", async () => {
    renderWithFakeHost({ runs: fixtures.manyCards(), confirm: () => false });
    await many();
    click(within(section("Waiting for you")).getByRole("button", { name: "Continue all 3" }));
    const notice = await said("Nothing ran: the confirmation was cancelled.", sticky);
    expect(screen.queryByRole("alert")).toBeNull();
    click(within(notice).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByText("Nothing ran: the confirmation was cancelled.")).toBeNull();
  });
});

describe("the run list's keys across sections", () => {
  const selected = () => document.querySelector(".m-card[data-selected]")?.getAttribute("data-run");

  it("moves with j and k from one section into the next, skips folded ones, selects with x, and opens with Enter", async () => {
    const host = renderWithFakeHost({ runs: fixtures.manyCards() });
    await many();
    key("j", document.body);
    expect(selected()).toBe(idsIn("Run failed")[0]);
    for (let i = 0; i < 10; i++) key("j");
    expect(selected()).toBe(idsIn("Review needed")[0]);
    expect(document.activeElement?.textContent).toBe(titlesIn("Review needed")[0]);
    key("k");
    expect(selected()).toBe(idsIn("Run failed")[9]);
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
