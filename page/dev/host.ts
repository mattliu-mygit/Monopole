import { createFakeHost } from "../src/fakeHost";
import { manyCards } from "../src/fixtures";

// Shows the page as Prompting Time will: in an iframe sandboxed to scripts only, so the page talks to
// this window through postMessage alone, here with the fake host. ?route=/runs/<run id> or
// ?route=/providers opens that route once the page is ready, and ?runs=many starts with 150
// invented runs instead of four.
const frame = document.createElement("iframe");
frame.title = "Monopole";
frame.sandbox.add("allow-scripts");
frame.src = "/index.html";
document.body.append(frame);

const query = new URLSearchParams(location.search);
const host = createFakeHost((message) => frame.contentWindow?.postMessage(message, "*"), {
  confirm: (action, args) => window.confirm(`Run ${action} ${args.join(" ")}?`),
  openOnReady: query.get("route") ?? undefined,
  runs: query.get("runs") === "many" ? manyCards() : undefined,
});
window.addEventListener("message", (event) => {
  if (event.source === frame.contentWindow) host.receive(event.data);
});
