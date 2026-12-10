// Static demo (Hugging Face static Space): no server. Loaded before app.js; answers the
// page's /api/* calls from JSON saved at build time (deploy/hf-space/build.py), so the
// precomputed analyses open instantly. Anything that needs computation explains that the
// installed app is required.
"use strict";
(() => {
  const NEEDS_APP = "This static demo only shows precomputed analyses. To look up stars, load your own transit times or run a search, install umbra: pip install \"umbra-ttv[all]\" and run `umbra ui`.";
  const KEY = "umbra-static-example";
  const EMPTY = { busy: false, run: {} };
  let current = null;  // id of the example on screen
  let firstSim = null; // the explorer's starting query, answered from api/simulate.json
  try { current = sessionStorage.getItem(KEY); } catch (e) { /* storage blocked */ }

  const fetch0 = window.fetch.bind(window);
  const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const file = async (path) => { const r = await fetch0(path); if (!r.ok) throw new Error(path + ": " + r.status); return r.json(); };
  const state = async () => (current ? file(`api/state/${current}.json`).catch(() => EMPTY) : EMPTY);
  const open = async (id) => {
    const st = await file(`api/state/${encodeURIComponent(id)}.json`);
    current = id;
    try { sessionStorage.setItem(KEY, id); } catch (e) { /* ignore */ }
    links();
    return st;
  };

  async function answer(url, init) {
    const path = url.pathname, method = (init.method || "GET").toUpperCase();
    if (path === "/api/state") return json(await state());
    if (path === "/api/files") return file("api/files.json").then(json);
    if (path === "/api/history") return file("api/history.json").then(json);
    if (path === "/api/history/restore") return json(await open(JSON.parse(init.body || "{}").id));
    if (path === "/api/example") return json(await open("kepler88"));
    if (path === "/api/models") return json(await file(`api/models/${current || "kepler88"}.json`).catch(() => []));
    if (path === "/api/models/history") {
      const idx = await file("api/model-history.json").catch(() => ({}));
      const f = idx[url.searchParams.get("path")];
      return f ? file(f).then(json) : json({ detail: "No training history saved for this model." }, 404);
    }
    if (path === "/api/simulate") {
      const q = url.searchParams.toString();
      if (firstSim === null) firstSim = q;
      if (q === firstSim) return file("api/simulate.json").then(json);
      return json({ error: "Moving the planets needs live N-body simulations, which this static demo can't run. " + NEEDS_APP });
    }
    return json({ detail: NEEDS_APP }, method === "GET" ? 404 : 403);
  }

  window.fetch = (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.origin === location.origin && url.pathname.startsWith("/api/")) {
      return answer(url, init).catch((e) => json({ detail: e.message }, 500));
    }
    return fetch0(input, init);
  };

  // downloads are plain links in the page: point them at the files saved for this example
  function links() {
    document.querySelectorAll("a[data-export]").forEach((a) => {
      const name = (a.dataset.file = a.dataset.file || a.getAttribute("href").split("/").pop());
      a.setAttribute("href", `download/${current || "kepler88"}/${name}`);
      a.setAttribute("download", name);
    });
  }

  // a small "Demo" badge in the left rail with the examples and what's out of scope
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const css = `
  .demo-pill { position: fixed; left: 8px; bottom: 150px; width: 48px; z-index: 50; padding: 6px 0; cursor: pointer;
    font: 500 10px var(--mono, monospace); letter-spacing: .12em; color: var(--warn, #ddb06a); background: #0b0e16;
    border: 1px solid var(--warn, #ddb06a); border-radius: 8px; text-transform: uppercase; }
  .demo-pill:hover { background: #ddb06a1a; }
  .rail .demo-pill { position: static; margin-bottom: 4px; }
  .demo-box { position: fixed; left: 76px; bottom: 24px; z-index: 50; width: min(520px, calc(100% - 92px));
    max-height: calc(100% - 48px); overflow: auto;
    font: 13px/1.5 var(--sans, system-ui); color: var(--text, #e3e6ec); background: #0b0e16; border: 1px solid var(--line2, #283043);
    border-radius: 12px; padding: 14px 18px; box-shadow: 0 12px 40px #000a; }
  .demo-box ul { margin: 6px 0 10px; padding-left: 18px; color: var(--muted, #7f889a); }
  .demo-box a { color: var(--vis, #8db6d6); }
  .demo-box .demo-ex { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
  .demo-box .demo-ex button { background: none; border: 1px solid var(--line2, #283043); border-radius: 8px; color: inherit; cursor: pointer; padding: 6px 10px; text-align: left; }
  .demo-box .demo-ex button:hover { border-color: var(--text, #e3e6ec); }
  .demo-box .demo-ex small { display: block; color: var(--muted, #7f889a); }`;

  async function openExample(id, btn) {
    btn.disabled = true;
    try {
      ST = await post("/api/history/restore", { id }); // app.js globals
      render(); closeDrawers(); setPlaying(true); loadModels().catch(() => {});
      box.hidden = true;
    } catch (e) { btn.querySelector("small").textContent = e.message; }
    btn.disabled = false;
  }

  let box = null;
  async function build() {
    links();
    const style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);
    const ex = await file("api/history.json").catch(() => []);
    const pill = document.createElement("button");
    pill.type = "button"; pill.className = "demo-pill"; pill.textContent = "Demo";
    pill.title = "Static demo: precomputed examples";
    box = document.createElement("div");
    box.className = "demo-box"; box.hidden = true;
    box.innerHTML = `<div><b>Precomputed examples</b> (open instantly)</div>
      <div class="demo-ex">${ex.map((r) => `<button type="button" data-ex="${esc(r.id)}">${esc(r.planet)}${r.kind === "joint" ? " + c" : ""} · ${esc(r.verdict)}<small>${r.mass_earth ? Number(r.mass_earth).toFixed(0) + " M⊕ · " + Number(r.period_days).toFixed(1) + " d" : ""}</small></button>`).join("")}</div>
      <div style="margin-top:12px"><b>This is a static demo</b></div>
      <ul>
        <li>It shows finished analyses: the network posterior, the exact N-body physics check, the timing fit and the report.</li>
        <li>The models look for <b>one</b> companion (two-planet model). A poor or ambiguous fit can mean another planet.</li>
        <li>In Kepler-396 both planets transit, so their Kepler + TESS times are fitted together. The fit shows that another planet is likely.</li>
        <li>Looking up other stars, uploading transit times, new searches, forecasts and the orrery explorer need the installed app.</li>
      </ul>
      <div>Run it yourself: <code>pip install "umbra-ttv[all]"</code>, then <code>umbra ui</code> · <a href="https://github.com/victoria-lpt/umbra" target="_blank" rel="noopener">github.com/victoria-lpt/umbra</a></div>`;
    pill.onclick = () => { box.hidden = !box.hidden; };
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") box.hidden = true; });
    box.querySelectorAll("[data-ex]").forEach((b) => { b.onclick = () => openExample(b.dataset.ex, b); });
    const spacer = document.querySelector(".rail .sp");
    if (spacer) spacer.after(pill); else document.body.append(pill);
    document.body.append(box);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
})();
